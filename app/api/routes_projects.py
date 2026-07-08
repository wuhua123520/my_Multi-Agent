"""项目相关API路由"""
import logging
from typing import Optional, Dict, Any, List
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.db import ProjectEvent, Project, Asset
from app.models.schemas import (
    ProjectCreate,
    ProjectResponse,
    ProjectEventResponse,
    AssetResponse,
    DesignBrief,
    GenerateRequest,
    GenerateResponse,
    WorkflowGenerateRequest,
    WorkflowResponse,
)
from app.services.event_service import EventService, AUDIENCE_USER, AUDIENCE_SYSTEM
from app.services import ProjectService, AssetService
from app.agents import ReferenceAgent, RefinedImageAgent, Model3DAgent, MainAgent, ProductImageAgent, PPTAgent
from app.models.db import ProjectState, RunMode

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/projects", tags=["projects"])


# ========== Step 序列推算（路由层纯规则）==========
ALL_STEPS = [
    "generate_refined_image",
    "generate_3d_model",
    "generate_display_board",
    "generate_product_image",
    "generate_ppt_outline",
    "generate_ppt",
]


def _infer_steps(state: Dict[str, Any]) -> List[str]:
    """
    路由层纯规则：基于当前已有资产，推算待执行的步骤序列。

    设计原则（PRD §六 第 67 行"分层阶梯，能低层解决绝不上高层"）：
    - 纯规则，零 LLM，零延迟
    - 倒序找第一个未完成的 step；从该 step 起（含）推算剩余序列
    - 用于替代 planner_node + PLANNER_COMPLETE_ANALYSIS_PROMPT（2026-07-03 改造）

    Args:
        state: 当前 WorkflowState 字段（init_state 的子集即可）

    Returns:
        待执行的步骤序列（可能为空：所有步骤已完成）
    """
    if state.get("ppt_asset_id"):
        return []
    if state.get("ppt_outline_asset_id"):
        return ["generate_ppt"]
    if state.get("product_image_asset_ids"):
        return ["generate_ppt_outline", "generate_ppt"]
    if state.get("display_board_asset_ids"):
        return ["generate_product_image", "generate_ppt_outline", "generate_ppt"]
    if state.get("model_3d_asset_id"):
        return ["generate_display_board", "generate_product_image", "generate_ppt_outline", "generate_ppt"]
    if state.get("refined_image_asset_id"):
        return [
            "generate_3d_model",
            "generate_display_board",
            "generate_product_image",
            "generate_ppt_outline",
            "generate_ppt",
        ]
    if state.get("sketch_asset_id"):
        return list(ALL_STEPS)
    return []  # 无草图，会被 sketch_gate 拦住


# 完整的 step → 资产字段映射（用于"清下游"和"推算剩余 steps"）
_STEP_TO_ASSET_FIELD = {
    "generate_refined_image": "refined_image_asset_id",
    "generate_3d_model": "model_3d_asset_id",
    "generate_display_board": "display_board_asset_ids",
    "generate_product_image": "product_image_asset_ids",
    "generate_ppt_outline": "ppt_outline_asset_id",
    "generate_ppt": "ppt_asset_id",
}


def _clean_downstream_assets(db: Session, state: Dict[str, Any], target_step: str) -> Dict[str, Any]:
    """
    清掉 target_step 之后所有 step 的资产（DB + state），并刷新 state.steps。

    使用场景：
        用户在中途说"回到精细图重做" → supervisor 决定 target_step=generate_refined_image
        → 删 3D/展示板/产品图/PPT 全部下游资产
        → 状态推算：从精细图起推算剩余步骤

    Args:
        db: SQLAlchemy Session
        state: 当前 WorkflowState（会被就地修改）
        target_step: supervisor 决定的"下一步 target"，如 "generate_refined_image"

    Returns:
        修改后的 state（同时 in-place 修改了）
    """
    if target_step not in _STEP_TO_ASSET_FIELD:
        logger.warning(f"[clean_downstream] 未知 target_step={target_step}，跳过清理")
        return state

    target_idx = ALL_STEPS.index(target_step)
    deleted_asset_ids: List[str] = []

    # 清 target_step 本身及之后的所有 step 的资产字段
    for i in range(target_idx, len(ALL_STEPS)):
        step = ALL_STEPS[i]
        field = _STEP_TO_ASSET_FIELD[step]

        # 字段名可能存的是 id 或 ids list
        value = state.get(field)
        if not value:
            continue

        if isinstance(value, list):
            for aid in list(value):
                if aid:
                    try:
                        AssetService.delete_asset(db, aid)
                        deleted_asset_ids.append(aid)
                    except Exception as e:
                        logger.error(f"[clean_downstream] 删 {aid} 失败: {e}")
            state[field] = []
        else:
            try:
                AssetService.delete_asset(db, value)
                deleted_asset_ids.append(value)
            except Exception as e:
                logger.error(f"[clean_downstream] 删 {value} 失败: {e}")
            state[field] = None

    # 同步清理 refined_image_url 等镜像字段
    if state.get("refined_image_asset_id") is None:
        state["refined_image_url"] = None

    # 刷新 state.steps：从 target_step 起推算剩余步骤
    # 关键：实际"已完成"的状态用清空后的 state 算（即从头开始）
    new_state_for_infer = {
        "sketch_asset_id": state.get("sketch_asset_id"),
        "refined_image_asset_id": state.get("refined_image_asset_id"),
        "model_3d_asset_id": state.get("model_3d_asset_id"),
        "display_board_asset_ids": state.get("display_board_asset_ids") or [],
        "product_image_asset_ids": state.get("product_image_asset_ids") or [],
        "ppt_outline_asset_id": state.get("ppt_outline_asset_id"),
        "ppt_asset_id": state.get("ppt_asset_id"),
    }
    state["steps"] = _infer_steps(new_state_for_infer)

    # 同步 current_step_index
    if state["steps"]:
        try:
            state["current_step_index"] = state["steps"].index(target_step) - 1 if target_step in state["steps"] else -1
        except ValueError:
            state["current_step_index"] = -1
    else:
        state["current_step_index"] = -1

    state["target_step"] = target_step
    state["results"] = {}  # 清空旧 results
    state["errors"] = {}

    logger.info(
        f"[clean_downstream] target={target_step}, "
        f"删 {len(deleted_asset_ids)} 个资产, "
        f"新 steps={state['steps']}"
    )
    return state


# ========== 子智能体同步调用（对话模式核心）==========


def _extract_urls(result: Optional[Dict[str, Any]]) -> List[str]:
    """从子智能体返回结果里抽取所有可展示 URL（图片/glb/video/preview）"""
    urls: List[str] = []
    if not isinstance(result, dict):
        return urls

    # 顶层常见字段
    for key in ("image_url", "file_url", "url", "output_url", "model_url",
                "preview_url", "video_url"):
        v = result.get(key)
        if isinstance(v, str) and v:
            urls.append(v)
        elif isinstance(v, list):
            urls.extend([u for u in v if isinstance(u, str) and u])

    # reference_images / product_images / poster 这种列表里的 url（独立字段，不在上面的循环里）
    for list_key in ("reference_images", "product_images", "poster_images"):
        lst = result.get(list_key)
        if isinstance(lst, list):
            for item in lst:
                if isinstance(item, dict):
                    u = item.get("url") or item.get("file_url") or item.get("image_url")
                    if isinstance(u, str) and u:
                        urls.append(u)

    # ProductImageAgent 返回格式：{product_image: {...}, poster: {...}}
    poster_data = result.get("poster")
    if isinstance(poster_data, dict) and poster_data.get("image_url"):
        urls.append(poster_data["image_url"])

    # tool_results 嵌套
    tool_results = result.get("tool_results")
    if isinstance(tool_results, dict):
        for tool_name, tool_out in tool_results.items():
            if not isinstance(tool_out, dict):
                continue
            u = tool_out.get("image_url") or tool_out.get("file_url") or tool_out.get("url")
            if isinstance(u, str) and u:
                urls.append(u)

    # 去重保序
    seen = set()
    return [u for u in urls if not (u in seen or seen.add(u))]


async def _call_sub_agent_sync(
    db: Session,
    project_id: str,
    target_step: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """
    同步调用子智能体（不 create_task、不 SSE、不轮询）。

    根据 target_step 路由到对应 Agent，await 拿到结果，提取 urls 返回。

    Args:
        db: 数据库会话
        project_id: 项目 ID
        target_step: 步骤名 generate_reference / generate_refined_image / generate_3d_model
        state: 上下文（含 requirement / design_brief / 已生成资产 ID 等）

    Returns:
        {"urls": [...], "result": {...}, "asset_ids": [...]}
    """
    requirement = state.get("requirement") or state.get("message") or ""
    design_brief = state.get("design_brief") or {}
    result: Dict[str, Any] = {}

    try:
        if target_step == "generate_reference":
            EventService.create_event(
                db, project_id, "agent_start",
                "开始生成参考图", {"step": "generate_reference"},
                audience=AUDIENCE_SYSTEM,
            )
            result = await ReferenceAgent.generate_reference_images(
                db=db,
                project_id=project_id,
                requirement=requirement,
                design_brief=design_brief,
            )
            # 持久化 design_brief（产物里有更新）
            if isinstance(result, dict) and isinstance(result.get("design_brief"), dict):
                try:
                    ProjectService.update_design_brief(
                        db, project_id, result["design_brief"]
                    )
                except Exception as e:
                    logger.warning(f"[_call_sub_agent] update_design_brief 失败: {e}")
            ProjectService.update_project_state(
                db, project_id, ProjectState.REFERENCE_READY.value
            )

        elif target_step == "generate_refined_image":
            sketch_asset_id = state.get("sketch_asset_id")
            reference_images = state.get("reference_images") or []

            # 取参考图 URL（优先新链路 reference_images，否则走草图老链路）
            ref_url = None
            if reference_images and isinstance(reference_images[0], dict):
                ref_url = reference_images[0].get("url") or reference_images[0].get("file_url")

            sketch_url = None
            if sketch_asset_id:
                sketch_asset = AssetService.get_asset(db, sketch_asset_id)
                if sketch_asset:
                    sketch_url = sketch_asset.file_url or sketch_asset.file_path

            EventService.create_event(
                db, project_id, "agent_start",
                "开始生成精细效果图", {"step": "generate_refined_image"},
                audience=AUDIENCE_SYSTEM,
            )
            result = await RefinedImageAgent.generate_refined_image(
                db=db,
                project_id=project_id,
                sketch_path=sketch_url or "",
                design_brief=design_brief,
                reference_image_url=ref_url,
            )

        elif target_step == "generate_3d_model":
            refined_image_asset_id = state.get("refined_image_asset_id")
            refined_image_url = state.get("refined_image_url")

            # 优先级：refined_image_url > refined_image_asset_id > reference_images > sketch_asset_id
            if not refined_image_url and refined_image_asset_id:
                asset = AssetService.get_asset(db, refined_image_asset_id)
                if asset:
                    refined_image_url = asset.file_url or asset.file_path

            if not refined_image_url:
                ref_images = state.get("reference_images") or []
                if ref_images and isinstance(ref_images[0], dict):
                    refined_image_url = (
                        ref_images[0].get("url")
                        or ref_images[0].get("file_url")
                    )

            if not refined_image_url:
                sketch_asset_id = state.get("sketch_asset_id")
                if sketch_asset_id:
                    asset = AssetService.get_asset(db, sketch_asset_id)
                    if asset:
                        refined_image_url = asset.file_url or asset.file_path

            if not refined_image_url:
                return {"urls": [], "result": {"error": "缺少图片 URL，请先生成效果图或上传图片"},
                        "asset_ids": []}

            EventService.create_event(
                db, project_id, "agent_start",
                "开始生成3D模型", {"step": "generate_3d_model"},
                audience=AUDIENCE_SYSTEM,
            )
            result = await Model3DAgent.generate_3d_model(
                db=db,
                project_id=project_id,
                refined_image_url=refined_image_url,
                refined_image_description=design_brief.get("description", ""),
                user_requirement=design_brief.get("requirement", "") or requirement,
            )

        elif target_step == "generate_poster":
            # 海报图：从 3D 模型的 preview_url 取截图
            model_3d_asset_id = state.get("model_3d_asset_id")
            screenshot_urls: List[str] = []
            if model_3d_asset_id:
                model_asset = AssetService.get_asset(db, model_3d_asset_id)
                if model_asset and isinstance(model_asset.extra_data, dict):
                    preview_url = model_asset.extra_data.get("preview_url") or model_asset.extra_data.get("preview")
                    if preview_url:
                        screenshot_urls = [preview_url]

            if not screenshot_urls:
                return {"urls": [], "result": {"error": "缺少3D模型截图，请先上传 Three.js 截图或先生成3D模型"},
                        "asset_ids": []}

            EventService.create_event(
                db, project_id, "agent_start",
                "开始生成海报图", {"step": "generate_poster"},
                audience=AUDIENCE_SYSTEM,
            )
            result = await ProductImageAgent.generate_product_images(
                db=db,
                project_id=project_id,
                requirement=design_brief.get("requirement", "") or requirement,
                screenshot_urls=screenshot_urls,
                source="poster",
            )

        else:
            return {"urls": [], "result": {"error": f"未知步骤: {target_step}"},
                    "asset_ids": []}

        urls = _extract_urls(result if isinstance(result, dict) else {})
        # 提取刚生成的 asset id（让后续 state 更新 project）
        asset_ids = []
        if isinstance(result, dict):
            if result.get("asset_id"):
                asset_ids.append(result["asset_id"])
            for lst_key in ("reference_images", "product_images"):
                lst = result.get(lst_key)
                if isinstance(lst, list):
                    for it in lst:
                        if isinstance(it, dict) and it.get("id"):
                            asset_ids.append(it["id"])
            # ProductImageAgent 海报结果在 result["poster"]["asset_id"]
            poster_result = result.get("poster")
            if isinstance(poster_result, dict) and poster_result.get("asset_id"):
                asset_ids.append(poster_result["asset_id"])

        # 成功事件（供审计/调试，前端对话模式不再订阅）
        if isinstance(result, dict) and not result.get("error"):
            EventService.create_event(
                db, project_id, "agent_complete",
                f"{target_step} 完成", {"step": target_step, "urls": urls},
                audience=AUDIENCE_USER,
            )

        return {"urls": urls, "result": result or {}, "asset_ids": asset_ids}

    except Exception as e:
        logger.error(f"[_call_sub_agent] {target_step} 异常: {e}", exc_info=True)
        EventService.create_event(
            db, project_id, "agent_error",
            f"{target_step} 失败: {e}", {"step": target_step, "error": str(e)},
            audience=AUDIENCE_USER,
        )
        return {"urls": [], "result": {"error": str(e)}, "asset_ids": []}




def get_project_or_404(db: Session, project_id: str):
    """获取项目，不存在则抛出404"""
    project = ProjectService.get_project(db, project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"项目 {project_id} 不存在")
    return project


def build_project_response(db: Session, project) -> ProjectResponse:
    """构建项目响应，包含所有关联数据"""
    assets = AssetService.get_all_assets(db, project.id)

    # 分类资产
    reference_images = []
    sketch = None
    refined_image = None
    model_3d = None
    product_images = []
    ppt = None

    # 按创建时间降序排序（最新的在前）
    assets = sorted(assets, key=lambda a: a.created_at, reverse=True)

    # 用于去重：记录已添加的 reference name
    seen_reference_names = set()
    for asset in assets:
        asset_resp = AssetResponse(
            id=asset.id,
            project_id=asset.project_id,
            asset_type=asset.asset_type,
            name=asset.name,
            file_path=asset.file_path,
            file_url=asset.file_url,
            file_size=asset.file_size,
            extra_data=asset.extra_data or {},
            created_at=asset.created_at
        )

        if asset.asset_type == "reference":
            if asset.name not in seen_reference_names:
                reference_images.append(asset_resp)
                seen_reference_names.add(asset.name)
        elif asset.asset_type == "sketch":
            sketch = asset_resp
        elif asset.asset_type == "refined_image":
            refined_image = asset_resp
        elif asset.asset_type == "model_3d":
            model_3d = asset_resp
        elif asset.asset_type == "product_image":
            product_images.append(asset_resp)
        elif asset.asset_type == "ppt":
            ppt = asset_resp

    return ProjectResponse(
        id=project.id,
        name=project.name,
        current_state=project.current_state,
        mode=project.mode,
        target=project.target,
        design_brief=project.design_brief or {},
        requirement=project.requirement,
        plan=project.plan,
        current_step=project.current_step,
        created_at=project.created_at,
        updated_at=project.updated_at,
        assets=[AssetResponse(
            id=a.id, project_id=a.project_id, asset_type=a.asset_type,
            name=a.name, file_path=a.file_path, file_url=a.file_url,
            file_size=a.file_size, extra_data=a.extra_data or {},
            created_at=a.created_at
        ) for a in assets],
        reference_images=reference_images,
        sketch=sketch,
        refined_image=refined_image,
        model_3d=model_3d,
        product_images=product_images,
        ppt=ppt
    )


@router.post("", response_model=ProjectResponse, status_code=201)
async def create_project(project_data: ProjectCreate, db: Session = Depends(get_db)):
    """创建新项目"""
    project = ProjectService.create_project(db, project_data)
    logger.info(f"创建项目: {project.id}")

    EventService.create_event(
        db, project.id, "project_created",
        f"项目创建: {project.name}",
        {"name": project.name},
        audience=AUDIENCE_SYSTEM,
    )

    return build_project_response(db, project)


@router.post("/generate", response_model=GenerateResponse)
async def generate(
    request: GenerateRequest,
    db: Session = Depends(get_db)
):
    """
    主智能体统一生成接口（对话模式 - 单次同步）。

    一个 POST 一次响应，前端无需 SSE/轮询/后台任务：

    1. 记录用户消息（user_message 事件，audit 用）
    2. 构造 state（从 DB 读已有资产/设计摘要/历史追问）
    3. 调 MainAgent.handle_dialogue() 做意图识别
    4. 根据 action 分支：
       - clarify    → 直接追问（无生成，无 urls）
       - dispatch   → 同步 await 子智能体 → 拿 urls → 主智能体话术追问
       - confirm    → 调下一步子智能体 → 拿 urls → 追问
       - regenerate → 重跑当前步骤 → 拿 urls → 追问
       - skip       → 跳过指定步骤，执行后续 → 拿 urls → 追问
       - replan     → 重置状态，根据新需求 dispatch
       - done       → 完成

    返回结构：
      {
        "status": "clarify" | "waiting_confirm" | "dispatched" | "completed" | "error",
        "message": "主智能体话术（追问/确认/完成）",
        "urls": ["..."],                    // 本轮生成的 URL
        "current_step": "generate_reference",
        "data": {"step": "...", "action": "..."}
      }
    """
    project = get_project_or_404(db, request.project_id)

    # 1. 记 user_message（audit 用，不影响对话流）
    EventService.create_event(
        db, request.project_id, "user_message",
        request.message, {"message": request.message},
        audience=AUDIENCE_SYSTEM,
    )

    # 2. 构造 state
    reference_images = [
        {"id": a.id, "name": a.name, "file_url": a.file_url, "extra_data": a.extra_data}
        for a in AssetService.get_reference_images(db, request.project_id)
    ]
    sketch = AssetService.get_sketch(db, request.project_id)
    refined_image = AssetService.get_refined_image(db, request.project_id)
    model_3d = AssetService.get_model_3d(db, request.project_id)
    # 加载最新一张海报（按 extra_data.tool == "generate_poster" 过滤）
    poster_images = AssetService.get_poster_images(db, request.project_id)
    poster_image_asset_id = poster_images[0].id if poster_images else None
    design_brief = project.design_brief or {}

    # 取出最近的追问-回答上下文（最多 4 轮）
    recent_events = (
        db.query(ProjectEvent)
        .filter(ProjectEvent.project_id == request.project_id)
        .filter(ProjectEvent.event_type.in_(["intent_clarify", "user_message"]))
        .order_by(ProjectEvent.created_at.desc())
        .limit(8)
        .all()
    )
    recent_events.reverse()
    history_lines = []
    for ev in recent_events:
        role = "用户" if ev.event_type == "user_message" else "助手"
        msg = (ev.data or {}).get("message") or (ev.data or {}).get("question") or ""
        if msg:
            history_lines.append(f"{role}: {msg}")
    history_text = "\n".join(history_lines[-4:])

    state: Dict[str, Any] = {
        "project_id": request.project_id,
        "requirement": project.requirement or request.message or "",
        "message": request.message,
        "target": project.target or "",
        "design_brief": design_brief,
        "product_type": design_brief.get("product_type"),
        "plan": project.plan or {},
        "reference_images": reference_images,
        "sketch_asset_id": sketch.id if sketch else None,
        "refined_image_asset_id": refined_image.id if refined_image else None,
        "refined_image_url": refined_image.file_url if refined_image else None,
        "model_3d_asset_id": model_3d.id if model_3d else None,
        "poster_image_asset_id": poster_image_asset_id,
        "product_image_asset_ids": [],  # 产品图在 generate_product_image 之后写入
        "current_state": project.current_state or "init",
        "history": history_text,
        "last_completed_step": design_brief.get("last_completed_step"),
    }

    # 如果前端传了 sketch_url，创建或覆盖草图记录
    if request.sketch_url:
        if sketch:
            AssetService.delete_asset(db, sketch.id)
        from app.models.schemas import AssetType
        sketch = AssetService.create_asset(
            db=db,
            project_id=request.project_id,
            asset_type=AssetType.SKETCH.value,
            name="手绘草图",
            file_url=request.sketch_url,
        )
        ProjectService.update_project_state(db, request.project_id, "sketch_uploaded")
        state["sketch_asset_id"] = sketch.id
        logger.info(f"[generate] 创建/覆盖草图: {request.sketch_url}")

    # 3. 意图识别（同步 await）
    intent_result = await MainAgent.handle_dialogue(request.message, state)
    action = intent_result.get("action", "clarify")
    reply = intent_result.get("reply", "")
    target_step = intent_result.get("target_step")
    feedback = intent_result.get("feedback")
    skip_step = intent_result.get("skip_step")
    resume_flag = intent_result.get("resume", False)
    extracted_product_type = intent_result.get("extracted_product_type")
    logger.info(f"[generate] 意图: action={action}, target_step={target_step}")

    # 把抽取出的产品类型写回 design_brief
    if extracted_product_type and not design_brief.get("product_type"):
        design_brief["product_type"] = extracted_product_type
        design_brief["product_type_source"] = "user_message"
        try:
            ProjectService.update_design_brief(db, request.project_id, design_brief)
            state["design_brief"] = design_brief
        except Exception as e:
            logger.warning(f"[generate] 写入 design_brief 失败: {e}")

    # 4a. clarify 分支：直接追问，无 urls
    if action == "clarify":
        EventService.create_event(
            db, request.project_id, "intent_clarify",
            reply,
            {
                "slot": intent_result.get("slot"),
                "question": intent_result.get("clarification_question"),
                "message": request.message,
            },
            audience=AUDIENCE_USER,
        )
        return GenerateResponse(
            project_id=request.project_id,
            status="clarify",
            message=reply,
            urls=[],
            current_step=None,
            data={
                "action": action,
                "slot": intent_result.get("slot"),
                "clarification_question": intent_result.get("clarification_question"),
                "reference_images": reference_images,
                "sketch_url": sketch.file_url if sketch else None,
            },
        )

    # 4b. done 分支：完成
    if action == "done":
        ProjectService.update_project_state(db, request.project_id, ProjectState.COMPLETED.value)
        EventService.create_event(
            db, request.project_id, "intent_done",
            reply, {"reference_images": [img.get("id") for img in reference_images]},
            audience=AUDIENCE_USER,
        )
        return GenerateResponse(
            project_id=request.project_id,
            status="completed",
            message=reply,
            urls=[],
            current_step=None,
            data={"action": action},
        )

    # 4c. replan 分支：重置 state，按新需求 dispatch
    if action == "replan":
        state["reference_images"] = []
        state["sketch_asset_id"] = None
        state["refined_image_asset_id"] = None
        state["refined_image_url"] = None
        state["model_3d_asset_id"] = None
        state["design_brief"] = {}
        state["requirement"] = request.message
        target_step = "generate_reference"  # 重置后从参考图开始

    # 4d. dispatch / confirm / regenerate / skip → 同步调子智能体
    # 4d. dispatch / confirm / regenerate / skip / confirm_with_options
    # 决定 target_step
    if action == "skip" and target_step:
        pass  # skip_step 已记录，实际跳到 target_step
    elif action == "regenerate" and target_step:
        pass  # target_step 是要重跑的步骤
    elif action == "confirm_with_options":
        # 前端展示选项，用户点击后下次请求会带 action=option
        EventService.create_event(
            db, request.project_id, "intent_confirm_with_options",
            reply,
            {
                "options": intent_result.get("options", []),
                "message": request.message,
            },
            audience=AUDIENCE_USER,
        )
        return GenerateResponse(
            project_id=request.project_id,
            status="confirm_with_options",
            message=reply,
            urls=[],
            current_step=None,
            data={
                "action": "confirm_with_options",
                "options": intent_result.get("options", []),
            },
        )
    elif action in ("dispatch", "confirm") and not target_step:
        # 自动决定下一步（dispatch 显式无 target_step；confirm 隐式无 target_step）
        if not reference_images:
            target_step = "generate_reference"
        elif not refined_image:
            target_step = "generate_refined_image"
        elif not model_3d:
            target_step = "generate_3d_model"
        else:
            target_step = "generate_reference"  # 全完成，从头开始新一轮

    # 用户反馈写回 design_brief
    if feedback:
        state["design_brief"]["user_feedback"] = feedback

    if not target_step:
        # 兜底：没决定出来，回到 clarify
        return GenerateResponse(
            project_id=request.project_id,
            status="clarify",
            message="我没理解你的意思，可以再描述一下吗？",
            urls=[],
            current_step=None,
            data={"action": "fallback_clarify"},
        )

    # 更新项目状态为 processing
    ProjectService.update_project_state(db, request.project_id, ProjectState.PROCESSING.value)

    # ★ 核心：同步调用子智能体，await 拿到 urls
    sub = await _call_sub_agent_sync(db, request.project_id, target_step, state)
    urls = sub["urls"]
    sub_result = sub["result"]

    # 出错处理
    if isinstance(sub_result, dict) and (sub_result.get("error") or sub_result.get("success") is False):
        err_msg = sub_result.get("error") or "子智能体执行失败"
        ProjectService.update_project_state(db, request.project_id, ProjectState.FAILED.value)
        return GenerateResponse(
            project_id=request.project_id,
            status="error",
            message=f"生成失败：{err_msg}。请重试或调整需求。",
            urls=[],
            current_step=target_step,
            data={"action": action, "step": target_step, "error": err_msg},
        )

    # 成功后更新项目 state（让后续 dispatch 能拿到资产）
    if target_step == "generate_reference":
        ref_imgs = (sub_result.get("reference_images") or []) if isinstance(sub_result, dict) else []
        if ref_imgs:
            # 重新加载 state 里的 reference_images（子智能体已落库）
            state["reference_images"] = [
                {"id": a.id, "name": a.name, "file_url": a.file_url, "url": a.file_url}
                for a in AssetService.get_reference_images(db, request.project_id)
            ]
    elif target_step == "generate_refined_image":
        if isinstance(sub_result, dict) and sub_result.get("asset_id"):
            state["refined_image_asset_id"] = sub_result["asset_id"]
            state["refined_image_url"] = sub_result.get("file_url") or sub_result.get("image_url")
    elif target_step == "generate_3d_model":
        if isinstance(sub_result, dict) and sub_result.get("asset_id"):
            state["model_3d_asset_id"] = sub_result["asset_id"]
            ProjectService.update_project_state(
                db, request.project_id, ProjectState.COMPLETED.value
            )
    elif target_step == "generate_poster":
        # 海报落库后更新 state（海报和产品图都用 product_image asset_type，靠 extra_data.tool 区分）
        if isinstance(sub_result, dict):
            poster_asset_id = sub_result.get("asset_id") or sub_result.get("poster", {}).get("asset_id")
            if poster_asset_id:
                state["poster_image_asset_id"] = poster_asset_id

    # 记录刚完成的步骤，让下一轮意图识别感知上下文
    design_brief["last_completed_step"] = target_step
    ProjectService.update_design_brief(db, request.project_id, design_brief)
    state["design_brief"] = design_brief
    state["last_completed_step"] = target_step

    # 让 MainAgent 结合 WorkflowState 生成自然追问/确认话术
    follow_up = await MainAgent.generate_follow_up_reply(
        target_step=target_step,
        urls=urls,
        state=state,
        user_message=request.message,
        history=state.get("history", ""),
    )

    return GenerateResponse(
        project_id=request.project_id,
        status="waiting_confirm",
        message=follow_up,
        urls=urls,
        current_step=target_step,
        data={
            "action": action,
            "step": target_step,
            "asset_ids": sub["asset_ids"],
            "next_options": _suggest_next_steps(target_step, state),
        },
    )


# ==================== LangGraph Workflow 端点（interrupt/resume 模式） ====================

from app.graph import langgraph_workflow as _lgw
from app.graph.state import build_state_from_project, WorkflowState
from langgraph.types import Command
# NodeInterrupt 已删除（2026-07-07：标准模式不再从 graph 内抛出 NodeInterrupt）


@router.post("/workflow/generate", response_model=WorkflowResponse)
async def workflow_generate(
    request: WorkflowGenerateRequest,
    db: Session = Depends(get_db),
):
    """
    LangGraph 工作流入口（POST 模式）。

    首次启动（resume=False）：
        - 从 DB 读取项目资产，构建 WorkflowState
        - graph.invoke() 跑起，遇到 confirm_node 的 interrupt() 自动挂起
        - 返回 waiting_confirm，前端展示图片 + 按钮

    续跑（resume=True）：
        - 前端点按钮后 POST 本接口，action=confirm/regenerate，携带 feedback/screenshot_urls
        - Command(resume={...}) 续跑 graph
        - 正常完成 → 返回 completed
        - 又遇 interrupt → 返回 waiting_confirm

    前端流程（以效果图生成为例）：
        1. POST /workflow/generate（resume=False）→ 收到 waiting_confirm，展示效果图 + [满意] [重试]
        2. 用户点 [满意] → POST /workflow/generate（resume=True, action="confirm"）
           或用户点 [重试] + 填写反馈 → POST /workflow/generate（resume=True, action="regenerate", feedback="..."）
        3. 重复直到完成或达到迭代上限
    """
    project = get_project_or_404(db, request.project_id)

    # 2026-07-06 修复：先记 user_message 事件
    # （supervisor 的 chat_history 是从 ProjectEvent 表拉的，必须在 graph 跑之前写入，
    #  否则 LLM 看不到本轮用户消息，把"你好"误判成"空项目"返回幽灵 waiting_confirm）
    # 2026-07-08 修复：resume 时也写。原因是前端 user 看完精细图后通过 message 反馈"换金属腿"，
    # 此时 resume=True，但 supervisor 需要从 chat_history 看到这条消息才能正确决策派回 refined。
    if request.message:
        EventService.create_event(
            db, request.project_id, "user_message",
            request.message, {"message": request.message},
            audience=AUDIENCE_SYSTEM,
        )

    # 草图上传
    if request.sketch_url:
        sketch = AssetService.get_sketch(db, request.project_id)
        if sketch:
            AssetService.delete_asset(db, sketch.id)
        from app.models.schemas import AssetType as AssetTypeEnum
        AssetService.create_asset(
            db=db,
            project_id=request.project_id,
            asset_type=AssetTypeEnum.SKETCH.value,
            name="手绘草图",
            file_url=request.sketch_url,
        )
        ProjectService.update_project_state(db, request.project_id, ProjectState.SKETCH_UPLOADED.value)

    # 读取 DB 已有资产，构建 state（2026-07-03：补全 display_board 与 ppt 读取）
    reference_assets = AssetService.get_reference_images(db, request.project_id)
    sketch_asset = AssetService.get_sketch(db, request.project_id)
    refined_asset = AssetService.get_refined_image(db, request.project_id)
    model_3d_asset = AssetService.get_model_3d(db, request.project_id)
    product_assets = AssetService.get_product_images(db, request.project_id)
    poster_assets = AssetService.get_poster_images(db, request.project_id)
    display_board_assets = AssetService.get_display_boards(db, request.project_id)
    ppt_asset = AssetService.get_ppt(db, request.project_id)

    requirement = project.requirement or request.message or ""
    if request.message and not project.requirement:
        requirement = request.message

    reference_images = [
        {"id": a.id, "name": a.name, "file_url": a.file_url, "url": a.file_url}
        for a in reference_assets
    ]

    thread = {"configurable": {"thread_id": request.project_id}}

    state: Dict[str, Any] = {}  # 兜底：ainvoke 未赋值时 except 也能安全读
    try:
        if request.resume:
            # 续跑：Command(resume) 携带用户在 interrupt 节点的选择
            resume_value = {
                "action": request.action,
                "feedback": request.feedback,
                "screenshot_urls": request.screenshot_urls or [],
                "step": None,
            }
            logger.info(f"[workflow] resume with: {resume_value}")
            # 2026-07-08 修复：resume 时把 message 注入 chat_history 写进 checkpoint。
            # 原因：supervisor_decide 从 state["chat_history"] 读最新用户消息，
            # interrupt 节点重跑时不传 input，必须先 aupdate_state 才能让 supervisor 看到本轮反馈。
            # 重要：AsyncSqliteSaver 只接受 a* 异步方法，同步 get_state/update_state 在主 async 线程会抛错。
            if request.message:
                try:
                    snapshot = await _lgw.compiled_graph.aget_state(thread)
                    cur_chat = (snapshot.values or {}).get("chat_history") or []
                    cur_chat = cur_chat + [{"role": "user", "content": request.message}]
                    await _lgw.compiled_graph.aupdate_state(thread, {"chat_history": cur_chat})
                    logger.info(f"[workflow] resume: chat_history +1 (msg={request.message[:40]!r})")
                except Exception as e:
                    logger.warning(f"[workflow] update_state 注入 chat_history 失败: {e}")
            state = await _lgw.compiled_graph.ainvoke(Command(resume=resume_value), thread)
        else:
            # 首次启动：构造初始 state
            # 2026-07-03：使用路由层 _infer_steps 纯规则预生成 steps（替代 planner_node）
            # _infer_steps 入参需要 state 字段（AssetService 读出来的 id/ids 都填到对应字段）
            infer_state = {
                "sketch_asset_id": sketch_asset.id if sketch_asset else None,
                "refined_image_asset_id": refined_asset.id if refined_asset else None,
                "model_3d_asset_id": model_3d_asset.id if model_3d_asset else None,
                "display_board_asset_ids": [a.id for a in display_board_assets],
                "product_image_asset_ids": [a.id for a in product_assets],
                "ppt_outline_asset_id": None,  # 暂未单独存表
                "ppt_asset_id": ppt_asset.id if ppt_asset else None,
            }
            inferred_steps = _infer_steps(infer_state)
            target_step = inferred_steps[0] if inferred_steps else None

            init_state: Dict[str, Any] = {
                "project_id": request.project_id,
                "requirement": requirement,
                "message": request.message,
                "target": project.target or "",
                "design_brief": project.design_brief or {},
                "plan": project.plan or {},
                "steps": inferred_steps,
                "current_step_index": -1,
                "target_step": target_step,
                "reference_images": reference_images,
                "sketch_asset_id": sketch_asset.id if sketch_asset else None,
                "refined_image_asset_id": refined_asset.id if refined_asset else None,
                "refined_image_url": refined_asset.file_url if refined_asset else None,
                "model_3d_asset_id": model_3d_asset.id if model_3d_asset else None,
                "screenshot_urls": request.screenshot_urls or [],
                "display_board_asset_ids": [a.id for a in display_board_assets],
                "product_image_asset_ids": [a.id for a in product_assets],
                "poster_asset_id": poster_assets[0].id if poster_assets else None,
                "ppt_outline_asset_id": None,
                "ppt_asset_id": ppt_asset.id if ppt_asset else None,
                "refine_feedback": request.feedback,
                "refine_iteration_count": 0,
                "fine_tune_choice": None,
                "refined_image_prompt": None,
                "awaiting_confirmation": None,
                "regenerate_current_step": False,
                "results": {},
                "errors": {},
                "current_step": None,
                "current_state": "init",
                "is_complete": False,
                "error_message": None,
                "agent_runs": [],
                "artifact_log": [],
                # ===== Supervisor 多智能体对话历史 =====
                # 从 ProjectEvent 表里拉历史对话，让 supervisor 能看到完整上下文
                # （包括之前几轮的用户反馈、确认、追问等）
                "chat_history": EventService.get_chat_history(db, request.project_id, limit=20),
                "supervisor_decision": None,
                "supervisor_decision_history": [],
            }
            ProjectService.update_project_state(db, request.project_id, ProjectState.PROCESSING.value)
            logger.info(f"[workflow] 启动 graph，project_id={request.project_id}")
            state = await _lgw.compiled_graph.ainvoke(init_state, thread)

        # 2026-07-07 修复：langgraph v1.x 把 interrupt() 写入返回值 __interrupt__ 字段，不抛异常。
        # 必须先于 is_complete 判断检查 __interrupt__，否则会落到"步骤「None」已完成"的错误分支。
        if isinstance(state, dict) and "__interrupt__" in state:
            iv = state.get("__interrupt__")
            first = iv[0] if isinstance(iv, list) and iv else iv
            interrupt_value = first.value if hasattr(first, "value") else (first or {})
            if not isinstance(interrupt_value, dict):
                interrupt_value = {}
            current_step = interrupt_value.get("step", "")
            cleaned_state = {k: v for k, v in state.items() if k != "__interrupt__"}
            logger.info(f"[workflow] interrupt (post-invoke): step={current_step}, value={interrupt_value}")
            urls = _extract_urls_from_state(db, cleaned_state, current_step)
            return WorkflowResponse(
                project_id=request.project_id,
                status="waiting_upload",
                message=interrupt_value.get("message") or f"「{current_step}」已完成，请{_interrupt_action_label(interrupt_value.get('action'))}后继续",
                urls=urls,
                current_step=current_step,
                is_interrupted=True,
                data={
                    "interrupt_value": interrupt_value,
                },
            )

    except Exception as e:
        # 兼容老版本 langgraph（GraphInterrupt 抛异常模式）
        # 草图缺失、3D截图缺失两种情况会触发 interrupt。
        if "__interrupt__" in (state or {}):
            iv = state.get("__interrupt__")
            first = iv[0] if isinstance(iv, list) and iv else iv
            interrupt_value = first.value if hasattr(first, "value") else (first or {})
            if not isinstance(interrupt_value, dict):
                interrupt_value = {}
            current_step = interrupt_value.get("step", "")
            state = {k: v for k, v in (state or {}).items() if k != "__interrupt__"}
            logger.info(f"[workflow] interrupt: step={current_step}, value={interrupt_value}")
            urls = _extract_urls_from_state(db, state, current_step)
            return WorkflowResponse(
                project_id=request.project_id,
                status="waiting_upload",
                message=interrupt_value.get("message") or f"「{current_step}」已完成，请{_interrupt_action_label(interrupt_value.get('action'))}后继续",
                urls=urls,
                current_step=current_step,
                is_interrupted=True,
                data={
                    "interrupt_value": interrupt_value,
                },
            )

        err_str = str(e)
        logger.error(f"[workflow] 执行异常: {err_str}", exc_info=True)
        ProjectService.update_project_state(db, request.project_id, ProjectState.FAILED.value)
        return WorkflowResponse(
            project_id=request.project_id,
            status="error",
            message=f"执行出错：{err_str}",
            urls=[],
            current_step=None,
            is_interrupted=False,
        )

    # 正常完成
    final_state = state
    final_step = final_state.get("current_step", "")
    is_complete = final_state.get("is_complete", False) or final_state.get("current_state") == "completed"
    error_msg = final_state.get("error_message")

    if error_msg:
        ProjectService.update_project_state(db, request.project_id, ProjectState.FAILED.value)
        return WorkflowResponse(
            project_id=request.project_id,
            status="error",
            message=f"流程出错：{error_msg}",
            urls=_extract_urls_from_state(db, final_state, final_step),
            current_step=final_step,
            is_interrupted=False,
        )

    if is_complete:
        ProjectService.update_project_state(db, request.project_id, ProjectState.COMPLETED.value)

    urls = _extract_urls_from_state(db, final_state, final_step)

    # 2026-07-06 修复：supervisor 直答（non_design/clarify/identity/chat）捞出来
    # supervisor_entry_node 写 chat_history 的最后一条 assistant 且 source 以 direct_reply 结尾
    # 时，把它当 message 返回，避免 LLM 写完回复但前端拿不到
    final_chat_history = final_state.get("chat_history") or []
    supervisor_reply = ""
    supervisor_chatted = False
    for msg in reversed(final_chat_history):
        if msg.get("role") == "assistant":
            src = msg.get("source", "")
            # direct_reply: 非设计类对话直答
            # supervisor_follow_up: 设计步骤完成后的追问话术
            if src.endswith("direct_reply") or src.endswith("follow_up") or msg.get("action_type") in {"non_design", "clarify"}:
                supervisor_reply = (msg.get("content") or "").strip()
                supervisor_chatted = True
            break

    if supervisor_reply:
        # 有追问话术（直答或步骤追问），作为 message 返回
        message = supervisor_reply
        status = "completed"
    elif is_complete:
        message = "全部生成完成！"
        status = "completed"
    elif error_msg:
        message = f"流程出错：{error_msg}"
        status = "error"
    elif final_state.get("awaiting_confirmation"):
        # 2026-07-07 修复：标准 Supervisor 模式下，PPT 大纲等待确认的"挂起"状态
        # 不再走 interrupt 路径，而是在 routes 层显式返回 waiting_confirmation
        # 让前端展示大纲并提示"请确认是否继续生成 PPT"。
        awaiting_step = final_state.get("awaiting_confirmation")
        _AWAITING_LABELS = {
            "generate_ppt_outline": "PPT 大纲已生成，请查看后回复「继续」生成完整 PPT",
        }
        message = _AWAITING_LABELS.get(
            awaiting_step,
            f"步骤「{awaiting_step}」已完成，请确认后继续"
        )
        status = "waiting_confirmation"
    else:
        message = f"步骤「{final_step}」已完成"
        status = "completed"

    response_data: Dict[str, Any] = {
        "asset_ids": _extract_asset_ids(final_state),
        "current_state": final_state.get("current_state"),
        "awaiting_confirmation": final_state.get("awaiting_confirmation"),
    }
    if supervisor_chatted and final_chat_history:
        response_data["chat_history"] = final_chat_history
        response_data["action_type"] = (
            final_chat_history[-1].get("action_type", "design")
            if final_chat_history else "design"
        )

    return WorkflowResponse(
        project_id=request.project_id,
        status=status,
        message=message,
        urls=urls,
        current_step=final_step,
        is_interrupted=False,
        data=response_data,
    )


def _extract_urls_from_state(db: Session, state: Dict[str, Any], step: str) -> List[str]:
    """从 state 中提取当前步骤相关的资产 URL"""
    urls: List[str] = []
    if step == "generate_reference":
        for img in state.get("reference_images", []):
            url = img.get("file_url") or img.get("url") or ""
            if url:
                urls.append(url)
    elif step == "generate_refined_image":
        url = state.get("refined_image_url") or ""
        if url:
            urls.append(url)
    elif step == "generate_3d_model":
        asset_id = state.get("model_3d_asset_id")
        if asset_id:
            asset = AssetService.get_asset(db, asset_id)
            if asset and asset.file_url:
                urls.append(asset.file_url)
    elif step == "generate_display_board":
        urls.extend(state.get("display_board_asset_ids", []))
    elif step == "generate_product_image":
        urls.extend(state.get("product_image_asset_ids", []))
    elif step == "generate_ppt":
        url = state.get("ppt_asset_id") or ""
        if url:
            urls.append(url)
    return urls


def _extract_asset_ids(state: Dict[str, Any]) -> Dict[str, Any]:
    """从 state 中提取所有资产 ID"""
    return {
        "reference_images": [img.get("id") for img in state.get("reference_images", []) if img.get("id")],
        "refined_image_asset_id": state.get("refined_image_asset_id"),
        "model_3d_asset_id": state.get("model_3d_asset_id"),
        "display_board_asset_ids": state.get("display_board_asset_ids", []),
        "product_image_asset_ids": state.get("product_image_asset_ids", []),
        "poster_asset_id": state.get("poster_asset_id"),
        "ppt_asset_id": state.get("ppt_asset_id"),
    }


def _interrupt_action_label(action: Optional[str]) -> str:
    """将 interrupt action 映射为用户友好的提示文字"""
    labels = {
        "sketch_upload": "上传草图",
        "upload_3d_screenshot": "上传3D截图",
        "ppt_outline_confirm": "确认大纲",
    }
    return labels.get(action, "操作") if action else "操作"


def _suggest_next_steps_for_workflow(step: str, state: Dict[str, Any]) -> List[Dict[str, str]]:
    """基于当前步骤，给前端返回可操作的按钮（LangGraph workflow 专用）"""
    if step == "generate_refined_image":
        return [
            {"action": "confirm", "label": "满意，下一步生成3D模型"},
            {"action": "regenerate", "label": "重新生成效果图"},
        ]
    if step == "generate_3d_model":
        return [
            {"action": "confirm", "label": "确认截图，继续生成展板图"},
            {"action": "regenerate", "label": "重新生成3D模型"},
        ]
    if step == "upload_3d_screenshot":
        return [
            {"action": "upload_screenshot", "label": "上传3D截图", "required": True},
        ]
    if step == "generate_ppt_outline":
        return [
            {"action": "confirm", "label": "满意，生成PPT"},
            {"action": "regenerate", "label": "重新生成大纲"},
        ]
    return []


def _suggest_next_steps(current_step: str, state: Dict[str, Any]) -> List[Dict[str, str]]:
    """基于当前已完成步骤，列出下一步可选操作（给前端按钮用）"""
    if current_step == "generate_refined_image":
        return [
            {"action": "confirm", "label": "OK，下一步生成3D", "step": "generate_3d_model"},
            {"action": "regenerate", "label": "重新生成效果图", "step": "generate_refined_image"},
        ]
    if current_step == "generate_3d_model":
        return [
            {"action": "confirm", "label": "OK，先生成展板图", "step": "generate_display_board"},
            {"action": "regenerate", "label": "重新生成3D", "step": "generate_3d_model"},
        ]
    if current_step == "generate_display_board":
        return [
            {"action": "confirm", "label": "OK，下一步生成产品图", "step": "generate_product_image"},
            {"action": "regenerate", "label": "重新生成展板图", "step": "generate_display_board"},
        ]
    if current_step == "generate_product_image":
        return [
            {"action": "confirm", "label": "OK，下一步生成PPT", "step": "generate_ppt_outline"},
            {"action": "regenerate", "label": "重新生成产品图", "step": "generate_product_image"},
        ]
    if current_step == "generate_ppt_outline":
        return [
            {"action": "confirm", "label": "OK，生成PPT", "step": "generate_ppt"},
            {"action": "regenerate", "label": "重新生成大纲", "step": "generate_ppt_outline"},
        ]
    return []


def _build_step_data(state: Dict[str, Any], current_step: Optional[str]) -> Optional[Dict[str, Any]]:
    """根据当前步骤构建 data 字段"""
    if not current_step:
        return None

    data = {}
    results = state.get("results", {})

    if current_step == "generate_refined_image":
        data["refined_image"] = results.get("generate_refined_image", {})
    elif current_step == "generate_3d_model":
        data["model_3d"] = results.get("generate_3d_model", {})
    elif current_step == "generate_display_board":
        data["display_board"] = results.get("generate_display_board", {})
    elif current_step == "generate_product_image":
        data["product_image"] = results.get("generate_product_image", {})
    elif current_step == "generate_ppt_outline":
        data["ppt_outline"] = results.get("generate_ppt_outline", {})
    elif current_step == "generate_ppt":
        data["ppt"] = results.get("generate_ppt", {})

    return data if data else None


# ========== 以下端点保留 ==========

@router.get("/{project_id}", response_model=ProjectResponse)
async def get_project(project_id: str, db: Session = Depends(get_db)):
    """获取项目详情"""
    project = get_project_or_404(db, project_id)
    return build_project_response(db, project)


@router.get("/{project_id}/events", response_model=list[ProjectEventResponse])
async def get_project_events(project_id: str, limit: int = 100, db: Session = Depends(get_db)):
    """获取项目事件日志（用于审计/调试，对话模式不再依赖此端点）"""
    get_project_or_404(db, project_id)
    events = EventService.get_events(db, project_id, limit)
    return [
        ProjectEventResponse(
            id=e.id,
            project_id=e.project_id,
            event_type=e.event_type,
            message=e.message,
            data=e.data or {},
            created_at=e.created_at
        )
        for e in events
    ]


# 注：对话模式不再需要 SSE 流式端点
# /generate 路由直接同步返回 urls + 追问，前端无需 EventSource
# 2026-07-03：删除 /projects/analyze 和 /projects/{id}/reference 端点（不再需要 LLM 制定计划，路由层 infer_steps 接管）


@router.post("/{project_id}/sketch/upload", response_model=ProjectResponse)
async def upload_sketch(
    project_id: str,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """上传人工手绘草图"""
    project = get_project_or_404(db, project_id)

    allowed_types = ["image/jpeg", "image/png", "image/webp"]
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail=f"不支持的文件类型: {file.content_type}")

    EventService.log_user_action(db, project_id, "upload_sketch", {"filename": file.filename})

    asset = await AssetService.create_asset_from_upload(
        db=db,
        project_id=project_id,
        file=file,
        asset_type="sketch",
        name=f"手绘草图_{file.filename}"
    )

    ProjectService.update_project_state(db, project_id, "sketch_uploaded")

    project = ProjectService.get_project(db, project_id)
    return build_project_response(db, project)


class SketchUploadRequest(BaseModel):
    """草图URL上传请求"""
    sketch_url: str = Field(..., description="草图COS URL")


@router.post("/{project_id}/sketch", response_model=ProjectResponse)
async def create_sketch_from_url(
    project_id: str,
    request: SketchUploadRequest,
    db: Session = Depends(get_db)
):
    """通过URL创建草图记录（前端上传COS后调用此接口）"""
    project = get_project_or_404(db, project_id)

    EventService.log_user_action(db, project_id, "upload_sketch", {"url": request.sketch_url})

    from app.models.schemas import AssetType
    asset = AssetService.create_asset(
        db=db,
        project_id=project_id,
        asset_type=AssetType.SKETCH.value,
        name="手绘草图",
        file_url=request.sketch_url,
    )

    ProjectService.update_project_state(db, project_id, "sketch_uploaded")

    project = ProjectService.get_project(db, project_id)
    return build_project_response(db, project)


@router.delete("/{project_id}", status_code=204)
async def delete_project(project_id: str, db: Session = Depends(get_db)):
    """删除项目"""
    get_project_or_404(db, project_id)

    EventService.create_event(
        db, project_id, "project_deleted", f"项目删除: {project_id}",
        audience=AUDIENCE_SYSTEM,
    )
    ProjectService.delete_project(db, project_id)
