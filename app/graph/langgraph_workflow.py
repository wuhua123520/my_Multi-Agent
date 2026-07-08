"""LangGraph 1.x 多智能体协同工作流（设计工坊主流程）

架构：标准 LangGraph Supervisor 模式
  START → supervisor → [agent] → route_after_agent → supervisor / __end__

节点：
  - supervisor: 唯一 LLM 调用点，分诊 + 决策 + 追问话术
  - refined_image_agent_node: 调用 RefinedImageAgent（生成精细效果图）
  - model_3d_agent_node: 调用 Model3DAgent（生成3D模型）
  - display_board_agent_node: 调用 DisplayBoardAgent（生成展板图）
  - product_image_agent_node: 调用 ProductImageAgent（生成产品图）
  - ppt_agent_node: 调用 PPTAgent（大纲完成后等用户确认，再生成PPT）
  - finish_node: 完成/失败处理

Router（条件边）：
  - supervisor 决策派 agent → 对应 agent 节点
  - 每个 agent 完成后 → route_after_agent → 回 supervisor / 结束
  - 3D截图缺失 → interrupt 等上传（唯一保留的阻塞点）

interrupt 仅用于两个真正阻塞的操作：
  1. 草图缺失 → supervisor 节点内部 interrupt
  2. 3D截图缺失 → route_after_agent 内 interrupt
"""

import logging
import os
import sqlite3
from contextlib import contextmanager
from typing import Literal, Dict, Any, Optional
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command  # interrupt 在 route_after_agent 和 supervisor_node 中使用

from app.graph.state import (
    WorkflowState,
    ArtifactLogEntry,
    append_artifact,
    get_current_artifact,
    get_latest_iteration,
    _make_entry,
)
from app.models.db import ProjectState
from app.core.database import SessionLocal
from app.core.config import settings

# 注意：路由层 helper 用的是 lazy import（在 agent_loop_node 内），避免循环依赖
# routes_projects.py 顶部会 import compiled_graph（本模块），所以这里不能顶层 import

logger = logging.getLogger(__name__)

# ==================== 全局常量 ====================
REFINE_MAX_ITERATIONS = 3  # 精细图最大迭代次数（PRD §8：受迭代上限约束）

# 完整 step 序列（用于 asset_field 映射）
ALL_STEPS_LIST = [
    "generate_refined_image",
    "generate_3d_model",
    "generate_display_board",
    "generate_product_image",
    "generate_ppt_outline",
    "generate_ppt",
]

# 步骤定义顺序（线性流水线）
STEP_SEQUENCE = [
    "generate_refined_image",
    "generate_3d_model",
    "generate_display_board",
    "generate_product_image",
    "generate_ppt_outline",
    "generate_ppt",
]


# ==================== 辅助函数 ====================


@contextmanager
def _open_db():
    """每个节点独立创建 session，避免把 Session 放进 state（会破坏 checkpoint 序列化）"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _resolve_start_index(state: WorkflowState) -> int:
    """
    确定从哪个步骤索引开始执行。

    优先级：
    1. target_step 指定 → 从 target_step 索引开始
    2. regenerate_current_step → 从 current_step_index 开始（重新执行当前步骤）
    3. 正常继续 → current_step_index + 1（从下一步继续）
    4. 首次执行 → 0
    """
    steps = state.get("steps", [])
    target_step = state.get("target_step")
    current_index = state.get("current_step_index", -1)
    regenerate = state.get("regenerate_current_step", False)

    if target_step:
        for i, s in enumerate(steps):
            if s == target_step:
                logger.info(f"[router] 使用 target_step={target_step}, index={i}")
                return i

    if regenerate:
        start = max(0, current_index)
        logger.info(f"[router] 重新生成模式，从 index={start} 开始")
        return start

    # 正常继续：current_step_index=-1 表示首次执行，+1=0
    return current_index + 1


def _is_step_in_plan(step: str, plan_steps: list) -> bool:
    """检查步骤是否在当前 plan 中"""
    return step in plan_steps


def _append_asset(
    state: WorkflowState,
    asset_id: str,
    asset_type: str,
    asset_url: str,
    name: str,
    source_node: str,
    parent_asset_ids: list,
    extra_data: Optional[Dict[str, Any]] = None,
) -> None:
    """
    向产物清单追加条目（追加式合并）。

    Args:
        state: 当前工作流状态
        asset_id: 资产 ID
        asset_type: 资产类型（与 AssetType 枚举对应）
        asset_url: 预览 URL
        name: 资产名称
        source_node: 产生该资产的节点名
        parent_asset_ids: 上游资产 ID 列表（血缘）
        extra_data: 额外数据（prompt、参数等）
    """
    log: list = state.get("artifact_log", [])
    iteration = get_latest_iteration(log, asset_type) + 1
    entry = _make_entry(
        asset_id=asset_id,
        asset_type=asset_type,
        asset_url=asset_url,
        name=name,
        source_node=source_node,
        parent_asset_ids=parent_asset_ids,
        iteration=iteration,
        extra_data=extra_data,
    )
    state["artifact_log"] = append_artifact(log, entry)


# ==================== 节点定义 ====================
# 2026-07-03：planner_node 已删除（架构改造：路由层 infer_steps 替代）。
# 路由层 infer_steps(state) 纯规则预生成完整 step 序列，supervisor 直接派活。
# sketch_gate_node 已删除：草图闸门逻辑移入 supervisor_node 内部（interrupt 等上传）。


async def reference_agent_node(state: WorkflowState) -> WorkflowState:
    """ReferenceAgent 节点：生成参考图"""
    from app.agents import ReferenceAgent
    from app.services import (
        ProjectService, AssetService,
        create_agent_run, complete_agent_run, fail_agent_run,
        EventService,
    )

    with _open_db() as db:
        project_id = state["project_id"]
        requirement = state.get("requirement", "")
        design_brief = state.get("design_brief", {})

        run = create_agent_run(db, project_id, "reference")
        try:
            EventService.log_agent_start(db, project_id, "reference")
            # SSE: 节点开始
            EventService.create_event(db, project_id, "step_start",
                "正在生成参考图，请稍候...",
                {"step": "generate_reference", "agent": "reference"})
            result = await ReferenceAgent.generate_reference_images(
                db=db,
                project_id=project_id,
                requirement=requirement,
                design_brief=design_brief,
            )

            reference_asset_ids = [r.get("id") for r in result.get("reference_images", []) if r.get("id")]

            updates: WorkflowState = {
                "reference_images": result.get("reference_images", []),
                "design_brief": result.get("design_brief", design_brief),
                "current_step": "generate_reference",
                "current_state": "reference_ready",
                "results": {**state.get("results", {}), "reference": result},
            }
            state.update(updates)

            # 产物清单追加（血缘：sketch → reference）
            for r in result.get("reference_images", []):
                rid = r.get("id")
                if rid:
                    _append_asset(
                        state=state,
                        asset_id=rid,
                        asset_type="reference",
                        asset_url=r.get("file_url") or r.get("url", ""),
                        name=r.get("name") or f"参考图_{rid[:8]}",
                        source_node="reference_agent",
                        parent_asset_ids=[sid for sid in [state.get("sketch_asset_id")] if sid],
                    )

            ProjectService.update_design_brief(db, project_id, state["design_brief"])
            ProjectService.update_project_state(db, project_id, ProjectState.REFERENCE_READY.value)
            ProjectService.update_current_step(db, project_id, "generate_reference")
            complete_agent_run(db, run.id, result)
            EventService.log_agent_complete(db, project_id, "reference", result)
            # SSE: 节点完成，询问用户确认
            EventService.create_event(db, project_id, "step_complete",
                "参考图已生成，您看满意吗？满意后我将继续生成效果图和3D模型。",
                {"step": "generate_reference", "agent": "reference",
                 "reference_count": len(result.get("reference_images", [])),
                 "asset_ids": [r.get("id") for r in result.get("reference_images", []) if r.get("id")]})

            logger.info(f"[reference] 完成: 生成 {len(result.get('reference_images', []))} 张参考图")

        except Exception as e:
            logger.error(f"[reference] 失败: {e}")
            state["error_message"] = str(e)
            state["current_state"] = "failed"
            fail_agent_run(db, run.id, str(e))
            EventService.log_agent_error(db, project_id, "reference", str(e))

    return state


async def refined_image_agent_node(state: WorkflowState) -> WorkflowState:
    """RefinedImageAgent 节点：图生图生成精细效果图"""
    from app.agents import RefinedImageAgent
    from app.services import (
        ProjectService, AssetService,
        create_agent_run, complete_agent_run, fail_agent_run,
        EventService,
    )

    with _open_db() as db:
        project_id = state["project_id"]
        sketch_asset_id = state.get("sketch_asset_id")
        reference_images = state.get("reference_images", [])
        design_brief = state.get("design_brief", {})

        # 优先使用参考图（参考图链路），没有参考图则用草图（草图链路）
        reference_image_url = None
        if reference_images:
            first_ref = reference_images[0]
            if isinstance(first_ref, dict):
                reference_image_url = first_ref.get("file_url") or first_ref.get("url")
            elif isinstance(first_ref, str):
                reference_image_url = first_ref

        sketch_path = ""
        if sketch_asset_id:
            sketch = AssetService.get_asset(db, sketch_asset_id)
            sketch_path = sketch.file_url if sketch else ""

        # 既没有参考图也没有草图 → 等待上传
        if not reference_image_url and not sketch_path:
            state["current_state"] = "waiting_for_sketch"
            state["error_message"] = "waiting_for_sketch"
            EventService.create_event(db, project_id, "step_blocked",
                "缺少参考图或草图，无法生成效果图",
                {"step": "generate_refined_image", "reason": "no_input"})
            return state

        refine_feedback = state.get("refine_feedback")

        run = create_agent_run(db, project_id, "refined_image", "generate_refined_image")
        # 进入节点时清空旧产物，避免半路失败时前端读到上一次的值
        state["refined_image_asset_id"] = None
        state["refined_image_url"] = None
        try:
            EventService.log_agent_start(db, project_id, "refined_image", "generate_refined_image")
            iteration = state.get("refine_iteration_count", 0)
            EventService.create_event(db, project_id, "step_start",
                "正在生成精细效果图，请稍候...",
                {"step": "generate_refined_image", "agent": "refined_image",
                 "input_type": "reference" if reference_image_url else "sketch",
                 "iteration": iteration,
                 "has_feedback": bool(refine_feedback)})

            result = await RefinedImageAgent.generate_refined_image(
                db=db,
                project_id=project_id,
                sketch_path=sketch_path,
                design_brief=design_brief,
                reference_image_url=reference_image_url,
                user_feedback=refine_feedback,
            )

            updates: WorkflowState = {
                "refined_image_asset_id": result.get("asset_id"),
                "refined_image_url": result.get("file_url"),
                "refine_iteration_count": iteration + 1,
                "refine_feedback": None,  # 本轮消费完，清除
                "current_step": "generate_refined_image",
                "results": {**state.get("results", {}), "generate_refined_image": result},
            }
            state.update(updates)

            # 产物清单追加（血缘：reference/sketch → refined_image）
            refined_asset_id = result.get("asset_id")
            if refined_asset_id:
                parent_ids = []
                if reference_images:
                    parent_ids = [r.get("id") for r in reference_images if r.get("id")]
                elif sketch_asset_id:
                    parent_ids = [sketch_asset_id]
                _append_asset(
                    state=state,
                    asset_id=refined_asset_id,
                    asset_type="refined_image",
                    asset_url=result.get("file_url", ""),
                    name=f"精细效果图_v{iteration + 1}",
                    source_node="refined_image_agent",
                    parent_asset_ids=parent_ids,
                    extra_data={"iteration": iteration + 1, "feedback_used": refine_feedback},
                )

            ProjectService.update_current_step(db, project_id, "generate_refined_image")
            complete_agent_run(db, run.id, result)
            EventService.log_agent_complete(db, project_id, "refined_image", result)
            EventService.create_event(db, project_id, "step_complete",
                "效果图已生成，您看满意吗？满意后我将继续生成3D模型。",
                {"step": "generate_refined_image", "agent": "refined_image",
                 "asset_id": result.get("asset_id"),
                 "file_url": result.get("file_url")})

            logger.info(f"[refined_image] 完成: {result.get('asset_id')}")

            # 2026-07-08 修复：精细效果图完成后必须写 awaiting_confirmation，
            # 否则 supervisor 下一轮不知道要"等用户确认"，会路由回 refined_image_agent
            # 形成循环（v1→v2→v3 重复跑 3 次 MCP）。
            # 必须同时写到 state，因为节点返回的是 state，updates 已经合并过。
            state["awaiting_confirmation"] = "generate_refined_image"
            state["current_state"] = "paused"

        except Exception as e:
            logger.error(f"[refined_image] 失败: {e}")
            state["error_message"] = str(e)
            state["current_state"] = "failed"
            fail_agent_run(db, run.id, str(e))
            EventService.log_agent_error(db, project_id, "refined_image", str(e))

    return state


async def model_3d_agent_node(state: WorkflowState) -> WorkflowState:
    """Model3DAgent 节点：精细图 → 3D 模型"""
    from app.agents import Model3DAgent
    from app.services import (
        ProjectService, AssetService,
        create_agent_run, complete_agent_run, fail_agent_run,
        EventService,
    )

    with _open_db() as db:
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})

        refined_image_url = state.get("refined_image_url")
        if not refined_image_url:
            refined_asset_id = state.get("refined_image_asset_id")
            if refined_asset_id:
                refined = AssetService.get_asset(db, refined_asset_id)
                if refined:
                    refined_image_url = refined.file_url or refined.file_path

        if not refined_image_url:
            state["error_message"] = "缺少精细效果图 URL"
            state["current_state"] = "failed"
            return state

        run = create_agent_run(db, project_id, "model_3d", "generate_3d_model")
        try:
            EventService.log_agent_start(db, project_id, "model_3d", "generate_3d_model")
            EventService.create_event(db, project_id, "step_start",
                "正在生成3D模型，请稍候...",
                {"step": "generate_3d_model", "agent": "model_3d",
                 "refined_image_url": refined_image_url})
            result = await Model3DAgent.generate_3d_model(
                db=db,
                project_id=project_id,
                refined_image_url=refined_image_url,
                refined_image_description=design_brief.get("description", ""),
                user_requirement=design_brief.get("requirement", ""),
            )

            updates: WorkflowState = {
                "model_3d_asset_id": result.get("asset_id"),
                "current_step": "generate_3d_model",
                "results": {**state.get("results", {}), "generate_3d_model": result},
            }
            state.update(updates)

            # 产物清单追加（血缘：refined_image → model_3d）
            model_asset_id = result.get("asset_id")
            refined_asset_id = state.get("refined_image_asset_id")
            if model_asset_id:
                _append_asset(
                    state=state,
                    asset_id=model_asset_id,
                    asset_type="model_3d",
                    asset_url=result.get("file_url", ""),
                    name=f"3D模型_{model_asset_id[:8]}",
                    source_node="model_3d_agent",
                    parent_asset_ids=[refined_asset_id] if refined_asset_id else [],
                )

            ProjectService.update_current_step(db, project_id, "generate_3d_model")
            complete_agent_run(db, run.id, result)
            EventService.log_agent_complete(db, project_id, "model_3d", result)
            EventService.create_event(db, project_id, "step_complete",
                "3D模型已生成完成！",
                {"step": "generate_3d_model", "agent": "model_3d",
                 "asset_id": result.get("asset_id"),
                 "is_final": True})

            logger.info(f"[model_3d] 完成: {result.get('asset_id')}")

        except Exception as e:
            logger.error(f"[model_3d] 失败: {e}")
            state["error_message"] = str(e)
            state["current_state"] = "failed"
            fail_agent_run(db, run.id, str(e))
            EventService.log_agent_error(db, project_id, "model_3d", str(e))

    return state


async def display_board_agent_node(state: WorkflowState) -> WorkflowState:
    """DisplayBoardAgent 节点：3D 截图 → 展板图"""
    from app.agents import DisplayBoardAgent
    from app.services import (
        ProjectService,
        create_agent_run, complete_agent_run, fail_agent_run,
        EventService,
    )

    with _open_db() as db:
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})
        requirement = state.get("requirement", "")
        screenshot_urls = state.get("screenshot_urls") or []

        if not screenshot_urls:
            state["error_message"] = "缺少3D截图（screenshot_urls），前端请先上传 Three.js 截图"
            state["current_state"] = "failed"
            return state

        brief_text = design_brief.get("requirement", "") if isinstance(design_brief, dict) else ""
        combined_prompt = brief_text or requirement or "产品展板图，与主图风格统一，大面积留白，居中构图"

        run = create_agent_run(db, project_id, "display_board", "generate_display_board")
        try:
            EventService.log_agent_start(db, project_id, "display_board", "generate_display_board")
            result = await DisplayBoardAgent.generate_display_board(
                db=db,
                project_id=project_id,
                screenshot_urls=screenshot_urls,
                requirement=combined_prompt,
                parent_asset_id=state.get("model_3d_asset_id"),
            )

            if not result.get("success"):
                state["error_message"] = result.get("error", "展板图生成失败")
                state["current_state"] = "failed"
                fail_agent_run(db, run.id, state["error_message"])
                return state

            asset_id = result.get("asset_id")
            ids = list(state.get("display_board_asset_ids", []))
            if asset_id:
                ids.append(asset_id)

            updates: WorkflowState = {
                "display_board_asset_ids": ids,
                "current_step": "generate_display_board",
                "results": {**state.get("results", {}), "generate_display_board": result},
            }
            state.update(updates)

            # 产物清单追加（血缘：model_3d → display_board）
            if asset_id:
                _append_asset(
                    state=state,
                    asset_id=asset_id,
                    asset_type="display_board",
                    asset_url=result.get("file_url", ""),
                    name=f"展板图_{asset_id[:8]}",
                    source_node="display_board_agent",
                    parent_asset_ids=[state.get("model_3d_asset_id")] if state.get("model_3d_asset_id") else [],
                )

            ProjectService.update_current_step(db, project_id, "generate_display_board")
            complete_agent_run(db, run.id, result)
            EventService.log_agent_complete(db, project_id, "display_board", result)

            logger.info(f"[display_board] 完成: {asset_id}")

        except Exception as e:
            logger.error(f"[display_board] 失败: {e}")
            state["error_message"] = str(e)
            state["current_state"] = "failed"
            fail_agent_run(db, run.id, str(e))
            EventService.log_agent_error(db, project_id, "display_board", str(e))

    return state


async def product_image_agent_node(state: WorkflowState) -> WorkflowState:
    """ProductImageAgent 节点：3D 截图 → 产品图（单工具）"""
    from app.agents import ProductImageAgent
    from app.services import (
        ProjectService,
        create_agent_run, complete_agent_run, fail_agent_run,
        EventService,
    )

    with _open_db() as db:
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})
        requirement = state.get("requirement", "")
        screenshot_urls = state.get("screenshot_urls") or []

        if not screenshot_urls:
            state["error_message"] = "缺少3D截图（screenshot_urls），前端请先上传 Three.js 截图"
            state["current_state"] = "failed"
            return state

        brief_text = design_brief.get("requirement", "") if isinstance(design_brief, dict) else ""
        combined_prompt = brief_text or requirement or "电商白底产品图，专业摄影，柔和灯光，高细节"

        run = create_agent_run(db, project_id, "product_image", "generate_product_image")
        try:
            EventService.log_agent_start(db, project_id, "product_image", "generate_product_image")
            result = await ProductImageAgent.generate_product_image(
                db=db,
                project_id=project_id,
                screenshot_urls=screenshot_urls,
                requirement=combined_prompt,
                parent_asset_id=state.get("model_3d_asset_id"),
            )

            if not result.get("success"):
                state["error_message"] = result.get("error", "产品图生成失败")
                state["current_state"] = "failed"
                fail_agent_run(db, run.id, state["error_message"])
                return state

            asset_id = result.get("asset_id")
            ids = list(state.get("product_image_asset_ids", []))
            if asset_id and asset_id not in ids:
                ids.append(asset_id)

            updates: WorkflowState = {
                "product_image_asset_ids": ids,
                "current_step": "generate_product_image",
                "results": {**state.get("results", {}), "generate_product_image": result},
            }
            state.update(updates)

            # 产物清单追加（血缘：model_3d → product_image）
            if asset_id:
                _append_asset(
                    state=state,
                    asset_id=asset_id,
                    asset_type="product_image",
                    asset_url=result.get("file_url", ""),
                    name=f"产品图_{asset_id[:8]}",
                    source_node="product_image_agent",
                    parent_asset_ids=[state.get("model_3d_asset_id")] if state.get("model_3d_asset_id") else [],
                )

            ProjectService.update_current_step(db, project_id, "generate_product_image")
            complete_agent_run(db, run.id, result)
            EventService.log_agent_complete(db, project_id, "product_image", result)

            logger.info(f"[product_image] 完成: {asset_id}")

        except Exception as e:
            logger.error(f"[product_image] 失败: {e}")
            state["error_message"] = str(e)
            state["current_state"] = "failed"
            fail_agent_run(db, run.id, str(e))
            EventService.log_agent_error(db, project_id, "product_image", str(e))

    return state


async def ppt_agent_node(state: WorkflowState) -> WorkflowState:
    """
    PPTAgent 节点 - 两步流程（标准 Supervisor 模式，2026-07-07 重构）。

    Step 1（无 ppt_outline_asset_id）：生成大纲 → 写资产 → 回 supervisor
    Step 2（有 ppt_outline_asset_id）：生成完整 PPT → 结束

    不再使用 interrupt 等用户按钮，大纲确认由 supervisor 通过用户下一条消息决策。
    """
    from app.agents import PPTAgent
    from app.services import (
        ProjectService,
        create_agent_run, complete_agent_run, fail_agent_run,
        EventService,
    )

    with _open_db() as db:
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})

        if not state.get("ppt_outline_asset_id"):
            # ===== 第一次：生成大纲 =====
            run = create_agent_run(db, project_id, "ppt", "generate_ppt_outline")
            try:
                EventService.log_agent_start(db, project_id, "ppt", "generate_ppt_outline")
                context = await PPTAgent.build_context_from_project(db, project_id)

                refine_feedback = state.get("refine_feedback")
                outline_result = await PPTAgent.generate_outline(
                    db=db,
                    project_id=project_id,
                    design_brief=design_brief,
                    context=context,
                    user_feedback=refine_feedback,
                )

                outline_asset_id = outline_result.get("asset_id")
                updates: WorkflowState = {
                    "ppt_outline_asset_id": outline_asset_id,
                    "awaiting_confirmation": "generate_ppt_outline",
                    "current_state": "paused",
                    "refine_feedback": None,
                    "current_step": "generate_ppt_outline",
                    "results": {**state.get("results", {}), "generate_ppt_outline": outline_result},
                }
                state.update(updates)

                # 产物清单追加（血缘：各资产 → ppt_outline）
                if outline_asset_id:
                    _append_asset(
                        state=state,
                        asset_id=outline_asset_id,
                        asset_type="ppt_outline",
                        asset_url=outline_result.get("file_url", ""),
                        name="PPT大纲",
                        source_node="ppt_agent",
                        parent_asset_ids=state.get("product_image_asset_ids", []) + (
                            [state.get("model_3d_asset_id")] if state.get("model_3d_asset_id") else []
                        ),
                    )

                ProjectService.update_project_state(db, project_id, "paused")
                ProjectService.update_current_step(db, project_id, "generate_ppt_outline")
                complete_agent_run(db, run.id, outline_result)
                EventService.log_agent_complete(db, project_id, "ppt", outline_result)

                logger.info(f"[ppt] 大纲已生成，等待确认: {outline_result.get('asset_id')}")

            except Exception as e:
                logger.error(f"[ppt] 大纲生成失败: {e}")
                state["error_message"] = str(e)
                state["current_state"] = "failed"
                fail_agent_run(db, run.id, str(e))
                EventService.log_agent_error(db, project_id, "ppt", str(e))

            # 标准模式：不 interrupt，结束当前节点，由 supervisor 生成追问并等待用户下一条消息
            return state

        else:
            # ===== 第二次：用户已确认大纲，生成完整 PPT =====
            run = create_agent_run(db, project_id, "ppt", "generate_ppt")
            try:
                EventService.log_agent_start(db, project_id, "ppt", "generate_ppt")
                context = await PPTAgent.build_context_from_project(db, project_id)

                result = await PPTAgent.generate_ppt(
                    db=db,
                    project_id=project_id,
                    design_brief=design_brief,
                    context=context,
                )

                updates: WorkflowState = {
                    "ppt_asset_id": result.get("asset_id"),
                    "is_complete": True,
                    "current_step": "generate_ppt",
                    "current_state": "completed",
                    "awaiting_confirmation": None,  # 2026-07-07：消费完大纲确认状态
                    "results": {**state.get("results", {}), "generate_ppt": result},
                }
                state.update(updates)

                # 产物清单追加（血缘：ppt_outline → ppt）
                ppt_asset_id = result.get("asset_id")
                if ppt_asset_id:
                    _append_asset(
                        state=state,
                        asset_id=ppt_asset_id,
                        asset_type="ppt",
                        asset_url=result.get("file_url", ""),
                        name="产品介绍彩页",
                        source_node="ppt_agent",
                        parent_asset_ids=[state.get("ppt_outline_asset_id")] if state.get("ppt_outline_asset_id") else [],
                    )

                ProjectService.update_current_step(db, project_id, "generate_ppt")
                complete_agent_run(db, run.id, result)
                EventService.log_agent_complete(db, project_id, "ppt", result)

                logger.info(f"[ppt] PPT 生成完成: {result.get('asset_id')}")

            except Exception as e:
                logger.error(f"[ppt] PPT 生成失败: {e}")
                state["error_message"] = str(e)
                state["current_state"] = "failed"
                fail_agent_run(db, run.id, str(e))
                EventService.log_agent_error(db, project_id, "ppt", str(e))

            return state


# confirm_node 已删除（2026-07-07）：标准 Supervisor 模式不再需要 interrupt 等按钮
# 追问话术由 supervisor_node 内部调用 generate_follow_up_reply 生成

# ==================== Router（条件边） ====================


def route_after_agent(state: WorkflowState) -> Literal["supervisor", "__end__"]:
    """
    每个 Agent 节点执行完后的路由（标准 Supervisor 模式）。

    统一路由：完成 → 回 supervisor 决策，不走 confirm_node。
    interrupt 仅用于两个真正阻塞的操作：
      1. 草图缺失 → 在 supervisor_node 内部处理（不走到这里）
      2. 3D截图缺失 → 这里检测到并 interrupt
    """
    from langgraph.types import interrupt

    error = state.get("error_message")

    if error:
        logger.info(f"[route_after_agent] 有错误，结束: {error}")
        return "__end__"

    current_step = state.get("current_step", "")

    # PPT 完成 → 流程结束
    if current_step == "generate_ppt":
        logger.info("[route_after_agent] PPT 完成，流程结束")
        state["is_complete"] = True
        state["current_state"] = "completed"
        return "__end__"

    # 3D模型完成但缺截图 → interrupt 等上传
    if current_step == "generate_3d_model":
        screenshot_urls = state.get("screenshot_urls") or []
        if not screenshot_urls:
            logger.info("[route_after_agent] 3D模型完成但缺截图，interrupt 等上传")
            confirmed: Dict[str, Any] = interrupt(
                value={
                    "step": "generate_3d_model",
                    "action": "upload_3d_screenshot",
                    "pending_task": "upload_3d_screenshot",
                    "message": "3D 模型已完成，请上传截图后继续",
                    "model_3d_asset_id": state.get("model_3d_asset_id"),
                }
            )
            screenshot_urls = confirmed.get("screenshot_urls") or []
            if screenshot_urls:
                state["screenshot_urls"] = screenshot_urls
                logger.info(f"[route_after_agent] 收到截图 {len(screenshot_urls)} 张")
            else:
                logger.error("[route_after_agent] 用户未上传截图，终止")
                state["error_message"] = "缺少3D截图（screenshot_urls），无法继续"
                return "__end__"

    # 其他所有情况：回 supervisor 决策
    return "supervisor"


# 2026-07-07 重构：route_start 已删除，入口直接进 supervisor_node
# route_after_node 已删除，功能移入 route_after_agent
# ==================== Supervisor 入口分诊节点 ====================
# 2026-07-03：把 supervisor_decide 提到 graph 入口
# 用户每次 POST /workflow/generate 进来时，先过 supervisor 的 LLM 分诊：
#   - non_design/clarify：直答用户 + 结束（不派任何 agent）
#   - design            ：派 plan（按 state.steps 跑）
#   - continue          ：跳到 last_completed_step 续跑
# 2026-07-07 重构：supervisor_entry_node + agent_loop_node 已合并为 supervisor_node


# agent_loop_node + route_agent 已删除，功能合并入 supervisor_node（2026-07-07）


# ==================== Finish 节点 ====================


async def finish_node(state: WorkflowState) -> WorkflowState:
    """完成/失败节点：更新项目状态"""
    from app.services import ProjectService, EventService

    with _open_db() as db:
        project_id = state["project_id"]
        error = state.get("error_message")

        if error:
            if error == "waiting_for_sketch":
                state["current_state"] = "waiting_for_sketch"
                ProjectService.update_project_state(db, project_id, ProjectState.WAITING_FOR_SKETCH.value)
            else:
                state["current_state"] = "failed"
                ProjectService.update_project_state(db, project_id, ProjectState.FAILED.value)
        elif state.get("is_complete"):
            state["current_state"] = "completed"
            ProjectService.update_project_state(db, project_id, ProjectState.COMPLETED.value)
        else:
            state["current_state"] = "paused"
            ProjectService.update_project_state(db, project_id, ProjectState.PAUSED.value)

        EventService.create_event(
            db, project_id, "workflow_complete",
            f"工作流结束，状态: {state['current_state']}",
            {"is_complete": state.get("is_complete", False), "error": error},
        )

        logger.info(f"[finish] 项目 {project_id} 状态: {state['current_state']}")
    return state


# ==================== 构建 Graph ====================


def build_graph():
    """构建标准 LangGraph Supervisor 模式 StateGraph（2026-07-07 重构）"""
    builder = StateGraph(WorkflowState)

    # 注册节点
    # supervisor_node：唯一的 LLM 调用点（分诊+决策+追问话术），从 main_agent 导入
    async def _supervisor_wrapper(state: WorkflowState) -> WorkflowState:
        from app.agents.main_agent import supervisor_node
        return await supervisor_node(state)

    builder.add_node("supervisor", _supervisor_wrapper)
    builder.add_node("refined_image_agent", refined_image_agent_node)
    builder.add_node("model_3d_agent", model_3d_agent_node)
    builder.add_node("display_board_agent", display_board_agent_node)
    builder.add_node("product_image_agent", product_image_agent_node)
    builder.add_node("ppt_agent", ppt_agent_node)
    builder.add_node("finish", finish_node)

    # 入口：所有请求直接进标准 supervisor_node
    builder.add_edge(START, "supervisor")

    # supervisor 决策派发 agent
    builder.add_conditional_edges(
        "supervisor",
        _route_supervisor,
        {
            "refined_image_agent": "refined_image_agent",
            "model_3d_agent": "model_3d_agent",
            "display_board_agent": "display_board_agent",
            "product_image_agent": "product_image_agent",
            "ppt_agent": "ppt_agent",
            "__end__": "finish",
        },
    )

    # 每个 Agent 节点执行完后 → route_after_agent → 回 supervisor / 结束
    for node in [
        "refined_image_agent", "model_3d_agent",
        "display_board_agent", "product_image_agent", "ppt_agent",
    ]:
        builder.add_conditional_edges(
            node,
            route_after_agent,
            {"__end__": "finish", "supervisor": "supervisor"},
        )

    # finish 节点结束
    builder.add_edge("finish", END)

    return builder


def _route_supervisor(state: WorkflowState) -> Literal["refined_image_agent", "model_3d_agent", "display_board_agent", "product_image_agent", "ppt_agent", "__end__"]:
    """
    supervisor_node 执行后的路由：根据决策派发对应 agent。

    supervisor_node 将 next_agent 写入 state.supervisor_decision["next_agent"]，
    本函数读取并返回对应节点名。
    """
    decision = state.get("supervisor_decision") or {}
    next_agent = decision.get("next_agent", "__end__")

    valid_agents = {
        "refined_image_agent", "model_3d_agent",
        "display_board_agent", "product_image_agent", "ppt_agent",
    }
    if next_agent in valid_agents:
        logger.info(f"[_route_supervisor] -> {next_agent}")
        return next_agent

    logger.info(f"[_route_supervisor] 结束: {next_agent}")
    return "__end__"


# ==================== 编译好的 Graph（单例） ====================

# SQLite checkpointer，状态持久化到 ./data/checkpoints.sqlite
# 使用 AsyncSqliteSaver：与异步 ainvoke 配套（WAL 模式由 saver 内部 aiosqlite 连接启用）
_checkpointer_db = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
    "data", "checkpoints.sqlite"
)
os.makedirs(os.path.dirname(_checkpointer_db), exist_ok=True)

# AsyncSqliteSaver 必须在异步上下文里 __aenter__() 才能真正打开底层 aiosqlite 连接。
# 模块导入时只拿到 context manager 对象，等 lifespan 里再 enter。
_checkpointer_cm = AsyncSqliteSaver.from_conn_string(_checkpointer_db)
compiled_graph = None  # 占位；由 lifespan 里 set_active_checkpointer() 赋值

logger.info("[checkpoint] async sqlite context manager created (not yet opened)")


async def set_active_checkpointer():
    """FastAPI lifespan startup 调用：enter ctx 并 compile graph。"""
    global compiled_graph
    saver = await _checkpointer_cm.__aenter__()
    compiled_graph = build_graph().compile(checkpointer=saver)
    logger.info("[checkpoint] async saver initialized and graph compiled")
    return saver


async def shutdown_checkpointer():
    """FastAPI lifespan shutdown 调用。"""
    global compiled_graph
    compiled_graph = None
    await _checkpointer_cm.__aexit__(None, None, None)
    logger.info("[checkpoint] async saver closed")
