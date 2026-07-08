"""LangGraph Workflow 定义 - 简化版

/generate 统一入口：
1. 路由层调用 MainAgent.analyze_complete() 得到 plan
2. 本模块按 plan 逐步执行，每步调用对应 Agent 节点
3. 支持 auto（连续执行）和 step_by_step（每步暂停）
"""
import logging
from typing import Dict, Any, Optional, List
from sqlalchemy.orm import Session

from app.graph.state import WorkflowState, get_initial_state
from app.agents import (
    ReferenceAgent,
    RefinedImageAgent,
    Model3DAgent,
    ProductImageAgent,
    DisplayBoardAgent,
    PPTAgent,
    MainAgent,
)
from app.services import (
    ProjectService,
    AssetService,
    AgentRunService,
    EventService,
    create_agent_run,
    complete_agent_run,
    fail_agent_run,
)
from app.models.db import ProjectState

logger = logging.getLogger(__name__)

# 步骤名 → agent 节点方法名的映射
STEP_NODE_MAP = {
    "generate_reference": "reference_agent_node",
    "generate_refined_image": "refined_image_agent_node",
    "generate_3d_model": "model_3d_agent_node",
    "generate_display_board": "display_board_agent_node",
    "generate_product_image": "product_image_agent_node",
    "generate_ppt": "ppt_agent_node",
}


class AgentWorkflow:
    """
    LangGraph Workflow - 多智能体协作工作流（简化版）

    不再单独运行 planner_node / intent_node。
    路由层先调用 MainAgent.analyze_complete() 产出 plan，
    然后由本模块按 plan 逐步执行。
    """

    def __init__(self, db: Session):
        self.db = db

    async def execute(self, state: WorkflowState) -> WorkflowState:
        """
        按 plan 逐步执行。

        auto 模式：连续执行所有步骤
        step_by_step 模式：每步执行完后暂停，等待用户确认再继续
        """
        steps = state.get("steps", [])
        mode = state.get("mode", "auto")

        if not steps:
            state["current_state"] = "paused"
            state["error_message"] = state.get("error_message") or "执行计划为空"
            return state

        # 记录开始
        ProjectService.update_project_state(self.db, state["project_id"], ProjectState.PROCESSING.value)
        EventService.create_event(
            self.db, state["project_id"], "workflow_start",
            f"开始执行工作流: mode={mode}, steps={steps}",
            {"mode": mode, "steps": steps, "target": state.get("target", "")},
        )

        # 逐步骤执行
        # 重新生成当前步骤：从 current_step_index 继续（会重新执行当前步骤）
        # 正常继续：start_index = current_step_index + 1（从下一步继续）
        start_index = state.get("current_step_index", -1) + 1

        # 优先使用 MainAgent 直接指定的 target_step
        target_step = state.get("target_step")
        if target_step:
            # MainAgent 已经决定好从哪个步骤开始
            for i, s in enumerate(steps):
                if s == target_step:
                    start_index = i
                    logger.info(f"[workflow] 使用 MainAgent 指定的 target_step: {target_step} (索引 {start_index})")
                    break

        # 边界检查
        if start_index < 0:
            start_index = 0
        if start_index >= len(steps):
            start_index = len(steps) - 1
        for i, step_name in enumerate(steps[start_index:], start=start_index):
            node_name = STEP_NODE_MAP.get(step_name)
            if not node_name:
                state["error_message"] = f"未知步骤: {step_name}"
                break

            logger.info(f"[workflow] 执行步骤 {i+1}/{len(steps)}: {step_name}")
            state["current_step_index"] = i
            state["current_step"] = step_name

            # 调用对应节点方法
            node_method = getattr(self, node_name)
            state = await node_method(state)

            if state.get("error_message"):
                logger.error(f"[workflow] 步骤 {step_name} 失败: {state['error_message']}")
                break

            # step_by_step 模式：每步后暂停
            if mode == "step_by_step":
                state["pending_confirmation"] = True
                state["current_state"] = "paused"
                ProjectService.update_project_state(
                    self.db, state["project_id"], ProjectState.PAUSED.value
                )
                EventService.create_event(
                    self.db, state["project_id"], "step_paused",
                    f"步骤 {step_name} 完成，等待用户确认",
                    {"step": step_name, "step_index": i},
                )
                return state

        # 执行完成节点
        state = await self.finish_node(state)
        return state

    # ========== Agent 节点实现 ==========

    async def reference_agent_node(self, state: WorkflowState) -> WorkflowState:
        """ReferenceAgent 节点 - 生成参考图"""
        logger.info(f"reference_agent_node 执行: {state['project_id']}")
        project_id = state["project_id"]
        requirement = state.get("requirement", "")
        design_brief = state.get("design_brief", {})

        run = create_agent_run(self.db, project_id, "reference")
        try:
            EventService.log_agent_start(self.db, project_id, "reference")

            result = await ReferenceAgent.generate_reference_images(
                db=self.db,
                project_id=project_id,
                requirement=requirement,
                design_brief=design_brief,
            )

            state["design_brief"] = result.get("design_brief", {})
            state["reference_images"] = result.get("reference_images", [])
            state["current_state"] = "reference_ready"

            # 保留路由层传入的 requirement，避免被覆盖
            existing_requirement = state.get("design_brief", {}).get("requirement", "")
            if not existing_requirement and state.get("requirement"):
                state["design_brief"]["requirement"] = state.get("requirement", "")

            ProjectService.update_design_brief(self.db, project_id, state["design_brief"])
            ProjectService.update_project_state(self.db, project_id, ProjectState.REFERENCE_READY.value)
            ProjectService.update_current_step(self.db, project_id, "generate_reference")

            complete_agent_run(self.db, run.id, result)
            state["results"]["reference"] = result

            EventService.log_agent_complete(self.db, project_id, "reference", result)
            logger.info(f"ReferenceAgent 完成: 生成 {len(result.get('reference_images', []))} 张参考图")

        except Exception as e:
            logger.error(f"reference_agent_node 执行失败: {e}")
            state["error_message"] = str(e)
            fail_agent_run(self.db, run.id, str(e))
            EventService.log_agent_error(self.db, project_id, "reference", str(e))

        return state

    async def refined_image_agent_node(self, state: WorkflowState) -> WorkflowState:
        """RefinedImageAgent 节点 - 生成精细效果图"""
        logger.info(f"refined_image_agent_node 执行: {state['project_id']}")
        project_id = state["project_id"]
        sketch_asset_id = state.get("sketch_asset_id")
        design_brief = state.get("design_brief", {})

        if not sketch_asset_id:
            state["current_state"] = "waiting_for_sketch"
            state["error_message"] = "waiting_for_sketch"
            return state

        run = create_agent_run(self.db, project_id, "refined_image", "generate_refined_image")
        try:
            EventService.log_agent_start(self.db, project_id, "refined_image", "generate_refined_image")

            sketch = AssetService.get_asset(self.db, sketch_asset_id)
            sketch_path = sketch.file_url if sketch and sketch.file_url else (sketch.file_path if sketch else "")

            result = await RefinedImageAgent.generate_refined_image(
                db=self.db,
                project_id=project_id,
                sketch_path=sketch_path,
                design_brief=design_brief,
            )

            state["refined_image_asset_id"] = result.get("asset_id")
            state["refined_image_url"] = result.get("file_url")  # 直接存 URL 给后续步骤用
            ProjectService.update_current_step(self.db, project_id, "generate_refined_image")

            complete_agent_run(self.db, run.id, result)
            state["results"]["generate_refined_image"] = result

            EventService.log_agent_complete(self.db, project_id, "refined_image", result)
            logger.info(f"RefinedImageAgent 完成: {result.get('asset_id')}")

        except Exception as e:
            logger.error(f"refined_image_agent_node 执行失败: {e}")
            state["error_message"] = str(e)
            fail_agent_run(self.db, run.id, str(e))
            EventService.log_agent_error(self.db, project_id, "refined_image", str(e))

        return state

    async def model_3d_agent_node(self, state: WorkflowState) -> WorkflowState:
        """Model3DAgent 节点 - 生成3D模型"""
        logger.info(f"model_3d_agent_node 执行: {state['project_id']}")
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})

        # 直接从 state 获取精细图 URL（refined_image_agent_node 已存）
        refined_image_url = state.get("refined_image_url")
        if not refined_image_url:
            # 兼容：如果 state 里没有，尝试从 asset 获取
            refined_image_asset_id = state.get("refined_image_asset_id")
            if refined_image_asset_id:
                refined_image = AssetService.get_asset(self.db, refined_image_asset_id)
                if refined_image:
                    refined_image_url = refined_image.file_url or refined_image.file_path

        if not refined_image_url:
            state["error_message"] = "缺少精细效果图 URL"
            return state

        logger.info(f"输入图片: {refined_image_url[:80]}..." if len(refined_image_url) > 80 else f"输入图片: {refined_image_url}")

        run = create_agent_run(self.db, project_id, "model_3d", "generate_3d_model")
        try:
            EventService.log_agent_start(self.db, project_id, "model_3d", "generate_3d_model")

            result = await Model3DAgent.generate_3d_model(
                db=self.db,
                project_id=project_id,
                refined_image_url=refined_image_url,
                refined_image_description=design_brief.get("description", ""),
                user_requirement=design_brief.get("requirement", ""),
            )

            state["model_3d_asset_id"] = result.get("asset_id")
            ProjectService.update_current_step(self.db, project_id, "generate_3d_model")

            complete_agent_run(self.db, run.id, result)
            state["results"]["generate_3d_model"] = result

            EventService.log_agent_complete(self.db, project_id, "model_3d", result)
            logger.info(f"Model3DAgent 完成: {result.get('asset_id')}")

        except Exception as e:
            logger.error(f"model_3d_agent_node 执行失败: {e}")
            state["error_message"] = str(e)
            fail_agent_run(self.db, run.id, str(e))
            EventService.log_agent_error(self.db, project_id, "model_3d", str(e))

        return state

    async def display_board_agent_node(self, state: WorkflowState) -> WorkflowState:
        """DisplayBoardAgent 节点 - 3D 截图 → 展板图"""
        logger.info(f"display_board_agent_node 执行: {state['project_id']}")
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})
        requirement = state.get("requirement", "")

        screenshot_urls = state.get("screenshot_urls") or []
        if not screenshot_urls:
            state["error_message"] = "缺少3D截图（screenshot_urls），前端请先上传 Three.js 截图"
            return state

        run = create_agent_run(self.db, project_id, "display_board", "generate_display_board")
        try:
            EventService.log_agent_start(self.db, project_id, "display_board", "generate_display_board")

            brief_text = design_brief.get("requirement", "") if isinstance(design_brief, dict) else ""
            combined_prompt = brief_text or requirement or "产品展板图，与主图风格统一，大面积留白，居中构图"

            result = await DisplayBoardAgent.generate_display_board(
                db=self.db,
                project_id=project_id,
                screenshot_urls=screenshot_urls,
                requirement=combined_prompt,
                parent_asset_id=state.get("model_3d_asset_id"),
            )

            if not result.get("success"):
                state["error_message"] = result.get("error", "展板图生成失败")
                fail_agent_run(self.db, run.id, state["error_message"])
                return state

            asset_id = result.get("asset_id")
            if asset_id:
                state["display_board_asset_ids"].append(asset_id)

            ProjectService.update_current_step(self.db, project_id, "generate_display_board")

            complete_agent_run(self.db, run.id, result)
            state["results"]["generate_display_board"] = result

            EventService.log_agent_complete(self.db, project_id, "display_board", result)
            logger.info(f"DisplayBoardAgent 完成: {asset_id}")

        except Exception as e:
            logger.error(f"display_board_agent_node 执行失败: {e}")
            state["error_message"] = str(e)
            fail_agent_run(self.db, run.id, str(e))
            EventService.log_agent_error(self.db, project_id, "display_board", str(e))

        return state

    async def product_image_agent_node(self, state: WorkflowState) -> WorkflowState:
        """ProductImageAgent 节点 - 3D 截图 → 产品图（单工具，不含海报）"""
        logger.info(f"product_image_agent_node 执行: {state['project_id']}")
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})
        requirement = state.get("requirement", "")

        screenshot_urls = state.get("screenshot_urls") or []
        if not screenshot_urls:
            state["error_message"] = "缺少3D截图（screenshot_urls），前端请先上传 Three.js 截图"
            return state

        run = create_agent_run(self.db, project_id, "product_image", "generate_product_image")
        try:
            EventService.log_agent_start(self.db, project_id, "product_image", "generate_product_image")

            brief_text = design_brief.get("requirement", "") if isinstance(design_brief, dict) else ""
            combined_prompt = brief_text or requirement or "电商白底产品图，专业摄影，柔和灯光，高细节"

            result = await ProductImageAgent.generate_product_image(
                db=self.db,
                project_id=project_id,
                screenshot_urls=screenshot_urls,
                requirement=combined_prompt,
                parent_asset_id=state.get("model_3d_asset_id"),
            )

            if not result.get("success"):
                state["error_message"] = result.get("error", "产品图生成失败")
                fail_agent_run(self.db, run.id, state["error_message"])
                return state

            asset_id = result.get("asset_id")
            if asset_id:
                state["product_image_asset_ids"].append(asset_id)

            ProjectService.update_current_step(self.db, project_id, "generate_product_image")

            complete_agent_run(self.db, run.id, result)
            state["results"]["generate_product_image"] = result

            EventService.log_agent_complete(self.db, project_id, "product_image", result)
            logger.info(f"ProductImageAgent 完成: {asset_id}")

        except Exception as e:
            logger.error(f"product_image_agent_node 执行失败: {e}")
            state["error_message"] = str(e)
            fail_agent_run(self.db, run.id, str(e))
            EventService.log_agent_error(self.db, project_id, "product_image", str(e))

        return state

    async def ppt_agent_node(self, state: WorkflowState) -> WorkflowState:
        """
        PPTAgent 节点 - 两步流程：
        Step 1（无 ppt_outline_asset_id）：LLM 生成大纲 → 写资产 → 中断（pending_task = "ppt_outline_confirm"）
        Step 2（有 ppt_outline_asset_id）：用户确认后 resume → 直接生成 PPT → 完成
        """
        logger.info(f"ppt_agent_node 执行: {state['project_id']}")
        project_id = state["project_id"]
        design_brief = state.get("design_brief", {})

        if not state.get("ppt_outline_asset_id"):
            # ===== 第一次：生成大纲 =====
            run = create_agent_run(self.db, project_id, "ppt", "generate_ppt_outline")
            try:
                EventService.log_agent_start(self.db, project_id, "ppt", "generate_ppt_outline")
                context = await PPTAgent.build_context_from_project(self.db, project_id)

                outline_result = await PPTAgent.generate_outline(
                    db=self.db,
                    project_id=project_id,
                    design_brief=design_brief,
                    context=context,
                )

                state["ppt_outline_asset_id"] = outline_result.get("asset_id")
                state["pending_task"] = "ppt_outline_confirm"
                state["current_state"] = "paused"
                state["pending_confirmation"] = True

                ProjectService.update_project_state(
                    self.db, project_id, ProjectState.PAUSED.value
                )
                ProjectService.update_current_step(self.db, project_id, "generate_ppt_outline")

                complete_agent_run(self.db, run.id, outline_result)
                state["results"]["generate_ppt_outline"] = outline_result

                EventService.log_agent_complete(self.db, project_id, "ppt", outline_result)
                logger.info(f"PPTAgent 大纲已生成，等待用户确认: {outline_result.get('asset_id')}")

            except Exception as e:
                logger.error(f"ppt_agent_node（大纲）执行失败: {e}")
                state["error_message"] = str(e)
                fail_agent_run(self.db, run.id, str(e))
                EventService.log_agent_error(self.db, project_id, "ppt", str(e))

            return state

        else:
            # ===== 第二次：用户已确认大纲，生成完整 PPT =====
            run = create_agent_run(self.db, project_id, "ppt", "generate_ppt")
            try:
                EventService.log_agent_start(self.db, project_id, "ppt", "generate_ppt")
                context = await PPTAgent.build_context_from_project(self.db, project_id)

                result = await PPTAgent.generate_ppt(
                    db=self.db,
                    project_id=project_id,
                    design_brief=design_brief,
                    context=context,
                )

                state["ppt_asset_id"] = result.get("asset_id")
                state["pending_task"] = None
                state["is_complete"] = True
                state["current_step"] = "generate_ppt"
                ProjectService.update_current_step(self.db, project_id, "generate_ppt")

                complete_agent_run(self.db, run.id, result)
                state["results"]["generate_ppt"] = result

                EventService.log_agent_complete(self.db, project_id, "ppt", result)
                logger.info(f"PPTAgent PPT 生成完成: {result.get('asset_id')}")

            except Exception as e:
                logger.error(f"ppt_agent_node（PPT）执行失败: {e}")
                state["error_message"] = str(e)
                fail_agent_run(self.db, run.id, str(e))
                EventService.log_agent_error(self.db, project_id, "ppt", str(e))

            return state

    async def confirm_node(self, state: WorkflowState) -> WorkflowState:
        """暂停确认节点"""
        logger.info(f"confirm_node 执行: {state['project_id']}")
        ProjectService.update_project_state(self.db, state["project_id"], ProjectState.PAUSED.value)
        state["current_state"] = "paused"
        return state

    async def finish_node(self, state: WorkflowState) -> WorkflowState:
        """完成节点"""
        logger.info(f"finish_node 执行: {state['project_id']}")
        project_id = state["project_id"]

        if state.get("error_message"):
            ProjectService.update_project_state(self.db, project_id, ProjectState.FAILED.value)
            state["current_state"] = "failed"
        elif state.get("is_complete"):
            ProjectService.update_project_state(self.db, project_id, ProjectState.COMPLETED.value)
            state["current_state"] = "completed"
        else:
            ProjectService.update_project_state(self.db, project_id, ProjectState.PAUSED.value)
            state["current_state"] = "paused"

        EventService.create_event(
            self.db, project_id, "workflow_complete",
            f"工作流完成，状态: {state['current_state']}",
            {"is_complete": state.get("is_complete", False), "error": state.get("error_message")},
        )
        return state
