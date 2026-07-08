"""Workflow 测试"""
import pytest
from app.graph.state import (
    WorkflowState,
    get_initial_state,
    get_state_after_reference,
    get_state_after_sketch,
    AgentResult,
)
from app.agents.main_agent import MainAgent


class TestWorkflowState:
    """WorkflowState 测试"""

    def test_get_initial_state(self):
        """测试获取初始状态"""
        state = get_initial_state("test-project-1")

        assert state["project_id"] == "test-project-1"
        assert state["mode"] == "auto"
        assert state["current_state"] == "init"
        assert state["is_complete"] is False
        assert state["error_message"] is None

    def test_get_state_after_reference(self):
        """测试参考图生成后的状态"""
        state = get_state_after_reference(
            project_id="test-project-2",
            requirement="一款北欧风格的书桌",
            design_brief={"style": "北欧", "product_type": "书桌"},
            reference_images=[{"id": "ref-1", "url": "http://example.com/1.jpg"}]
        )

        assert state["project_id"] == "test-project-2"
        assert state["requirement"] == "一款北欧风格的书桌"
        assert state["design_brief"]["style"] == "北欧"
        assert len(state["reference_images"]) == 1
        assert state["current_state"] == "reference_ready"

    def test_get_state_after_sketch(self):
        """测试草图上传后的状态"""
        state = get_state_after_sketch(
            project_id="test-project-3",
            sketch_asset_id="sketch-123",
            design_brief={"style": "现代"},
            reference_images=[{"id": "ref-1"}]
        )

        assert state["project_id"] == "test-project-3"
        assert state["sketch_asset_id"] == "sketch-123"
        assert state["reference_images"][0]["id"] == "ref-1"
        assert state["current_state"] == "sketch_uploaded"

    def test_workflow_state_update(self):
        """测试状态更新"""
        state = get_initial_state("test-project")

        # 模拟更新状态
        state["target"] = "to_3d"
        state["plan"] = {"target": "to_3d", "steps": []}
        state["current_step_index"] = 0

        assert state["target"] == "to_3d"
        assert state["current_step_index"] == 0


class TestAgentResult:
    """AgentResult 测试"""

    def test_agent_result_success(self):
        """测试成功结果"""
        result = AgentResult(
            success=True,
            agent_name="reference",
            step_name="search",
            result={"images": []}
        )

        assert result.success is True
        assert result.agent_name == "reference"
        assert result.error is None

    def test_agent_result_failure(self):
        """测试失败结果"""
        result = AgentResult(
            success=False,
            agent_name="model_3d",
            error="Generation failed"
        )

        assert result.success is False
        assert result.agent_name == "model_3d"
        assert result.error == "Generation failed"


class TestWorkflowIntegration:
    """Workflow 集成测试"""

    def test_plan_execution_flow(self):
        """测试计划执行流程"""
        # 生成计划
        plan = MainAgent.generate_plan("to_ppt")

        # 模拟执行流程
        executed_steps = []
        for i, step in enumerate(plan.steps):
            executed_steps.append(step.step_name)

            # 检查是否完成
            if MainAgent.is_plan_complete(plan, i):
                break

        assert "generate_refined_image" in executed_steps
        assert "generate_3d_model" in executed_steps
        assert "generate_product_image" in executed_steps
        assert "generate_ppt" in executed_steps

    def test_partial_execution(self):
        """测试部分执行"""
        # 生成3D图的计划
        plan = MainAgent.generate_plan("to_3d")

        # 只执行第一步
        step = plan.steps[0]
        assert step.step_name == "generate_refined_image"

        # 获取下一步
        next_step = MainAgent.get_next_step(plan, 0)
        assert next_step.step_name == "generate_3d_model"
