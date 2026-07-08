"""PlannerAgent 测试"""
import pytest
from app.agents.main_agent import MainAgent


class TestPlannerAgent:
    """PlannerAgent 测试类"""

    def test_determine_target_to_3d(self):
        """测试识别生成3D图目标"""
        targets = [
            "帮我生成3D图",
            "生成三维模型",
            "做一个立体模型",
            "我要3D文件",
        ]
        for target in targets:
            result = PlannerAgent.determine_target(target)
            assert result == "to_3d", f"Failed for: {target}"

    def test_determine_target_to_product_image(self):
        """测试识别生成产品图目标"""
        targets = [
            "帮我生成产品图",
            "生成渲染图",
            "做产品效果图",
        ]
        for target in targets:
            result = PlannerAgent.determine_target(target)
            assert result == "to_product_image", f"Failed for: {target}"

    def test_determine_target_to_ppt(self):
        """测试识别生成PPT目标"""
        targets = [
            "帮我生成产品介绍PPT",
            "生成演示文稿",
            "做一个PPT",
            "制作介绍材料",
        ]
        for target in targets:
            result = PlannerAgent.determine_target(target)
            assert result == "to_ppt", f"Failed for: {target}"

    def test_determine_target_unknown(self):
        """测试无法识别的目标"""
        targets = [
            "你好",
            "今天天气怎么样",
            "随便看看",
        ]
        for target in targets:
            result = PlannerAgent.determine_target(target)
            assert result == "unknown", f"Failed for: {target}"

    def test_generate_plan_to_3d(self):
        """测试生成3D图的执行计划"""
        plan = PlannerAgent.generate_plan("to_3d")

        assert plan.target == "to_3d"
        assert len(plan.steps) == 2
        assert plan.steps[0].step_name == "generate_refined_image"
        assert plan.steps[1].step_name == "generate_3d_model"

    def test_generate_plan_to_product_image(self):
        """测试生成产品图的执行计划"""
        plan = PlannerAgent.generate_plan("to_product_image")

        assert plan.target == "to_product_image"
        assert len(plan.steps) == 3
        assert plan.steps[0].step_name == "generate_refined_image"
        assert plan.steps[1].step_name == "generate_3d_model"
        assert plan.steps[2].step_name == "generate_product_image"

    def test_generate_plan_to_ppt(self):
        """测试生成PPT的执行计划"""
        plan = PlannerAgent.generate_plan("to_ppt")

        assert plan.target == "to_ppt"
        assert len(plan.steps) == 4
        assert plan.steps[0].step_name == "generate_refined_image"
        assert plan.steps[1].step_name == "generate_3d_model"
        assert plan.steps[2].step_name == "generate_product_image"
        assert plan.steps[3].step_name == "generate_ppt"

    def test_analyze_design_brief_simple(self):
        """测试最简化需求分析：直接返回原始需求"""
        import asyncio
        result = asyncio.get_event_loop().run_until_complete(
            PlannerAgent.analyze_design_brief("一款北欧风格的落地灯，放在客厅")
        )
        assert isinstance(result, dict)
        assert result.get("requirement") == "一款北欧风格的落地灯，放在客厅"

    def test_validate_plan_valid(self):
        """测试有效计划验证"""
        plan = PlannerAgent.generate_plan("to_3d")
        assert PlannerAgent.validate_plan(plan) is True

    def test_validate_plan_empty_steps(self):
        """测试空步骤的计划验证"""
        plan = PlannerAgent.generate_plan("unknown")
        assert PlannerAgent.validate_plan(plan) is False

    def test_validate_plan_unknown_target(self):
        """测试未知目标的计划验证"""
        plan = PlannerAgent.generate_plan("unknown")
        assert PlannerAgent.validate_plan(plan) is False

    def test_get_next_step(self):
        """测试获取下一步"""
        plan = PlannerAgent.generate_plan("to_ppt")

        next_step = PlannerAgent.get_next_step(plan, 0)
        assert next_step.step_name == "generate_3d_model"

        next_step = PlannerAgent.get_next_step(plan, 1)
        assert next_step.step_name == "generate_product_image"

    def test_is_plan_complete(self):
        """测试计划完成检查"""
        plan = PlannerAgent.generate_plan("to_3d")

        assert PlannerAgent.is_plan_complete(plan, 0) is False
        assert PlannerAgent.is_plan_complete(plan, 1) is True
