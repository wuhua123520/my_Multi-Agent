"""LLM 模块测试"""
import os
import pytest

# 设置环境变量（使用真实 API）
os.environ["LLM_PROVIDER"] = "openai"
os.environ["LLM_MODEL"] = "qwen3.5-flash"
os.environ["LLM_BASE_URL"] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
os.environ["LLM_API_KEY"] = "sk-ws-H.RPPEHPM.lx3Y.MEUCIGCSDc3YAKp04nb_KCsT5rXGHve13al0WhzFYCC2Aoj0AiEA-DjkRNAlQxMFCUc0ExZdZsJP6PIseivB1Q3J9UeUO10"


class TestLLMConnection:
    """LLM 连接测试"""

    @pytest.mark.asyncio
    async def test_simple_generate(self):
        """测试简单生成"""
        from app.llm import get_llm_client

        client = get_llm_client()
        result = await client.generate("回复 OK")
        print("Result:", result)
        assert result is not None


class TestLLMPromptGeneration:
    """LLM 提示词生成测试"""

    @pytest.mark.asyncio
    async def test_design_brief_generation(self):
        """测试 DesignBrief 生成"""
        from app.llm import get_llm_client, DesignBriefSchema

        client = get_llm_client()

        result = await client.generate(
            prompt="分析需求：一款北欧风格的落地灯，请以JSON格式输出，包含product_type, style, scenario, materials, keywords字段",
            schema=DesignBriefSchema
        )

        print("DesignBrief:", result)
        assert isinstance(result, DesignBriefSchema)
        assert result.style == "北欧" or result.product_type is not None


from app.agents.main_agent import MainAgent


class TestPlannerAgentLLM:
    """PlannerAgent LLM 功能测试"""

    @pytest.mark.asyncio
    async def test_analyze_complete_auto_mode(self):
        """测试自动模式完整分析"""
        result = await MainAgent.analyze_complete("一款北欧风格的落地灯", mode="auto")

        print("Auto Mode Result:")
        print(f"  product_type: {result.product_type}")
        print(f"  style: {result.style}")
        print(f"  target: {result.target}")
        print(f"  steps: {result.steps}")

        assert result.product_type is not None or result.style is not None
        assert result.target in ["to_3d", "to_product_image", "to_ppt"]

    @pytest.mark.asyncio
    async def test_analyze_complete_step_by_step_mode(self):
        """测试逐步模式完整分析"""
        result = await MainAgent.analyze_complete("帮我生成PPT", mode="step_by_step")

        print("Step-by-Step Mode Result:")
        print(f"  target: {result.target}")
        print(f"  steps: {result.steps}")

        # 逐步模式应该只有第一步
        assert len(result.steps) == 1
        assert result.steps[0] == "generate_refined_image"

    @pytest.mark.asyncio
    async def test_analyze_complete_target_3d(self):
        """测试目标为3D的完整分析"""
        result = await MainAgent.analyze_complete("我想要一个3D模型", mode="auto")

        print("3D Target Result:")
        print(f"  target: {result.target}")
        print(f"  steps: {result.steps}")

        assert result.target == "to_3d"
        assert "generate_3d_model" in result.steps

    @pytest.mark.asyncio
    async def test_analyze_complete_target_refined_image(self):
        """测试目标为精细效果图的完整分析"""
        result = await MainAgent.analyze_complete("帮我生成精细效果图", mode="auto")

        print("Refined Image Target Result:")
        print(f"  target: {result.target}")
        print(f"  steps: {result.steps}")

        assert result.target == "to_refined_image"
        assert result.steps == ["generate_refined_image"]

    @pytest.mark.asyncio
    async def test_continue_from_current_step(self):
        """测试从当前步骤继续"""
        result = MainAgent.determine_target("继续生成", current_step="generate_refined_image")

        print("Continue Result:", result)
        assert result == "to_3d"

    @pytest.mark.asyncio
    async def test_get_available_agents(self):
        """测试获取可用 Agent 列表"""
        agents = MainAgent.get_available_agents()

        print("Available Agents:", agents)
        assert len(agents) == 4
        assert any(a["id"] == "refined_image" for a in agents)

    @pytest.mark.asyncio
    async def test_get_step_options(self):
        """测试获取步骤选项"""
        options = MainAgent.get_step_options("generate_refined_image")

        print("Step Options:", options)
        assert len(options) == 3
        assert options[0]["step_name"] == "generate_3d_model"
