"""
ReferenceAgent - 参考图生成子智能体

职责：
- 解析自然语言需求
- 使用 LLM Function Calling 直接调用 MCP 工具（text2image / web_search）
- 返回参考图结果
"""
import logging
import json
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from app.llm import get_llm_client, LLMConfigurationError
from app.llm.mcp_tools import (
    MCPClient,
    get_mcp_tools,
    mcp_tool_to_function,
    mcp_func_to_bind_dict,
    MCP_SERVER_URLS,
)
from app.services.asset_service import AssetService
from app.models.schemas import DesignBrief

logger = logging.getLogger(__name__)


# ==================== ReferenceAgent ====================

REFERENCE_IMAGE_SYSTEM_PROMPT = """你是一个参考图生成助手。

【你的职责】
根据用户需求，选择最合适的工具生成参考图：

- text2image：根据自然语言描述生成图片（适合生成创意参考图、风格参考）
- web_search：联网搜索相似参考图（适合查找真实产品案例、已有设计）

【决策原则】
- 如果用户描述偏抽象、创意、需要 AI 想象，用 text2image
- 如果用户描述偏具体产品、已有案例、真实参考，用 web_search
- 两种工具都适合时，优先 text2image（质量更可控）

【用户需求】
{requirement}

请直接调用合适的工具。"""


class ReferenceAgent:
    """
    ReferenceAgent - 参考图生成子智能体（Function Calling 模式）

    核心能力：
    - 接收用户需求描述
    - LLM 直接通过 MCP Schema 做 Function Calling，结构化决定工具及参数
    - 返回参考图结果
    """

    @classmethod
    async def generate_reference_images(
        cls,
        db: Session,
        project_id: str,
        requirement: str,
        design_brief: Optional[Dict[str, Any]] = None,
        source: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        生成参考图 - 主流程（Function Calling 模式）

        1. LLM 通过 Function Calling 决定工具和参数
        2. 执行 MCP 工具
        3. 保存结果到数据库
        4. 返回结果

        Args:
            db: 数据库会话
            project_id: 项目ID
            requirement: 用户需求描述
            design_brief: 设计摘要（可选）
            source: 图片来源，text2image=强制文生图, web_search=强制联网搜索

        Returns:
            包含参考图列表的结果
        """
        logger.info(f"ReferenceAgent 生成参考图: {project_id}, requirement={requirement[:50]}...")

        # Step 1: 获取 MCP 工具（text2image 和 web_search 都在同一 Server）
        async with MCPClient(MCP_SERVER_URLS["text2image"]) as mcp_client:
            mcp_tools = await mcp_client.list_tools()
            if not mcp_tools:
                return {
                    "success": False,
                    "error": "MCP Server 无可用工具",
                    "project_id": project_id,
                }

            functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]
            llm = get_llm_client()

            # 构建上下文
            context = requirement
            if design_brief:
                context = f"设计摘要：{json.dumps(design_brief, ensure_ascii=False)}\n\n用户需求：{requirement}"

            system_prompt = REFERENCE_IMAGE_SYSTEM_PROMPT.format(requirement=context)

            # Step 2: LLM Function Calling
            user_msg = f"请为以下需求生成参考图：{requirement}"

            result = await llm.generate_with_tools(
                messages=[{"role": "user", "content": user_msg}],
                tools=functions,
                system_prompt=system_prompt,
            )

            tool_calls = result.get("tool_calls", [])
            if not tool_calls:
                content = result.get("content", "")
                return {
                    "success": False,
                    "error": f"LLM 未调用工具: {content[:200]}",
                    "project_id": project_id,
                }

            # Step 3: 执行 MCP 工具
            tool_call = tool_calls[0]
            tool_name = tool_call["name"]
            raw_args = tool_call["arguments"]
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            logger.info(f"[ReferenceAgent] 调用 {tool_name}: {str(args)[:200]}")

            mcp_result = await mcp_client.call_tool(tool_name, args)

        # Step 4: 保存结果
        saved_assets = []
        all_images = []

        if tool_name == "text2image" and mcp_result.get("success"):
            image_url = mcp_result.get("image_url")
            if image_url:
                all_images.append({
                    "name": f"文生图_{requirement[:20]}",
                    "url": image_url,
                    "source": "text2image",
                })

        elif tool_name == "web_search" and mcp_result.get("success"):
            images_list = mcp_result.get("images", [])[:3]
            for i, img_url in enumerate(images_list):
                all_images.append({
                    "name": f"搜索参考图_{i+1}",
                    "url": img_url,
                    "source": "web_search",
                })

        for img in all_images:
            asset = AssetService.create_asset(
                db=db,
                project_id=project_id,
                asset_type="reference",
                name=img.get("name") or f"Ref_{img.get('source', 'unknown')}",
                file_url=img.get("url") or img.get("image_url"),
                extra_data={
                    "source": img.get("source", "mcp"),
                    "tool_name": tool_name,
                    "tool_args": args,
                    "mcp_result": mcp_result,
                }
            )
            saved_assets.append(asset)

        logger.info(f"ReferenceAgent 生成 {len(saved_assets)} 张参考图")

        return {
            "requirement": requirement,
            "tool_name": tool_name,
            "tool_args": args,
            "mcp_result": mcp_result,
            "reference_images": [
                {
                    "id": asset.id,
                    "project_id": asset.project_id,
                    "asset_type": asset.asset_type,
                    "name": asset.name,
                    "file_url": asset.file_url,
                    "extra_data": asset.extra_data,
                    "created_at": asset.created_at.isoformat() if asset.created_at else None
                }
                for asset in saved_assets
            ]
        }

    @classmethod
    async def search_and_generate(
        cls,
        db: Session,
        project_id: str,
        requirement: str
    ) -> Dict[str, Any]:
        """
        搜索并生成参考图的便捷方法

        Args:
            db: 数据库会话
            project_id: 项目ID
            requirement: 用户需求描述

        Returns:
            生成结果
        """
        from app.agents.main_agent import MainAgent

        try:
            design_brief = MainAgent.analyze_design_brief(requirement)
            if hasattr(design_brief, '__await__'):
                design_brief = await design_brief
        except Exception as e:
            logger.warning(f"解析 design_brief 失败: {e}")
            design_brief = None

        return await cls.generate_reference_images(db, project_id, requirement, design_brief)
