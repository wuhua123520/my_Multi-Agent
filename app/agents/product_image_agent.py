"""
ProductImageAgent - 产品图生成子智能体

对应 PRD §8/§9 节点契约：
  产品图 | 多视角图[]、风格锚点 | 产品图[] | 图生图 workflow | 电商级产品图

职责：
- 接收 3D 模型多视角截图 + 用户需求
- LLM 通过 Function Calling 直接调用 generate_product_image 工具
- 保存到数据库，标记血缘

重构（2026-07）：统一 Function Calling 模式，LLM 直接生成工具调用，
不再分两步（起草 prompt → 调 MCP）。
"""
import logging
import json
from typing import Dict, Any, List, Optional
from sqlalchemy.orm import Session

from app.llm import get_llm_client
from app.llm.mcp_tools import (
    MCPClient,
    mcp_tool_to_function,
    mcp_func_to_bind_dict,
    MCP_SERVER_URLS,
)
from app.services.asset_service import AssetService
from app.models.db import AssetType, AssetSource

logger = logging.getLogger(__name__)

PRODUCT_IMAGE_MCP_SERVER_URL = MCP_SERVER_URLS["product_image"]


# ==================== ProductImageAgent ====================

PRODUCT_IMAGE_SYSTEM_PROMPT = """你是一个电商产品图生成规划助手。

【产品图定位 - PRD §8/§9】
- 产品图 = 用 3D 模型的多视角图，生成一张电商级产品展示图
- 强调：贴合商品气质的真实感背景、专业电商摄影、主体突出、细节清晰
- 与展板图的关键差异：
  * 展板图 = 保持与多视角图第一张同风格、版面感（统一风格）
  * 产品图 = 贴合商品气质的真实场景合成（场景融合）

【多视角图信息】
- 共 {screenshot_count} 张多视角图
- 风格锚点：第一张多视角图（自动作为 style_anchor_url）

【用户需求】
{requirement}

【任务】
根据用户需求和多视角图信息，调用 generate_product_image 工具生成产品图。

【要求】
1. 背景必须贴合商品属性（如：皮具配木质桌面+布料衬底、家电配简洁家居场景、首饰配高级丝绒布），禁止纯白底
2. 强调专业电商摄影风格：真实光影、主体居中、产品占画面 50%~65%
3. 突出产品细节与材质质感
4. 提示词中不要出现"3D 截图"、"渲染图"等元描述词
5. negative_prompt 至少包含：模糊, 低质量, 变形, 水印, 多余文字, 穿帮

【注意事项】
- screenshot_urls 必须传入所有多视角图 URL
- style_anchor_url 传第一张截图 URL
- prompt 用中文撰写，80~200 字
"""


class ProductImageAgent:
    """
    ProductImageAgent - 产品图生成子智能体（Function Calling 模式）
    """

    @classmethod
    async def generate_product_image(
        cls,
        db: Session,
        project_id: str,
        screenshot_urls: List[str],
        requirement: str,
        parent_asset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        生成产品图 - 主流程（Function Calling 模式）

        1. LLM 通过 Function Calling 直接调用 MCP generate_product_image
        2. 保存资产（AssetType.PRODUCT_IMAGE，带血缘）

        Args:
            db: 数据库会话
            project_id: 项目 ID
            screenshot_urls: 3D 多视角截图 URL 数组
            requirement: 用户需求描述
            parent_asset_id: 上游 3D 模型资产 ID（用于血缘）

        Returns:
            产品图生成结果
        """
        logger.info(
            f"ProductImageAgent 生成产品图: {project_id}, screenshots={len(screenshot_urls)}"
        )

        if not screenshot_urls:
            return {
                "success": False,
                "error": "缺少 3D 模型多视角截图（screenshot_urls）",
                "project_id": project_id,
            }

        # Step 1: 获取 MCP 工具 Schema
        async with MCPClient(PRODUCT_IMAGE_MCP_SERVER_URL) as mcp_client:
            mcp_tools = await mcp_client.list_tools()
            if not mcp_tools:
                return {
                    "success": False,
                    "error": "MCP Server product_image 不可用",
                    "project_id": project_id,
                }

            functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]
            llm = get_llm_client()

            # Step 2: LLM Function Calling
            system_prompt = PRODUCT_IMAGE_SYSTEM_PROMPT.format(
                requirement=requirement or "为该产品制作一张产品图",
                screenshot_count=len(screenshot_urls),
            )

            user_msg = (
                f"请为以下 3D 多视角截图生成电商产品图：\n"
                f"screenshot_urls: {json.dumps(screenshot_urls)}\n"
                f"用户需求: {requirement or '为该产品制作一张产品图'}"
            )

            result = await llm.generate_with_tools(
                messages=[{"role": "user", "content": user_msg}],
                tools=functions,
                system_prompt=system_prompt,
            )

            tool_calls = result.get("tool_calls", [])
            if not tool_calls:
                content = result.get("content", "")
                logger.error(f"LLM 未调用工具: {content[:200]}")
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

            # 兜底：确保 screenshot_urls 传入
            if "screenshot_urls" not in args or not args["screenshot_urls"]:
                args["screenshot_urls"] = screenshot_urls

            logger.info(f"[ProductImageAgent] 调用 {tool_name}: prompt={str(args.get('prompt', ''))[:50]}...")

            mcp_result = await mcp_client.call_tool(tool_name, args)

        # Step 4: 处理结果
        if not mcp_result.get("success"):
            logger.error(f"产品图生成失败: {mcp_result.get('error')}")
            return {
                "success": False,
                "error": mcp_result.get("error"),
                "project_id": project_id,
            }

        image_url = mcp_result.get("image_url")
        if not image_url:
            return {"success": False, "error": "MCP 返回成功但缺少 image_url", "project_id": project_id}

        # Step 5: 保存资产
        asset = AssetService.create_asset(
            db=db,
            project_id=project_id,
            asset_type=AssetType.PRODUCT_IMAGE.value,
            name=f"产品图-{project_id[:8]}",
            file_url=image_url,
            extra_data={
                "source": "product_image_mcp",
                "tool": tool_name,
                "screenshot_urls": screenshot_urls,
                "prompt": args.get("prompt"),
                "size": args.get("size", "2K"),
                "negative_prompt": args.get("negative_prompt"),
                "task_id": mcp_result.get("task_id"),
                "local_path": mcp_result.get("local_path"),
            },
            source=AssetSource.AI_GENERATED.value,
            parent_asset_id=parent_asset_id,
            source_node="product_image",
        )
        logger.info(f"ProductImageAgent 产品图已保存: {asset.id}")

        return {
            "success": True,
            "asset_id": asset.id,
            "project_id": project_id,
            "image_url": image_url,
            "local_path": mcp_result.get("local_path"),
            "task_id": mcp_result.get("task_id"),
            "prompt": args.get("prompt"),
            "size": args.get("size", "2K"),
            "style_anchor_url": screenshot_urls[0] if screenshot_urls else None,
            "screenshot_urls": screenshot_urls,
            "asset_type": AssetType.PRODUCT_IMAGE.value,
            "parent_asset_id": parent_asset_id,
        }
