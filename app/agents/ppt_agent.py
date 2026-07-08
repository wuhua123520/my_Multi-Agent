"""
PPTAgent - PPT生成子智能体

职责：
- 接收产品信息（design_brief + context）
- 使用 LLM Function Calling 调用 generate_ppt_html 和 html_to_pptx 工具
- 返回 PPT 结果

重构（2026-07）：统一 Function Calling 模式，MCP 工具调用走 FC。
"""
import json
import logging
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
from app.models.db import AssetType

logger = logging.getLogger(__name__)

MCP_SERVER_URL = MCP_SERVER_URLS["ppt"]

PPT_GENERATE_SYSTEM_PROMPT = """你是一个产品介绍 PPT 设计师（苹果/小米 Keynote 级别）。

【你的职责】
根据用户需求和产品信息，调用 generate_ppt_html 工具生成 PPT HTML。

【产品信息】
- 产品类型：{product_type}
- 设计风格：{style}
- 使用场景：{scenario}
- 材料/工艺：{materials}
- 关键词：{keywords}
- 卖点：{selling_points}
- 用户需求：{requirement}

【参考图】
{reference_images}

【任务】
根据产品信息，调用 generate_ppt_html 工具生成 PPT HTML。

【要求】
1. 所有文字内容必须使用中文
2. PPT 结构：封面 → 产品展示 → 核心卖点1 → 核心卖点2 → 规格参数 → 总结
3. 每张幻灯片精致、有层次、有视觉焦点
4. 6-8 张幻灯片
5. 可以嵌入参考图增强视觉效果

请直接调用 generate_ppt_html 工具。"""

PPT_OUTLINE_SYSTEM_PROMPT = """你是一个 PPT 策划助手。

【产品信息】
- 产品类型：{product_type}
- 设计风格：{style}
- 使用场景：{scenario}
- 材料/工艺：{materials}
- 关键词：{keywords}
- 卖点：{selling_points}
- 用户需求：{requirement}

【已有资产】
- 精细效果图：{has_refined_image}
- 3D 模型：{has_3d_model}
- 产品图：{has_product_image}
- 展板图：{has_display_board}

【用户修正意见】
{user_feedback}

请直接返回 PPT 大纲 JSON（不需要调用工具，直接在回复中输出 JSON）。

返回格式：
```json
{{
    "outline": [
        {{"page": 1, "title": "...", "subtitle": "...", "content_bullets": []}},
        ...
    ],
    "theme_color": "#2C3E50",
    "filename": "产品介绍_PPT大纲"
}}
```"""


class PPTAgent:
    """
    PPTAgent - PPT生成子智能体（Function Calling 模式）

    核心能力：
    - 接收产品信息（design_brief + context）
    - LLM Function Calling 生成 HTML + 转 PPTX
    - 保存结果到数据库
    """

    @classmethod
    async def generate_outline(
        cls,
        db: Session,
        project_id: str,
        design_brief: Dict[str, Any],
        context: Dict[str, Any],
        user_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        生成 PPT 大纲 - 两步流程的第一步。

        1. LLM 根据产品信息生成大纲 JSON
        2. 保存大纲为 Asset（AssetType.PPT_OUTLINE）
        3. 设置 pending_task = "ppt_outline_confirm"，中断等待用户确认

        Args:
            db: 数据库会话
            project_id: 项目ID
            design_brief: 设计需求摘要
            context: 完整项目上下文
            user_feedback: 用户对上一版大纲的修正意见（重做时传入）

        Returns:
            大纲资产信息（带 pending_task 供 workflow 中断）
        """
        logger.info(f"PPTAgent 生成PPT大纲: {project_id}, feedback={user_feedback}")

        selling_points: List[str] = []
        if context.get("selling_points"):
            if isinstance(context["selling_points"], list):
                selling_points = context["selling_points"]
            elif isinstance(context["selling_points"], str):
                selling_points = [context["selling_points"]]

        product_type = design_brief.get("product_type", "产品")
        has_refined = bool(context.get("refined_image"))
        has_3d = bool(context.get("model_3d"))
        has_product = bool(context.get("product_images"))
        has_display = bool(context.get("display_board_images"))

        system_prompt = PPT_OUTLINE_SYSTEM_PROMPT.format(
            product_type=product_type,
            style=design_brief.get("style", ""),
            scenario=design_brief.get("scenario", ""),
            materials=", ".join(design_brief.get("materials", [])),
            keywords=", ".join(design_brief.get("keywords", [])),
            selling_points=", ".join(selling_points) if selling_points else "",
            requirement=design_brief.get("requirement", f"为这款{product_type}制作产品介绍PPT"),
            has_refined_image="有" if has_refined else "无",
            has_3d_model="有" if has_3d else "无",
            has_product_image="有" if has_product else "无",
            has_display_board="有" if has_display else "无",
            user_feedback=user_feedback or "无",
        )

        llm = get_llm_client()
        user_msg = f"请为产品「{product_type}」生成 PPT 大纲。"

        try:
            result = await llm.generate_with_tools(
                messages=[{"role": "user", "content": user_msg}],
                tools=[],  # 大纲不走 MCP 工具
                system_prompt=system_prompt,
            )
            content = result.get("content", "")
            outline_data = cls._parse_outline_response(content)
        except Exception as e:
            logger.error(f"LLM 生成大纲失败: {e}")
            outline_data = cls._default_outline(product_type)

        filename = outline_data.get("filename", f"{product_type.replace(' ', '_')}_ppt_outline")

        # 保存大纲资产
        asset = AssetService.create_asset(
            db=db,
            project_id=project_id,
            asset_type=AssetType.PPT_OUTLINE.value,
            name=f"{product_type} - PPT大纲",
            extra_data={
                "outline": outline_data.get("outline", []),
                "theme_color": outline_data.get("theme_color", "#2C3E50"),
                "filename": filename,
                "product_type": product_type,
                "style": design_brief.get("style", ""),
            },
        )

        logger.info(f"PPTAgent 大纲已保存: {asset.id}")

        return {
            "asset_id": asset.id,
            "name": asset.name,
            "outline": outline_data.get("outline", []),
            "theme_color": outline_data.get("theme_color", "#2C3E50"),
            "filename": filename,
            "pending_task": "ppt_outline_confirm",
        }

    @classmethod
    def _parse_outline_response(cls, response: str) -> Dict[str, Any]:
        """解析 LLM 返回的大纲 JSON"""
        import re
        try:
            match = re.search(r'```json\s*(.*?)\s*```', response, re.DOTALL)
            if match:
                return json.loads(match.group(1))
            return json.loads(response)
        except Exception:
            logger.warning("大纲 JSON 解析失败，使用默认")
            return cls._default_outline("产品")

    @classmethod
    def _default_outline(cls, product_type: str) -> Dict[str, Any]:
        """默认大纲（LLM 不可用时）"""
        return {
            "outline": [
                {"page": 1, "title": f"{product_type}产品介绍", "subtitle": "", "content_bullets": []},
                {"page": 2, "title": "产品概述", "subtitle": "", "content_bullets": []},
                {"page": 3, "title": "设计亮点", "subtitle": "", "content_bullets": []},
                {"page": 4, "title": "材质与工艺", "subtitle": "", "content_bullets": []},
                {"page": 5, "title": "使用场景", "subtitle": "", "content_bullets": []},
                {"page": 6, "title": "规格参数", "subtitle": "", "content_bullets": []},
                {"page": 7, "title": "谢谢观看", "subtitle": "", "content_bullets": []},
            ],
            "theme_color": "#2C3E50",
            "filename": f"{product_type.replace(' ', '_')}_ppt_outline",
        }

    @classmethod
    async def generate_ppt(
        cls,
        db: Session,
        project_id: str,
        design_brief: Dict[str, Any],
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        生成产品介绍 PPT - 主流程（Function Calling 模式）

        1. LLM Function Calling 调用 generate_ppt_html（MCP Tool 1）
        2. LLM Function Calling 调用 html_to_pptx（MCP Tool 2）
        3. 保存到数据库

        Args:
            db: 数据库会话
            project_id: 项目ID
            design_brief: 设计需求摘要
            context: 完整项目上下文

        Returns:
            生成的 PPT 资产信息
        """
        logger.info(f"PPTAgent 开始生成PPT: {project_id}")

        product_type = design_brief.get("product_type", "产品")

        # 提取参考图
        reference_images: List[Dict[str, str]] = []
        if context.get("refined_image") and context["refined_image"].get("file_url"):
            reference_images.append({
                "url": context["refined_image"]["file_url"],
                "label": "精细效果图"
            })
        if context.get("product_images"):
            for img in context["product_images"][:3]:
                if img.get("file_url"):
                    reference_images.append({
                        "url": img["file_url"],
                        "label": img.get("name", "产品图")
                    })

        selling_points: List[str] = []
        if context.get("selling_points"):
            if isinstance(context["selling_points"], list):
                selling_points = context["selling_points"]
            elif isinstance(context["selling_points"], str):
                selling_points = [context["selling_points"]]

        ref_images_str = "\n".join(
            f"- {r['label']}: {r['url']}" for r in reference_images
        ) if reference_images else "无"

        system_prompt = PPT_GENERATE_SYSTEM_PROMPT.format(
            product_type=product_type,
            style=design_brief.get("style", ""),
            scenario=design_brief.get("scenario", ""),
            materials=", ".join(design_brief.get("materials", [])),
            keywords=", ".join(design_brief.get("keywords", [])),
            selling_points=", ".join(selling_points) if selling_points else "",
            requirement=design_brief.get("requirement", f"为这款{product_type}制作产品介绍PPT"),
            reference_images=ref_images_str,
        )

        user_msg = f"请为产品「{product_type}」生成 PPT HTML。"

        # Step 1: 获取 MCP 工具 + LLM FC
        async with MCPClient(MCP_SERVER_URL) as mcp_client:
            mcp_tools = await mcp_client.list_tools()
            if not mcp_tools:
                raise RuntimeError("MCP Server ppt 不可用")

            functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]
            llm = get_llm_client()

            # Step 1: 调用 generate_ppt_html
            logger.info(f"[PPTAgent] Step 1: generate_ppt_html")
            result = await llm.generate_with_tools(
                messages=[{"role": "user", "content": user_msg}],
                tools=functions,
                system_prompt=system_prompt,
            )

            tool_calls = result.get("tool_calls", [])
            if not tool_calls:
                content = result.get("content", "")
                raise RuntimeError(f"LLM 未调用工具: {content[:200]}")

            tool_call = tool_calls[0]
            tool_name = tool_call["name"]
            raw_args = tool_call["arguments"]
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

            logger.info(f"[PPTAgent] 调用 {tool_name}: {str(args)[:200]}")
            html_result = await mcp_client.call_tool(tool_name, args)

            if not html_result.get("success"):
                raise RuntimeError(f"HTML 生成失败: {html_result.get('error', '未知错误')}")

            html_content = html_result["html"]
            slide_count = html_result.get("slide_count", 0)
            ppt_title = html_result.get("title", f"{product_type}产品介绍PPT")
            logger.info(f"[PPTAgent] Step 1 完成, slide_count={slide_count}")

            # Step 2: 调用 html_to_pptx
            filename = args.get("filename", f"{product_type.replace(' ', '_')}_product_intro")
            logger.info(f"[PPTAgent] Step 2: html_to_pptx")

            pptx_result = await mcp_client.call_tool("html_to_pptx", {
                "html_content": html_content,
                "filename": filename,
            })

            if not pptx_result.get("success"):
                raise RuntimeError(f"PPTX 转换失败: {pptx_result.get('error', '未知错误')}")

        pptx_path = pptx_result.get("pptx_path", "")
        pptx_url = pptx_result.get("pptx_url", "")
        logger.info(f"[PPTAgent] Step 2 完成, slides={pptx_result.get('slide_count')}")

        # Step 3: 保存到数据库
        asset = AssetService.create_asset(
            db=db,
            project_id=project_id,
            asset_type=AssetType.PPT.value,
            name=ppt_title,
            file_path=pptx_path,
            file_url=pptx_url,
            extra_data={
                "product_type": product_type,
                "style": design_brief.get("style", "现代"),
                "format": "pptx",
                "slide_count": slide_count,
                "html_elapsed": html_result.get("elapsed_seconds", 0),
                "pptx_elapsed": pptx_result.get("elapsed_seconds", 0),
                "reference_images": reference_images,
            }
        )

        logger.info(f"PPTAgent 生成PPT完成: {asset.id}, slides={slide_count}")

        return {
            "asset_id": asset.id,
            "name": asset.name,
            "file_path": asset.file_path,
            "file_url": asset.file_url,
            "extra_data": asset.extra_data,
        }

    @classmethod
    async def build_context_from_project(
        cls,
        db: Session,
        project_id: str
    ) -> Dict[str, Any]:
        """
        从项目构建完整上下文。

        Args:
            db: 数据库会话
            project_id: 项目ID

        Returns:
            完整项目上下文
        """
        all_assets = AssetService.get_all_assets(db, project_id)

        context: Dict[str, Any] = {
            "reference_images": [],
            "sketch": None,
            "refined_image": None,
            "model_3d": None,
            "display_board_images": [],
            "product_images": [],
            "ppt_outline": None,
            "ppt": None,
        }

        for asset in all_assets:
            asset_info = {
                "id": asset.id,
                "name": asset.name,
                "file_path": asset.file_path,
                "file_url": asset.file_url,
                "extra_data": asset.extra_data,
            }

            if asset.asset_type == AssetType.REFERENCE.value:
                context["reference_images"].append(asset_info)
            elif asset.asset_type == AssetType.SKETCH.value:
                context["sketch"] = asset_info
            elif asset.asset_type == AssetType.REFINED_IMAGE.value:
                context["refined_image"] = asset_info
            elif asset.asset_type == AssetType.MODEL_3D.value:
                context["model_3d"] = asset_info
            elif asset.asset_type == AssetType.DISPLAY_BOARD.value:
                context["display_board_images"].append(asset_info)
            elif asset.asset_type == AssetType.PRODUCT_IMAGE.value:
                context["product_images"].append(asset_info)
            elif asset.asset_type == AssetType.PPT_OUTLINE.value:
                context["ppt_outline"] = asset_info
            elif asset.asset_type == AssetType.PPT.value:
                context["ppt"] = asset_info

        return context
