"""
Model3DAgent - 3D模型生成子智能体

职责：
- 接收精细效果图或参考图
- 通过 LLM Function Calling 直接调用 text_to_3d 工具生成3D模型
- 返回模型URL和预览图

重构（2026-07）：统一 Function Calling 模式，不再裸调 client.ainvoke()。
"""
import logging
import json
from typing import Dict, Any, Optional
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

MCP_SERVER_URL = MCP_SERVER_URLS["model_3d"]


# ==================== Model3DAgent ====================

MODEL_3D_SYSTEM_PROMPT = """你是一个3D模型生成规划助手。

【你的职责】
根据用户提供的图片和需求，决定调用 text_to_3d 工具的参数。

【输入信息】
- 精细效果图 URL：{refined_image_url}
- 精细效果图描述：{refined_image_description}
- 用户需求：{user_requirement}

【参数说明】
- image_url: 输入图片 URL（直接使用 provided）
- texture_quality: 纹理质量，"standard"

【决策原则】
- texture_quality 默认 "standard"，除非用户明确要求高质量或产品细节非常重要
- model_name 用产品类型命名，如"皮质钱包"、"陶瓷茶杯"
- 只要 URL 格式正确即视为有效图片

请直接调用 text_to_3d 工具。"""


class Model3DAgent:
    """
    Model3DAgent - 3D模型生成子智能体（Function Calling 模式）

    核心能力：
    - 接收图片URL（精细效果图或参考图）
    - LLM Function Calling 直接调用 text_to_3d 工具生成3D模型
    - 返回模型URL和预览图
    """

    @classmethod
    async def generate_3d_model(
        cls,
        db: Session,
        project_id: str,
        refined_image_url: str,
        refined_image_description: str = "",
        user_requirement: str = "",
        texture_quality: str = "standard"
    ) -> Dict[str, Any]:
        """
        生成3D模型 - 主流程（Function Calling 模式）

        1. LLM Function Calling 直接调用 MCP text_to_3d
        2. 保存结果到数据库
        3. 返回结果

        Args:
            db: 数据库会话
            project_id: 项目ID
            refined_image_url: 精细效果图URL
            refined_image_description: 图片描述（可选）
            user_requirement: 用户需求描述（可选）
            texture_quality: 纹理质量，可选 "standard" 或 "high"（可由 LLM 调整）

        Returns:
            包含3D模型信息的结果
        """
        logger.info(f"Model3DAgent 生成3D模型: {project_id}")

        if not refined_image_description:
            refined_image_description = user_requirement or "产品效果图"

        # Step 1: 获取 MCP 工具 Schema
        async with MCPClient(MCP_SERVER_URL) as mcp_client:
            mcp_tools = await mcp_client.list_tools()
            if not mcp_tools:
                return {
                    "success": False,
                    "error": "MCP Server model_3d 不可用",
                    "project_id": project_id,
                }

            functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]
            llm = get_llm_client()

            # Step 2: LLM Function Calling
            system_prompt = MODEL_3D_SYSTEM_PROMPT.format(
                refined_image_url=refined_image_url,
                refined_image_description=refined_image_description,
                user_requirement=user_requirement,
            )

            user_msg = (
                f"请根据以下信息生成3D模型：\n"
                f"image_url: {refined_image_url}\n"
                f"图片描述: {refined_image_description}\n"
                f"用户需求: {user_requirement or '无'}"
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

            # 兜底：确保 image_url 传入
            if "image_url" not in args or not args["image_url"]:
                args["image_url"] = refined_image_url

            # 允许 LLM 调整 texture_quality
            final_texture_quality = args.get("texture_quality", texture_quality)
            model_name = args.get("model_name", f"3D模型_{project_id[:8]}")

            logger.info(f"[Model3DAgent] 调用 {tool_name}: image={refined_image_url[:50]}..., quality={final_texture_quality}")

            mcp_result = await mcp_client.call_tool(tool_name, args)

        # Step 4: 处理结果
        if not mcp_result.get("success"):
            logger.error(f"3D模型生成失败: {mcp_result.get('error')}")
            return {
                "success": False,
                "error": mcp_result.get("error"),
                "task_id": mcp_result.get("task_id"),
                "project_id": project_id,
            }

        # Step 5: 保存到数据库
        asset = AssetService.create_asset(
            db=db,
            project_id=project_id,
            asset_type=AssetType.MODEL_3D.value,
            name=model_name,
            file_url=mcp_result.get("model_url"),
            extra_data={
                "preview_url": mcp_result.get("preview_url"),
                "video_url": mcp_result.get("video_url"),
                "task_id": mcp_result.get("task_id"),
                "texture_quality": final_texture_quality,
                "source_image": refined_image_url,
                "image_description": refined_image_description,
                "llm_args": args,
            }
        )

        logger.info(f"Model3DAgent 生成成功: {asset.id}")

        return {
            "asset_id": asset.id,
            "project_id": asset.project_id,
            "name": asset.name,
            "file_url": asset.file_url,
            "preview_url": mcp_result.get("preview_url"),
            "model_url": mcp_result.get("model_url"),
            "video_url": mcp_result.get("video_url"),
            "task_id": mcp_result.get("task_id"),
            "texture_quality": final_texture_quality,
            "extra_data": asset.extra_data,
            "created_at": asset.created_at.isoformat() if asset.created_at else None
        }

    @classmethod
    async def generate_preview_images(
        cls,
        db: Session,
        project_id: str,
        model_asset_id: str
    ) -> Dict[str, Any]:
        """
        为现有模型生成预览图（目前由生成时一并提供）

        Args:
            db: 数据库会话
            project_id: 项目ID
            model_asset_id: 模型资产ID

        Returns:
            预览图信息
        """
        logger.info(f"Model3DAgent 获取预览图: {model_asset_id}")

        asset = AssetService.get_asset(db, model_asset_id)
        if not asset:
            return {"success": False, "error": "Asset not found"}

        return {
            "success": True,
            "preview_url": asset.extra_data.get("preview_url") if asset.extra_data else None,
            "asset_id": asset.id
        }

    @classmethod
    def supports_format(cls, format: str) -> bool:
        """检查是否支持指定格式"""
        return format.lower() in ["glb", "obj"]
