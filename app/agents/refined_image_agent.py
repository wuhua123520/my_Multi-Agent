"""RefinedImageAgent - 精细效果图生成子智能体（Function Calling 版本）"""
import json
import logging
from typing import Dict, Any, Optional
from sqlalchemy.orm import Session
from app.services.asset_service import AssetService
from app.models.db import AssetType
from app.llm import get_llm_client, LLMConfigurationError
from app.llm.prompts import SKETCH_TO_IMAGE_PROMPT, SKETCH_TO_IMAGE_PROMPT_FC
from app.llm.mcp_tools import MCPClient, get_mcp_tools, mcp_tool_to_function, mcp_func_to_bind_dict

logger = logging.getLogger(__name__)

MCP_SKETCH_SERVER_URL = "http://127.0.0.1:8002/mcp"


async def call_sketch_mcp_tool(tool_name: str, arguments: Dict) -> Dict[str, Any]:
    """
    调用 sketch_to_image MCP 工具（保留原接口，内部已用 MCPClient 重写）。
    此函数仍可直接调用，跳过 function calling 循环。
    """
    async with MCPClient(MCP_SKETCH_SERVER_URL) as client:
        return await client.call_tool(tool_name, arguments)


class RefinedImageAgent:
    """
    RefinedImageAgent - 精细效果图生成子智能体

    支持两种调用模式：
    1. function_calling 模式（推荐）：LLM 直接通过 MCP Schema 做 function calling，
       参数由 LLM 直接生成并执行，无需文本解析，100% 结构化。
    2. text_completion 模式（兼容旧逻辑）：通过 prompt 让 LLM 输出 JSON，
       Agent 手动解析后调用 MCP 工具。

    使用 function_calling 模式时，LLM 直接从 MCP Server 获取工具 Schema，
    知道参数类型、必填项、枚举值，保证参数 100% 正确。
    """

    @classmethod
    async def generate_with_llm(
        cls,
        db: Session,
        project_id: str,
        sketch_path: str,
        user_description: str,
        user_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        LLM 生成调用参数并执行（文本补全模式，兼容旧逻辑）。
        内部调用 _generate_mcp_args → MCP 工具。
        """
        logger.info(f"RefinedImageAgent 处理请求: {project_id} (text_completion 模式)")

        llm_args = await cls._generate_mcp_args(user_description, user_feedback)
        prompt = llm_args.get("prompt", user_description)
        size = llm_args.get("size", "768*768")

        logger.info(f"LLM 生成参数: prompt={prompt[:50]}..., size={size}")

        result = await call_sketch_mcp_tool(
            tool_name="sketch_to_image",
            arguments={
                "sketch": sketch_path,
                "prompt": prompt,
                "size": size
            }
        )

        if not result.get("success"):
            raise Exception(result.get("error", "MCP call failed"))

        return cls._save_result(db, project_id, sketch_path, user_description, prompt, result)

    @classmethod
    async def generate_with_function_calling(
        cls,
        db: Session,
        project_id: str,
        sketch_path: str,
        user_description: str,
        user_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        通过 Function Calling 生成精细效果图（推荐模式）。

        核心区别于 generate_with_llm：
        - LLM 直接接收 MCP 工具 Schema，不依赖 prompt 引导输出 JSON
        - LLM 返回 {tool_name, arguments}，由 Agent 直接转发给 MCP Server
        - 参数类型和约束由 MCP Schema 保证，LLM 不可能生成非法参数

        Args:
            db: 数据库会话
            project_id: 项目ID
            sketch_path: 草图文件路径或公网 URL
            user_description: 用户自然语言描述
            user_feedback: 用户修改反馈（不满意重试时传入）

        Returns:
            生成的精细效果图资产信息
        """
        logger.info(f"RefinedImageAgent 处理请求: {project_id} (function_calling 模式)")

        llm = get_llm_client()

        # 1. 从 MCP Server 获取工具 Schema（这一步是核心）
        mcp_tools = await get_mcp_tools("sketch_to_image")
        if not mcp_tools:
            logger.warning("MCP Server 无可用工具，降级到 text_completion 模式")
            return await cls.generate_with_llm(db, project_id, sketch_path, user_description, user_feedback)

        # 2. 构建 system prompt（function calling 专用）
        system_prompt = SKETCH_TO_IMAGE_PROMPT_FC
        if user_feedback:
            system_prompt += (
                f"\n\n【用户修正意见（请在生成时务必采纳）】：\n{user_feedback}"
            )

        # 3. 用户消息
        user_msg = (
            f"请为以下草图生成精细效果图：\n"
            f"草图路径/URL: {sketch_path}\n"
            f"用户需求: {user_description}"
        )

        # 4. 转换 MCP Schema → LangChain function format
        functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]

        # 5. 第一轮：LLM 根据用户需求 + 工具 Schema 生成参数
        result = await llm.generate_with_tools(
            messages=[{"role": "user", "content": user_msg}],
            tools=functions,
            system_prompt=system_prompt,
        )

        tool_calls = result["tool_calls"]

        if not tool_calls:
            # LLM 选择了不调用工具，直接返回文本
            content = result.get("content", "")
            logger.warning(f"LLM 未调用工具，直接回复: {content[:200]}")
            raise Exception(f"LLM 未生成工具调用: {content[:200]}")

        # 6. 执行 MCP 工具调用
        tool_call = tool_calls[0]
        tool_name = tool_call["name"]
        raw_args = tool_call["arguments"]

        if isinstance(raw_args, str):
            args = json.loads(raw_args)
        else:
            args = raw_args

        # 注入 sketch_path（LLM 可能不知道完整路径，兜底补充）
        if "sketch" not in args or not args["sketch"]:
            args["sketch"] = sketch_path

        logger.info(f"[function_calling] 调用 MCP 工具: {tool_name}, 参数 keys: {list(args.keys())}")

        async with MCPClient(MCP_SKETCH_SERVER_URL) as mcp_client:
            mcp_result = await mcp_client.call_tool(tool_name, args)

        if not mcp_result.get("success"):
            raise Exception(mcp_result.get("error", "MCP call failed"))

        # 7. 提取 prompt 参数用于保存（从工具调用参数中获取）
        used_prompt = args.get("prompt", user_description)
        used_size = args.get("size", "768*768")

        return cls._save_result(
            db, project_id,
            sketch_path=sketch_path,
            user_description=user_description,
            prompt=used_prompt,
            result=mcp_result,
        )

    @classmethod
    async def _generate_mcp_args(
        cls,
        user_description: str,
        user_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """LLM 生成 MCP 调用参数（文本补全模式）。"""
        try:
            llm = get_llm_client()
            prompt_base = SKETCH_TO_IMAGE_PROMPT.format(user_description=user_description)
            if user_feedback:
                prompt_with_feedback = (
                    f"{prompt_base}\n\n"
                    f"【用户修正意见（请在生成时务必采纳）】：\n{user_feedback}"
                )
            else:
                prompt_with_feedback = prompt_base
            response = await llm.generate(prompt_with_feedback)

            content = response.get("content", "") if isinstance(response, dict) else str(response)

            import re
            json_match = re.search(r'```json\s*(.*?)\s*```', content, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
            return json.loads(content)

        except (LLMConfigurationError, Exception) as e:
            logger.warning(f"LLM 生成参数失败，使用默认: {e}")
            return {
                "prompt": user_description,
                "size": "768*768"
            }

    @classmethod
    def _save_result(
        cls,
        db: Session,
        project_id: str,
        sketch_path: str,
        user_description: str,
        prompt: str,
        result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """保存生成结果到数据库"""
        image_url = result.get("image_url")
        local_path = result.get("local_path", "")
        task_id = result.get("task_id", "")

        asset = AssetService.create_asset(
            db=db,
            project_id=project_id,
            asset_type=AssetType.REFINED_IMAGE.value,
            name=f"refined_{task_id}",
            file_path=local_path,
            file_url=image_url,
            extra_data={
                "user_description": user_description,
                "generated_prompt": prompt,
                "source_sketch": sketch_path,
                "task_id": task_id
            }
        )

        logger.info(f"RefinedImageAgent 生成完成: {asset.id}")

        return {
            "asset_id": asset.id,
            "name": asset.name,
            "file_path": asset.file_path,
            "file_url": asset.file_url,
            "extra_data": asset.extra_data
        }

    @classmethod
    async def generate(
        cls,
        db: Session,
        project_id: str,
        sketch_path: str,
        user_description: str,
        user_feedback: Optional[str] = None,
        use_function_calling: bool = True,
    ) -> Dict[str, Any]:
        """
        精细效果图生成入口。

        Args:
            use_function_calling: True=推荐模式（LLM 直接通过 MCP Schema 调用），
                                  False=兼容模式（LLM 输出 JSON，Agent 手动解析）
        """
        if use_function_calling:
            return await cls.generate_with_function_calling(
                db, project_id, sketch_path, user_description, user_feedback
            )
        return await cls.generate_with_llm(
            db, project_id, sketch_path, user_description, user_feedback
        )

    @classmethod
    async def generate_refined_image(
        cls,
        db: Session,
        project_id: str,
        sketch_path: str,
        design_brief: Dict[str, Any],
        reference_image_url: Optional[str] = None,
        user_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        生成精细效果图（供工作流调用，默认使用 function_calling 模式）。

        支持两种输入：
        - sketch_path: 草图路径/URL（原有链路）
        - reference_image_url: 参考图URL（新链路：参考图 → 效果图）
        """
        user_description = design_brief.get("requirement", "") or design_brief.get("user_description", "")
        if not user_description:
            user_description = design_brief.get("description", "")

        logger.info(f"generate_refined_image: project={project_id}, mode=function_calling")

        if reference_image_url:
            logger.info(f"[refined_image] 使用参考图输入: {reference_image_url}")
            return await cls._generate_from_reference_function_calling(
                db, project_id, reference_image_url, user_description, user_feedback
            )

        return await cls.generate_with_function_calling(
            db, project_id, sketch_path, user_description, user_feedback
        )

    @classmethod
    async def _generate_from_reference_function_calling(
        cls,
        db: Session,
        project_id: str,
        reference_image_url: str,
        user_description: str,
        user_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        基于参考图生成精细效果图（function_calling 模式）。

        用参考图 URL 作为 sketch 参数，调用 sketch_to_image 工具。
        """
        llm = get_llm_client()

        mcp_tools = await get_mcp_tools("sketch_to_image")
        if not mcp_tools:
            raise Exception("MCP Server sketch_to_image 工具不可用")

        system_prompt = SKETCH_TO_IMAGE_PROMPT_FC
        if user_feedback:
            system_prompt += f"\n\n【用户修正意见】：\n{user_feedback}"

        user_msg = (
            f"请基于以下参考图生成精细效果图：\n"
            f"参考图 URL: {reference_image_url}\n"
            f"用户需求: {user_description}"
        )

        functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]

        result = await llm.generate_with_tools(
            messages=[{"role": "user", "content": user_msg}],
            tools=functions,
            system_prompt=system_prompt,
        )

        tool_calls = result["tool_calls"]
        if not tool_calls:
            raise Exception(f"LLM 未生成工具调用: {result.get('content', '')[:200]}")

        tool_call = tool_calls[0]
        raw_args = tool_call["arguments"]
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args

        # 参考图作为 sketch 输入
        args["sketch"] = reference_image_url

        async with MCPClient(MCP_SKETCH_SERVER_URL) as mcp_client:
            mcp_result = await mcp_client.call_tool(tool_call["name"], args)

        if not mcp_result.get("success"):
            raise Exception(mcp_result.get("error", "MCP call failed"))

        return cls._save_result(
            db, project_id,
            sketch_path=reference_image_url,
            user_description=user_description,
            prompt=args.get("prompt", user_description),
            result=mcp_result,
        )
