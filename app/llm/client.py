"""LLM Client - 统一的 LLM 访问层"""
import json
import logging
from typing import Optional, Type, TypeVar, Dict, Any, List
from functools import lru_cache
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.outputs import ChatGeneration
from langchain_core.messages import HumanMessage, SystemMessage
from app.core.config import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(Exception):
    """LLM 配置错误"""
    pass


class LLMClient:
    """
    统一的 LLM 访问层

    支持的 Provider：
    - openai: OpenAI GPT 系列
    - anthropic: Anthropic Claude 系列
    - mock: 本地开发测试用
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 16384,
        enable_thinking: bool = False,
    ):
        self.provider = provider or settings.LLM_PROVIDER
        self.model = model or settings.LLM_MODEL
        self.api_key = api_key or settings.LLM_API_KEY
        self.base_url = base_url or settings.LLM_BASE_URL
        self.temperature = temperature
        self.max_tokens = settings.LLM_MAX_TOKENS
        self.enable_thinking = enable_thinking
        self._client = None

    def _create_client(self):
        """创建 LLM 客户端"""
        extra_body = {}
        if self.model and self.model.startswith("qwen") and self.enable_thinking is False:
            extra_body["enable_thinking"] = False
            extra_body["thinking_budget"] = 0

        if self.provider == "openai":
            client_kwargs = dict(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            if extra_body:
                client_kwargs["extra_body"] = extra_body
            return ChatOpenAI(**client_kwargs)
        elif self.provider == "anthropic":
            return ChatAnthropic(
                model=self.model,
                api_key=self.api_key,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
        elif self.provider == "mock":
            return MockLLMClient()
        else:
            raise LLMConfigurationError(f"不支持的 LLM Provider: {self.provider}")

    @property
    def client(self):
        """懒加载 LLM 客户端"""
        if self._client is None:
            self._client = self._create_client()
        return self._client

    async def generate(
        self,
        prompt: str,
        schema: Optional[Type[BaseModel]] = None,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any] | BaseModel:
        """
        生成内容

        Args:
            prompt: 用户提示词
            schema: 可选的输出 Schema，用于结构化输出
            system_prompt: 可选的系统提示词

        Returns:
            如果指定了 schema，返回 Pydantic 模型实例
            否则返回字典
        """
        try:
            messages = []
            if system_prompt:
                messages.append(SystemMessage(content=system_prompt))
            messages.append(HumanMessage(content=prompt))

            msg_contents = [getattr(m, 'content', str(m))[:100] for m in messages]
            logger.info(f"实际发送 messages: {msg_contents}")

            response = await self.client.ainvoke(messages)

            raw_content = None

            if hasattr(response, 'content') and response.content:
                raw_content = response.content
            elif hasattr(response, 'content') and isinstance(response.content, list):
                for item in response.content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        raw_content = item.get("text")
                        break
                    elif hasattr(item, "text"):
                        raw_content = getattr(item, "text")
                        break
            if not raw_content and hasattr(response, 'additional_kwargs'):
                raw_content = response.additional_kwargs.get('content')
            if not raw_content and hasattr(response, 'message'):
                msg = response.message
                raw_content = getattr(msg, 'content', None) if hasattr(msg, 'content') else None
            if not raw_content and hasattr(response, 'message'):
                msg = response.message
                ak = getattr(msg, 'additional_kwargs', {}) or {}
                raw_content = ak.get('content')

            content = raw_content if raw_content else ""
            if not content:
                logger.warning(f"LLM 返回空 content，所有提取方式均失败")
            else:
                logger.info(f"LLM 成功提取 content: {content[:100]}...")

            if schema:
                return self._parse_json_to_schema(content, schema)
            else:
                return {"content": content}

        except Exception as e:
            logger.error(f"LLM 生成失败: {e}")
            raise LLMClientError(f"LLM 生成失败: {e}") from e

    async def generate_with_tools(
        self,
        messages: List[Any],
        tools: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        使用 Function Calling 生成内容。

        LLM 可以选择直接回复，也可以返回 tool_calls（结构化工具调用）。

        Args:
            messages: 消息列表，格式为 [{"role": "user", "content": "..."}]，
                     工具结果追加时用 {"role": "tool", "content": "...", "tool_call_id": "..."}
            tools: 工具定义列表，格式为:
                   [{"type": "function", "function": {"name": "...", "description": "...", "parameters": {...}}}]
                   可由 mcp_tools.mcp_func_to_bind_dict() 生成
            system_prompt: 可选的独立系统提示词（优先级高于 messages 中的 system 消息）

        Returns:
            包含以下字段的字典：
            - content: str，LLM 文本回复（无工具调用时）
            - tool_calls: List[Dict]，LLM 返回的工具调用（如果有）
            - response: AIMessage，原始 LangChain 响应对象
            - messages: List，追加了 LLM 响应后的完整消息列表（供后续调用）
        """
        from langchain_core.messages import SystemMessage, ToolMessage, AIMessage

        # 转换消息格式
        lc_messages = []
        if system_prompt:
            lc_messages.append(SystemMessage(content=system_prompt))

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                lc_messages.append(SystemMessage(content=content))
            elif role == "user":
                lc_messages.append(HumanMessage(content=content))
            elif role == "tool":
                lc_messages.append(ToolMessage(
                    content=content,
                    tool_call_id=msg.get("tool_call_id", ""),
                ))

        # LangChain: bind_tools 接受 list[dict] 格式
        bound_llm = self.client.bind_tools(tools, tool_choice="auto")

        try:
            response = await bound_llm.ainvoke(lc_messages)
        except Exception as e:
            logger.error(f"LLM function calling 调用失败: {e}")
            raise LLMClientError(f"LLM function calling 失败: {e}") from e

        # 提取文本内容
        text_content = self._extract_text_from_response(response)

        # 提取 tool_calls（兼容 LangChain 新旧两版 schema）
        tool_calls = []
        raw_tc = getattr(response, "tool_calls", None)
        if raw_tc:
            for tc in raw_tc:
                # 新版：tc = {"id":..., "name":..., "args":...}
                # 旧版：tc = {"id":..., "function": {"name":..., "arguments":...}}
                if "function" in tc and isinstance(tc["function"], dict):
                    name = tc["function"].get("name", "")
                    args = tc["function"].get("arguments", "{}")
                else:
                    name = tc.get("name", "")
                    args = tc.get("args", tc.get("arguments", "{}"))
                tool_calls.append({
                    "id": tc.get("id", ""),
                    "name": name,
                    "arguments": args,
                })

        # 追加 LLM 响应到消息列表
        lc_messages.append(response)

        return {
            "content": text_content,
            "tool_calls": tool_calls,
            "response": response,
            "messages": lc_messages,
        }

    def _extract_text_from_response(self, response) -> str:
        """从 LangChain AIMessage 响应中提取文本内容"""
        content = getattr(response, "content", None)
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    return item.get("text", "")
                if hasattr(item, "type") and item.type == "text":
                    return getattr(item, "text", "")
        return str(content)

    def _parse_json_to_schema(self, content: str, schema: Type[BaseModel]) -> BaseModel:
        """解析 JSON 字符串到 Pydantic Schema"""
        # 空内容或空白直接走 fallback
        if not content or not content.strip():
            logger.warning("LLM 返回空内容，使用 fallback schema")
            return self._create_fallback_schema(schema, "")
        try:
            # 尝试提取 JSON
            json_str = self._extract_json(content)
            data = json.loads(json_str)

            # 清理数据：处理常见格式问题
            data = self._clean_data_for_schema(data, schema)

            return schema(**data)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON 解析失败，尝试使用原始内容: {e}")
            # 如果 JSON 解析失败，返回一个包含内容的默认 schema
            return self._create_fallback_schema(schema, content)
        except Exception as e:
            logger.error(f"Schema 转换失败: {e}")
            raise LLMClientError(f"Schema 转换失败: {e}") from e

    def _clean_data_for_schema(self, data: dict, schema: Type[BaseModel]) -> dict:
        """清理数据以符合 Schema"""
        # 获取 schema 字段类型信息
        schema_fields = schema.model_fields

        cleaned = {}
        for key, value in data.items():
            # 如果字段存在
            if key in schema_fields:
                field_info = schema_fields[key]
                expected_type = str(field_info.annotation)

                # 处理列表类型字段
                if "List[" in expected_type:
                    if isinstance(value, list):
                        cleaned[key] = value
                    elif isinstance(value, str):
                        # 尝试解析字符串为列表
                        try:
                            cleaned[key] = json.loads(value)
                        except:
                            cleaned[key] = [value]
                    else:
                        cleaned[key] = []
                # 处理字符串字段
                elif "str" in expected_type or "Optional[str]" in expected_type:
                    if isinstance(value, str):
                        cleaned[key] = value
                    elif isinstance(value, list):
                        cleaned[key] = value[0] if value else ""
                    elif isinstance(value, (int, float)):
                        cleaned[key] = str(value)
                    else:
                        cleaned[key] = ""
                # 处理数字字段
                elif "int" in expected_type or "float" in expected_type:
                    if isinstance(value, (int, float)):
                        cleaned[key] = value
                    elif isinstance(value, str):
                        try:
                            cleaned[key] = int(float(value)) if "int" in expected_type else float(value)
                        except:
                            cleaned[key] = 0
                    else:
                        cleaned[key] = 0
                # 处理布尔字段
                elif "bool" in expected_type:
                    if isinstance(value, bool):
                        cleaned[key] = value
                    elif isinstance(value, str):
                        cleaned[key] = value.lower() in ("true", "1", "yes")
                    else:
                        cleaned[key] = bool(value)
                # 处理可选字段
                elif value is None:
                    cleaned[key] = None
                else:
                    cleaned[key] = value
            else:
                cleaned[key] = value

        return cleaned

    def _create_fallback_schema(self, schema: Type[BaseModel], content: str) -> BaseModel:
        """创建后备 schema 实例（尽量填充默认值）"""
        try:
            # 尝试用 content 参数构造
            try:
                return schema(content=content)
            except (TypeError, ValueError):
                pass
            # 扫描 required 字段，找有 default 的
            defaults = {}
            for name, field in schema.model_fields.items():
                if field.default is not None:
                    defaults[name] = field.default
                elif field.default_factory is not None:
                    defaults[name] = field.default_factory()
            return schema(**defaults)
        except Exception:
            # 最后兜底：创建只含 content 的简单字典
            raise LLMClientError(f"无法解析 LLM 输出且无法创建 fallback schema: {content[:100]}") from None

    def _extract_json(self, text: str) -> str:
        """从文本中提取 JSON"""
        import re
        # 尝试找到 ```json ... ``` 包裹的内容
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if json_match:
            return json_match.group(1).strip()

        # 尝试找到 { ... } 结构
        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            return json_match.group(0)

        return text.strip()

    def validate_config(self) -> bool:
        """验证 LLM 配置是否正确"""
        if self.provider == "mock":
            return True

        if not self.api_key:
            raise LLMConfigurationError(
                "LLM_API_KEY 未配置。请设置环境变量 LLM_API_KEY"
            )

        if not self.base_url and self.provider == "openai":
            logger.warning(
                "LLM_BASE_URL 未配置，将使用 OpenAI 默认地址"
            )

        return True


class MockLLMClient:
    """Mock LLM 客户端，用于本地开发测试"""

    async def ainvoke(self, messages) -> ChatGeneration:
        """模拟 LLM 调用"""
        from unittest.mock import MagicMock

        # 根据消息内容返回模拟响应
        last_message = messages[-1] if isinstance(messages[-1], str) else messages[-1][1]
        content = str(last_message)

        # 简单模拟 JSON 响应
        mock_response = MagicMock()
        mock_response.content = self._generate_mock_response(content)

        return mock_response

    def _generate_mock_response(self, prompt: str) -> str:
        """根据提示词生成模拟响应"""
        prompt_lower = prompt.lower()

        if "design_brief" in prompt_lower or "产品类型" in prompt_lower:
            return json.dumps({
                "product_type": "产品",
                "style": "现代",
                "scenario": "客厅",
                "materials": ["金属", "木质"],
                "keywords": ["简约", "实用"],
                "color_preference": "暖色",
                "design_notes": "简洁大方"
            })

        elif "target" in prompt_lower or "to_3d" in prompt_lower or "ppt" in prompt_lower:
            if "ppt" in prompt_lower:
                return json.dumps({
                    "target": "to_ppt",
                    "confidence": 0.95,
                    "reasoning": "用户明确提到生成PPT",
                    "needs_clarification": False
                })
            elif "3d" in prompt_lower:
                return json.dumps({
                    "target": "to_3d",
                    "confidence": 0.95,
                    "reasoning": "用户明确提到生成3D",
                    "needs_clarification": False
                })
            else:
                return json.dumps({
                    "target": "unknown",
                    "confidence": 0.1,
                    "reasoning": "无法识别目标",
                    "needs_clarification": True,
                    "clarification_question": "您想要生成什么？3D模型、产品图还是PPT？"
                })

        elif "plan" in prompt_lower or "steps" in prompt_lower:
            return json.dumps({
                "target": "to_ppt",
                "steps": ["generate_refined_image", "generate_3d_model", "generate_product_image", "generate_ppt"],
                "estimated_duration": "约5-10分钟"
            })

        elif "prompt" in prompt_lower or "positive" in prompt_lower:
            return json.dumps({
                "positive_prompt": "professional product photography, modern design, high quality, 4k",
                "negative_prompt": "blurry, low quality, distorted",
                "style_modifiers": ["modern", "minimalist"],
                "technical_params": {"resolution": "1024x768"},
                "reference_notes": "Based on design brief"
            })

        elif "ppt" in prompt_lower or "outline" in prompt_lower or "title" in prompt_lower:
            return json.dumps({
                "title": "产品介绍",
                "subtitle": "现代简约风格",
                "sections": [
                    {"title": "封面", "description": "产品主图", "key_points": ["标题", "副标题"]},
                    {"title": "设计理念", "description": "设计思路", "key_points": ["风格", "特点"]}
                ],
                "total_slides": 8,
                "color_theme": "现代简约"
            })

        elif "卖点" in prompt_lower or "selling" in prompt_lower:
            return json.dumps([
                {"title": "简约设计", "description": "简洁大方的外观设计"},
                {"title": "优质材质", "description": "精选优质材料，品质保证"},
                {"title": "实用性强", "description": "功能完善，使用便捷"}
            ])

        else:
            return json.dumps({
                "status": "success",
                "message": "Mock response"
            })


class LLMClientError(Exception):
    """LLM 客户端错误"""
    pass


# 全局 LLM 客户端实例（延迟初始化）
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """获取全局 LLM 客户端"""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


def init_llm_client(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    enable_thinking: bool = False,
) -> LLMClient:
    """初始化全局 LLM 客户端"""
    global _llm_client
    _llm_client = LLMClient(
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        enable_thinking=enable_thinking,
    )
    return _llm_client
