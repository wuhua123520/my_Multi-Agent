"""
MCP 工具集成层 - 连接独立端口 MCP Server 与 LangChain Function Calling

职责：
1. 管理 MCP Client 连接生命周期（连接 → 获取工具 → 调用 → 关闭）
2. 将 MCP Tool Schema 转换为 LangChain function calling 格式
3. 提供 Agent 执行循环：将 tool_call 结果回传给 LLM 直到无工具调用
"""
import json
import logging
from typing import Dict, Any, List, Optional, AsyncIterator
from dataclasses import dataclass, field
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.types import Tool

logger = logging.getLogger(__name__)


@dataclass
class MCPToolFunc:
    """
    MCP 工具的 LangChain function calling 格式。

    等价于 LangChain 的 with_structured_output / bind_tools 需要的格式：
    {
        "type": "function",
        "function": {
            "name": "sketch_to_image",
            "description": "...",
            "parameters": { ... }  # JSON Schema
        }
    }
    """
    name: str
    description: str
    parameters: Dict[str, Any]
    # 原始 MCP Tool 引用，用于后续调用
    _mcp_tool: Optional[Tool] = field(default=None, repr=False)


# =============================================================================
# Schema 转换
# =============================================================================

def mcp_tool_to_function(mcp_tool: Tool) -> MCPToolFunc:
    """
    将 MCP Tool 转换为 LangChain function calling 格式。

    MCP Tool.inputSchema 本身就是标准 JSON Schema，可直接作为 parameters。
    LangChain/OpenAI 兼容格式：{"name": "...", "description": "...", "parameters": {...}}
    """
    name = mcp_tool.name
    description = mcp_tool.description or ""

    # inputSchema 已是 JSON Schema 格式，直接使用
    parameters = mcp_tool.inputSchema or {"type": "object", "properties": {}}

    return MCPToolFunc(
        name=name,
        description=description,
        parameters=parameters,
        _mcp_tool=mcp_tool,
    )


def mcp_tools_to_functions(mcp_tools: List[Tool]) -> List[MCPToolFunc]:
    """批量转换"""
    return [mcp_tool_to_function(t) for t in mcp_tools]


def mcp_func_to_bind_dict(func: MCPToolFunc) -> Dict[str, Any]:
    """
    将 MCPToolFunc 转为 LangChain bind_tools() 可直接使用的字典格式。

    LangChain ChatOpenAI.bind_tools() 接受两种格式：
    1. Pydantic BaseModel
    2. dict with {type, function: {name, description, parameters}}
    """
    return {
        "type": "function",
        "function": {
            "name": func.name,
            "description": func.description,
            "parameters": func.parameters,
        }
    }


# =============================================================================
# MCP Client 连接管理
# =============================================================================

class MCPClient:
    """
    MCP 独立端口 Client。

    封装 streamable_http_client + ClientSession 的连接生命周期。
    支持上下文管理器，自动 initialize 和 cleanup。

    使用示例：
        async with MCPClient("http://127.0.0.1:8002/mcp") as client:
            tools = await client.list_tools()
            result = await client.call_tool("sketch_to_image", {"prompt": "...", "size": "768*768"})
    """

    def __init__(self, server_url: str, timeout: float = 60.0):
        self.server_url = server_url
        self.timeout = timeout
        self._session: Optional[ClientSession] = None
        self._read = None
        self._write = None
        self._streams = None
        self._streams_cm = None

    async def list_tools(self) -> List[Tool]:
        """连接并获取所有工具定义"""
        await self._ensure_connected()
        response = await self._session.list_tools()
        return list(response.tools)

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """
        调用 MCP 工具。

        Args:
            tool_name: 工具名（来自 MCP Server 的 @mcp.tool(name="...")）
            arguments: 参数字典

        Returns:
            工具返回内容（已解析 JSON 或原始文本）
        """
        await self._ensure_connected()
        result = await self._session.call_tool(tool_name, arguments)

        if not result.content:
            return {"success": False, "error": "Empty response from MCP tool"}

        # MCP 返回 content[].text，通常是 JSON 字符串
        first = result.content[0]
        text = first.text if hasattr(first, "text") else str(first)

        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return {"success": True, "raw_result": text}

    async def _ensure_connected(self) -> None:
        """延迟连接：streamablehttp_client 通道必须与 session 生命周期一致"""
        if self._session is None:
            # 进入 streamablehttp_client 后立即初始化 session；
            # 通道在 async with 块内有效；session 与通道同生命周期。
            cm = streamablehttp_client(self.server_url)
            self._streams_cm = cm
            self._streams = await cm.__aenter__()
            read, write, _ = self._streams
            self._read = read
            self._write = write
            self._session = ClientSession(read, write)
            await self._session.__aenter__()
            await self._session.initialize()

    async def close(self) -> None:
        """手动关闭连接：先关 session，再关 streamable_http（顺序不可反）"""
        if self._session is not None:
            try:
                await self._session.__aexit__(None, None, None)
            except Exception as e:
                logger.warning(f"关闭 MCP session 失败: {e}")
            self._session = None
        if self._streams_cm is not None:
            try:
                await self._streams_cm.__aexit__(None, None, None)
            except Exception as e:
                logger.warning(f"关闭 MCP streams 失败: {e}")
            self._streams_cm = None
            self._streams = None

    async def __aenter__(self):
        await self._ensure_connected()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()


# =============================================================================
# Agent 执行循环
# =============================================================================

async def run_agent_loop(
    llm,
    messages: List[Dict[str, Any]],
    mcp_client: MCPClient,
    mcp_tools: List[Tool],
    system_prompt: Optional[str] = None,
    max_loops: int = 5,
) -> Dict[str, Any]:
    """
    Agent 执行循环：将 LLM tool_call 结果回传，直到 LLM 不再调用工具。

    这是 Function Calling 智能体的核心循环（之前靠正则解析 JSON，现在靠协议保证）。

    流程：
        1. LLM 返回 tool_call（结构化） → 2. 执行 MCP 工具 → 3. 结果回传 LLM
        → 重复直到无 tool_call → 返回最终回复

    Args:
        llm: LangChain 可调用的 LLM 实例（client.client，即 ChatOpenAI 等）
        messages: 消息历史（含 role/content，tool 调用结果需追加）
        mcp_client: MCP Client 实例
        mcp_tools: MCP 工具列表（用于 bind_tools）
        system_prompt: 系统提示词
        max_loops: 最大工具调用轮数（防止无限循环）

    Returns:
        最终 LLM 响应（dict，含 content）
    """
    # 转换为 LangChain function format
    functions = [mcp_func_to_bind_dict(mcp_tool_to_function(t)) for t in mcp_tools]

    # 追加系统消息
    if system_prompt:
        from langchain_core.messages import SystemMessage
        messages = [{"type": "system", "data": {"content": system_prompt}}] + messages

    # 转为 LangChain 消息格式
    lc_messages = _dicts_to_lc_messages(messages)

    loop_count = 0
    while loop_count < max_loops:
        loop_count += 1

        # 带 tools 调用 LLM
        response = await llm.ainvoke(lc_messages, tools=functions)

        # 提取文本回复
        text_content = _extract_text(response)
        lc_messages.append(response)  # 保留完整响应（含 tool_call）

        # 检查是否有 tool_call
        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            # 无工具调用，结束循环
            return {"content": text_content, "messages": lc_messages}

        # 执行所有工具调用
        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            raw_args = tc["function"]["arguments"]
            # arguments 可能是 str（JSON）或 dict
            if isinstance(raw_args, str):
                args = json.loads(raw_args)
            else:
                args = raw_args

            logger.info(f"[agent_loop] 调用 MCP 工具: {tool_name}, 参数: {str(args)[:200]}")

            try:
                tool_result = await mcp_client.call_tool(tool_name, args)
            except Exception as e:
                logger.error(f"[agent_loop] MCP 调用失败: {tool_name} - {e}")
                tool_result = {"success": False, "error": str(e)}

            # 将工具结果追加到消息历史（自动包含 tool_call_id 关联）
            from langchain_core.messages import ToolMessage
            tool_msg = ToolMessage(
                content=json.dumps(tool_result, ensure_ascii=False),
                tool_call_id=tc["id"],
            )
            lc_messages.append(tool_msg)

    logger.warning(f"[agent_loop] 达到最大循环次数 {max_loops}")
    return {"content": text_content, "messages": lc_messages, "truncated": True}


def _dicts_to_lc_messages(messages: List[Dict[str, Any]]):
    """将普通 dict 消息列表转为 LangChain 消息对象"""
    from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage, AIMessage

    result = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            result.append(SystemMessage(content=content))
        elif role == "user":
            result.append(HumanMessage(content=content))
        elif role == "assistant":
            result.append(AIMessage(content=content))
        elif role == "tool":
            result.append(ToolMessage(content=content, tool_call_id=msg.get("tool_call_id", "")))
        elif role == "assistant_with_tools":
            # assistant 消息包含 tool_calls，由调用方直接追加
            pass
    return result


def _extract_text(response) -> str:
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


# =============================================================================
# 预配置的 MCP Server URL 常量
# =============================================================================

MCP_SERVER_URLS = {
    "sketch_to_image": "http://127.0.0.1:8002/mcp",
    "text2image":       "http://127.0.0.1:8001/mcp",
    "model_3d":         "http://127.0.0.1:8003/mcp",
    "ppt":             "http://127.0.0.1:8005/mcp",
    "display_board":   "http://127.0.0.1:8006/mcp",
    "product_image":   "http://127.0.0.1:8007/mcp",
}


async def get_mcp_client(server_key: str) -> MCPClient:
    """根据 server key 获取 MCP Client"""
    url = MCP_SERVER_URLS.get(server_key)
    if not url:
        raise ValueError(f"Unknown MCP server key: {server_key}")
    return MCPClient(url)


async def get_mcp_tools(server_key: str) -> List[Tool]:
    """获取指定 MCP Server 的所有工具定义"""
    async with await get_mcp_client(server_key) as client:
        return await client.list_tools()
