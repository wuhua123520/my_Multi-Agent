"""
MCP Server - 展板图生成服务

对应 PRD §8/§9 节点：
  展板图 | 多视角图[]、风格锚点 | 展板图[] | 图生图 workflow | 逐张精修、锁统一风格

端口：8006
工具：
  generate_display_board - 3D多视角截图 + 风格锚点 + 提示词 → 展板图（单张）

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.display_board_server
或: uvicorn app.mcp_server.display_board_server:app --host 127.0.0.1 --port 8006
"""
import logging
import json
from typing import List, Optional

from mcp.server.fastmcp import FastMCP

from app.providers.display_board_provider import get_display_board_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="DisplayBoard",
    instructions=(
        "展板图生成工具集，基于阿里云通义万相 wan2.7-image 模型。"
        "输入 3D 模型的多视角截图 + 风格锚点 + 提示词，生成保持风格统一的展板图。"
    ),
    host="127.0.0.1",
    port=8006,
)

_provider = None


def get_provider():
    global _provider
    if _provider is None:
        _provider = get_display_board_provider()
    return _provider


@mcp.tool(
    name="generate_display_board",
    description=(
        "根据 3D 模型的多视角截图和文字描述，生成一张展板图。"
        "展板图强调与主图风格统一、展板式布局、留白与构图。"
        "输入：3D 截图 URL 数组（多张视角）+ 提示词 + 可选风格锚点 URL。"
        "输出：单张展板图 URL。"
        "注意：服务端会自动取第一张截图作为风格锚点，保证多张调用时风格一致。"
    ),
)
async def generate_display_board(
    screenshot_urls: List[str],
    prompt: str,
    style_anchor_url: Optional[str] = None,
    size: str = "2K",
    negative_prompt: str = "",
) -> str:
    """
    3D 多视角截图 + 提示词 → 展板图

    Args:
        screenshot_urls: 3D 截图 URL 数组（至少 1 张，提供多视角）
        prompt: 展板图描述，例如"北欧风格落地灯产品展板，居中构图，大面积留白"
        style_anchor_url: 可选风格锚点 URL（一般由 DisplayBoardAgent 自动传多视角图第一张）
        size: 输出分辨率，默认 "2K"
        negative_prompt: 负面提示词

    Returns:
        JSON 字符串: {"success": true, "image_url": "...", "local_path": "..."}
    """
    if not screenshot_urls:
        return json.dumps({"success": False, "error": "screenshot_urls 不能为空"}, ensure_ascii=False)

    logger.info(
        f"[generate_display_board] screenshots={len(screenshot_urls)} "
        f"anchor={'yes' if style_anchor_url else 'auto'} prompt={prompt[:60]}..."
    )

    provider = get_provider()
    result = await provider.generate_display_board(
        screenshot_urls=screenshot_urls,
        prompt=prompt,
        style_anchor_url=style_anchor_url,
        size=size,
        negative_prompt=negative_prompt,
    )

    logger.info(f"[generate_display_board] success={result.get('success')}")
    return json.dumps(result, ensure_ascii=False)


def create_app():
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("Display Board MCP Server (wan2.7-image)")
    print("=" * 60)
    print("Tools:")
    print("  1. generate_display_board - 3D多视角截图 + 风格锚点 → 展板图")
    print("URL: http://127.0.0.1:8006/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
