"""
MCP Server - 产品图生成服务

对应 PRD §8/§9 节点：
  产品图 | 多视角图[]、风格锚点 | 产品图[] | 图生图 workflow | 电商级产品图

端口：8007
工具：
  generate_product_image - 3D多视角截图 + 风格锚点 + 提示词 → 产品图（单张）

与 display_board_server 严格分离（提示词工程、参数、Provider 互不污染）。

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.product_image_server
或: uvicorn app.mcp_server.product_image_server:app --host 127.0.0.1 --port 8007
"""
import logging
import json
from typing import List, Optional

from mcp.server.fastmcp import FastMCP

from app.providers.product_image_provider import get_product_image_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="ProductImage",
    instructions=(
        "产品图生成工具集，基于阿里云通义万相 wan2.7-image 模型。"
        "输入 3D 模型的多视角截图 + 风格锚点 + 提示词，生成电商级产品图（白底/光影/居中）。"
    ),
    host="127.0.0.1",
    port=8007,
)

_provider = None


def get_provider():
    global _provider
    if _provider is None:
        _provider = get_product_image_provider()
    return _provider


@mcp.tool(
    name="generate_product_image",
    description=(
        "根据 3D 模型的多视角截图和文字描述，生成一张电商级产品图。"
        "产品图强调纯色背景、专业摄影、柔和灯光、主体居中。"
        "输入：3D 截图 URL 数组（多张视角）+ 提示词 + 可选风格锚点 URL。"
        "输出：单张产品图 URL。"
        "注意：服务端会自动取第一张截图作为风格锚点，保证与展板图共享同一视觉体系。"
    ),
)
async def generate_product_image(
    screenshot_urls: List[str],
    prompt: str,
    style_anchor_url: Optional[str] = None,
    size: str = "2K",
    negative_prompt: str = "",
) -> str:
    """
    3D 多视角截图 + 提示词 → 产品图

    Args:
        screenshot_urls: 3D 截图 URL 数组（至少 1 张，提供多视角）
        prompt: 产品图描述，例如"白底纯色背景，专业电商产品摄影，柔和灯光，主体居中"
        style_anchor_url: 可选风格锚点 URL（一般由 ProductImageAgent 自动传多视角图第一张）
        size: 输出分辨率，默认 "2K"
        negative_prompt: 负面提示词

    Returns:
        JSON 字符串: {"success": true, "image_url": "...", "local_path": "..."}
    """
    if not screenshot_urls:
        return json.dumps({"success": False, "error": "screenshot_urls 不能为空"}, ensure_ascii=False)

    logger.info(
        f"[generate_product_image] screenshots={len(screenshot_urls)} "
        f"anchor={'yes' if style_anchor_url else 'auto'} prompt={prompt[:60]}..."
    )

    provider = get_provider()
    result = await provider.generate_product_image(
        screenshot_urls=screenshot_urls,
        prompt=prompt,
        style_anchor_url=style_anchor_url,
        size=size,
        negative_prompt=negative_prompt,
    )

    logger.info(f"[generate_product_image] success={result.get('success')}")
    return json.dumps(result, ensure_ascii=False)


def create_app():
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("Product Image MCP Server (wan2.7-image)")
    print("=" * 60)
    print("Tools:")
    print("  1. generate_product_image - 3D多视角截图 + 风格锚点 → 产品图")
    print("URL: http://127.0.0.1:8007/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
