"""MCP Server - Wan2.7 Image 产品图/海报图生成

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.wan27_server
或: uvicorn app.mcp_server.wan27_server:app --host 127.0.0.1 --port 8004

暴露工具：
- generate_product_image: 3D截图 + 提示词 → 产品图
- generate_poster: 3D截图 + 海报底图 + 提示词 → 海报图
"""
import logging
import json
from mcp.server.fastmcp import FastMCP

from app.providers.wan27_provider import get_wan27_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="Wan27Image",
    instructions=(
        "产品图/海报图生成工具集，基于阿里云通义万相 wan2.7-image 模型。\n"
        "支持根据3D模型截图 + 提示词生成产品白底图，"
        "以及 3D截图 + 海报背景 + 提示词生成营销海报图。"
    ),
    host="127.0.0.1",
    port=8004,
)

_wan27_provider = None


def get_provider():
    global _wan27_provider
    if _wan27_provider is None:
        _wan27_provider = get_wan27_provider()
    return _wan27_provider


@mcp.tool(
    name="generate_product_image",
    description=(
        "根据3D模型截图列表和文字描述生成电商产品图。"
        "适合将3D渲染图转为白底产品图，用于商品详情页、电商平台展示。"
        "输入：3D截图URL数组 + 产品描述提示词 + 可选分辨率(1K/2K)。"
        "输出：生成的产品图URL。"
        "注意：数组第一张作为主体参考，其余作为辅助视角，服务端会自动融合。"
    ),
)
async def generate_product_image(
    screenshot_urls: list[str],
    prompt: str,
    size: str = "2K",
    negative_prompt: str = "",
) -> str:
    """
    3D截图数组 + 提示词 → 产品图

    Args:
        screenshot_urls: 3D模型截图URL数组（至少1张，第一张作为主体参考）
        prompt: 产品图描述，例如"白底纯色背景，专业电商产品摄影，柔和灯光"
        size: 输出分辨率，默认"2K"，可选"1K"
        negative_prompt: 负面提示词，例如"模糊, 低质量, 变形"

    Returns:
        JSON 字符串: {"success": true, "image_url": "...", "local_path": "..."}
    """
    if not screenshot_urls:
        return json.dumps({"success": False, "error": "screenshot_urls 不能为空"}, ensure_ascii=False)

    primary = screenshot_urls[0]
    logger.info(f"[generate_product_image] screenshot[0]={primary[:60]}... total={len(screenshot_urls)}")
    logger.info(f"[generate_product_image] prompt={prompt[:80]}...")

    provider = get_provider()
    result = await provider.generate_product_image(
        screenshot_urls=screenshot_urls,
        prompt=prompt,
        size=size,
        negative_prompt=negative_prompt,
    )

    logger.info(f"[generate_product_image] success={result.get('success')}")
    return json.dumps(result, ensure_ascii=False)


@mcp.tool(
    name="generate_poster",
    description=(
        "根据3D模型截图数组和海报底图，合成一张精美的产品营销海报。"
        "适合电商大促海报、社交媒体宣传图、产品发布会主视觉等场景。"
        "输入：3D截图URL数组 + 海报背景底图URL + 合成描述提示词。"
        "输出：合成的海报图URL。"
        "注意：数组第一张作为主体参考，其余作为辅助视角，服务端会自动融合。"
    ),
)
async def generate_poster(
    screenshot_urls: list[str],
    poster_bg_url: str,
    prompt: str,
    size: str = "2K",
    negative_prompt: str = "",
) -> str:
    """
    3D截图数组 + 海报底图 + 提示词 → 海报图

    Args:
        screenshot_urls: 3D模型截图URL数组（至少1张，第一张作为主体）
        poster_bg_url: 海报背景底图URL
        prompt: 合成描述，例如"将产品融入海报场景，保留产品细节，专业设计风格"
        size: 输出分辨率，默认"2K"，可选"1K"
        negative_prompt: 负面提示词，例如"模糊, 低质量, 变形"

    Returns:
        JSON 字符串: {"success": true, "image_url": "...", "local_path": "..."}
    """
    if not screenshot_urls:
        return json.dumps({"success": False, "error": "screenshot_urls 不能为空"}, ensure_ascii=False)

    primary = screenshot_urls[0]
    logger.info(f"[generate_poster] screenshot[0]={primary[:60]}... total={len(screenshot_urls)}")
    logger.info(f"[generate_poster] poster_bg={poster_bg_url[:60]}...")
    logger.info(f"[generate_poster] prompt={prompt[:80]}...")

    provider = get_provider()
    result = await provider.generate_poster(
        screenshot_urls=screenshot_urls,
        poster_bg_url=poster_bg_url,
        prompt=prompt,
        size=size,
        negative_prompt=negative_prompt,
    )

    logger.info(f"[generate_poster] success={result.get('success')}")
    return json.dumps(result, ensure_ascii=False)


def create_app():
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("Wan2.7 Image MCP Server")
    print("=" * 60)
    print("Tools:")
    print("  1. generate_product_image - 3D截图 → 产品图")
    print("  2. generate_poster        - 3D截图+海报底图 → 海报图")
    print(f"URL: http://127.0.0.1:8004/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
