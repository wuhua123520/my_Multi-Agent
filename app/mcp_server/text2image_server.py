"""
MCP Server - 文生图 + 联网搜索服务

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.text2image_server
或: uvicorn app.mcp_server.text2image_server:app --host 127.0.0.1 --port 8001
"""
import logging
import json
from mcp.server.fastmcp import FastMCP

from app.providers.text2image_provider import get_text2image_provider
from app.providers.tavily_provider import get_search_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="ReferenceTools",
    instructions="参考图生成工具集，包含文生图和联网搜索功能。",
    host="127.0.0.1",
    port=8001
)

# Provider 延迟加载
_text2image_provider = None
_search_provider = None


def get_t2i_provider():
    global _text2image_provider
    if _text2image_provider is None:
        _text2image_provider = get_text2image_provider()
    return _text2image_provider


def get_search_prov():
    global _search_provider
    if _search_provider is None:
        _search_provider = get_search_provider()
    return _search_provider


@mcp.tool(
    name="text2image",
    description="文生图工具 - 根据文本描述生成图片。使用此工具可以快速生成高质量的参考图片，适合生成概念图、效果图、设计图等。"
)
async def text2image(
    prompt: str,
    size: str = "1280*1280",
    n: int = 1,
    negative_prompt: str = ""
) -> str:
    """
    调用文生图生成图片

    Args:
        prompt: 图像描述文本，详细描述你想要的图片内容、风格、氛围等
        size: 图片尺寸，可选 1024*1024, 1280*1280, 720*1280, 1280*720
        n: 生成数量，默认1
        negative_prompt: 负面提示词，指定不希望出现的内容

    Returns:
        JSON 字符串，包含生成结果
    """
    logger.info(f"[text2image] prompt={prompt[:50]}..., size={size}, n={n}")

    provider = get_t2i_provider()
    result = await provider.generate_image(
        prompt=prompt,
        size=size,
        n=n,
        negative_prompt=negative_prompt
    )

    return json.dumps(result, ensure_ascii=False)


@mcp.tool(
    name="web_search",
    description="联网搜索工具 - 在互联网上搜索相关的参考图片和资料。适合搜索真实案例、品牌参考、流行趋势、摄影师作品等实际存在的图片。"
)
async def web_search(
    query: str,
    num_results: int = 5
) -> str:
    """
    联网搜索图片

    Args:
        query: 搜索关键词
        num_results: 返回结果数量，默认5

    Returns:
        JSON 字符串，包含搜索结果
    """
    logger.info(f"[web_search] query={query}, num_results={num_results}")

    provider = get_search_prov()
    result = await provider.search(
        query=query,
        num_results=num_results,
        include_images=True
    )

    return json.dumps(result, ensure_ascii=False)


# ==================== 服务器入口 ====================

def create_app():
    """创建 ASGI app"""
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("Reference MCP Server")
    print("=" * 60)
    print("Tools: text2image, web_search")
    print("URL: http://127.0.0.1:8001/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
