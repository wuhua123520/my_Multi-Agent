"""
MCP Server - 草图+提示词生成精细图

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.sketch_to_image_server
或: uvicorn app.mcp_server.sketch_to_image_server:app --host 127.0.0.1 --port 8002
"""
import logging
from mcp.server.fastmcp import FastMCP

from app.providers.sketch_to_image_provider import get_sketch_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="SketchToImage",
    instructions="草图生成精细图工具集，根据用户提供的草图和提示词生成精细的图片。",
    host="127.0.0.1",
    port=8002
)

_sketch_provider = None


def get_provider():
    global _sketch_provider
    if _sketch_provider is None:
        _sketch_provider = get_sketch_provider()
    return _sketch_provider


@mcp.tool(
    name="sketch_to_image",
    description="草图生成精细图 - 根据草图和提示词生成精细的图片。适合基于用户手绘草图、产品草图、建筑草图等生成完整效果图。"
)
async def sketch_to_image(
    sketch: str,
    prompt: str,
    size: str = "1024*1024"
) -> str:
    """
    草图+提示词生成精细图

    Args:
        sketch: 草图图片路径或base64编码
        prompt: 提示词，详细描述想要生成的图片内容、风格、细节等
        size: 图片尺寸，可选 1024*1024, 720*1280, 1280*720 等

    Returns:
        JSON 字符串，包含生成结果
    """
    import json
    logger.info(f"[sketch_to_image] prompt={prompt[:50]}..., size={size}")

    provider = get_provider()
    result = await provider.sketch_to_image(
        sketch=sketch,
        prompt=prompt,
        size=size
    )

    return json.dumps(result, ensure_ascii=False)


def create_app():
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("Sketch to Image MCP Server")
    print("=" * 60)
    print("Tools: sketch_to_image")
    print("URL: http://127.0.0.1:8002/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
