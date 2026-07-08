"""
MCP Server - 3D模型生成服务

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.model_3d_server
端口: 8003
"""
import logging
from mcp.server.fastmcp import FastMCP

from app.providers.model_3d_provider import get_model_3d_provider

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# 创建 FastMCP 实例
mcp = FastMCP(
    name="Model3D",
    instructions="3D模型生成工具集，根据图片生成3D模型。使用 Tripo-P1.0 模型。",
    host="127.0.0.1",
    port=8003
)


# ==================== 工具定义 ====================

_model_provider = None


def get_provider():
    global _model_provider
    if _model_provider is None:
        _model_provider = get_model_3d_provider()
    return _model_provider


@mcp.tool(
    name="text_to_3d",
    description="图片生成3D模型 - 根据输入的图片生成3D模型（GLB格式）。适合将产品图、效果图、设计图等转换为可交互的3D模型。"
)
async def text_to_3d(
    image_url: str,
    texture_quality: str = "standard"
) -> str:
    """
    根据图片生成3D模型

    Args:
        image_url: 输入图片URL（支持 PNG、JPG、WebP，最小 512x512）
        texture_quality: 纹理质量，可选 "standard" 或 "high"

    Returns:
        JSON 字符串，包含生成结果
    """
    import json
    logger.info(f"[text_to_3d] image_url={image_url[:50]}..., texture_quality={texture_quality}")

    provider = get_provider()
    result = await provider.generate_model(
        image_url=image_url,
        texture_quality=texture_quality
    )

    return json.dumps(result, ensure_ascii=False)


# ==================== 服务器入口 ====================

def create_app():
    """创建 ASGI app"""
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("3D Model MCP Server (Tripo-P1.0)")
    print("=" * 60)
    print("Tools: text_to_3d")
    print("URL: http://127.0.0.1:8003/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
