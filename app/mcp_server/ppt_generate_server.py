"""
MCP Server - PPT 生成服务

工具集：
  1. generate_ppt_html      - 根据需求文本 + 参考图生成 PPT HTML
  2. html_to_pptx           - 将 PPT HTML 转为 .pptx 文件

使用 FastMCP 框架，支持 HTTP 传输
运行方式: python -m app.mcp_server.ppt_generate_server
端口: 8005
"""
import json
import logging
from typing import List, Optional

from mcp.server.fastmcp import FastMCP

from app.providers.ppt_html_provider import get_ppt_html_provider
from app.providers.ppt_pptx_provider import get_ppt_pptx_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

mcp = FastMCP(
    name="PPTGenerator",
    instructions="PPT 生成工具集，使用 qwen3-vl-plus 多模态模型生成 HTML，再用 Playwright 全页截图 + python-pptx 转为 PPTX 文件。",
    host="127.0.0.1",
    port=8005,
)


@mcp.tool(
    name="generate_ppt_html",
    description=(
        "生成 PPT HTML - 根据用户需求和可选参考图，调用 qwen3-vl-plus 多模态模型 "
        "生成一份完整的产品介绍 PPT HTML。每张幻灯片尺寸 1920×1080，包含 "
        "封面/产品展示/核心卖点/规格参数/总结等页面。\n"
        "返回生成的 HTML 字符串，可直接传给 html_to_pptx 转为 .pptx 文件。"
    ),
)
async def generate_ppt_html(
    requirement: str,
    reference_images: Optional[List[dict]] = None,
    temperature: float = 0.7,
    max_tokens: int = 16384,
) -> str:
    """
    生成 PPT HTML。

    Args:
        requirement: 用户需求描述，如"为这款高端无线蓝牙耳机制作产品介绍PPT，突出音质、降噪、续航三大卖点"
        reference_images: 可选参考图列表，每项包含 url 或 path，以及 label 描述
        temperature: 采样温度（0-1），默认 0.7
        max_tokens: 最大生成长度，默认 16384

    Returns:
        JSON 字符串，包含:
        {
            "success": bool,
            "html": str,           # 生成的 HTML
            "local_path": str,     # HTML 本地保存路径
            "slide_count": int,    # 检测到的幻灯片数量
            "model": str,
            "elapsed_seconds": float,
            "error": str (失败时有)
        }
    """
    provider = get_ppt_html_provider()
    result = await provider.generate_html(
        requirement=requirement,
        reference_images=reference_images or [],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return json.dumps(result, ensure_ascii=False)


@mcp.tool(
    name="html_to_pptx",
    description=(
        "HTML 转 PPTX - 将 generate_ppt_html 生成的 PPT HTML 转为 .pptx 文件。"
        "内部使用 Playwright 对整页 HTML 做全页截图（full_page=True），"
        "再按 1920×1080 切出每张幻灯片，最后用 python-pptx 拼装成 PPTX 文件。"
    ),
)
async def html_to_pptx(
    html_content: str,
    filename: Optional[str] = None,
) -> str:
    """
    将 PPT HTML 转为 PPTX。

    Args:
        html_content: PPT HTML 字符串（由 generate_ppt_html 返回），
                     也可以是本地 HTML 文件路径（以 .html 结尾）
        filename: 输出文件名（不含扩展名），默认自动生成

    Returns:
        JSON 字符串，包含:
        {
            "success": bool,
            "pptx_path": str,     # 本地 .pptx 文件路径
            "pptx_url": str,      # 访问 URL
            "slide_count": int,   # 幻灯片数量
            "slide_images": [str], # 每张幻灯片图片路径
            "elapsed_seconds": float,
            "error": str (失败时有)
        }
    """
    provider = get_ppt_pptx_provider()
    result = await provider.convert(
        html_content=html_content,
        filename=filename,
    )
    return json.dumps(result, ensure_ascii=False)


def create_app():
    """创建 ASGI app（供 uvicorn 托管）"""
    return mcp.streamable_http_app()


if __name__ == "__main__":
    print("=" * 60)
    print("PPT Generate MCP Server (qwen3-vl-plus + html2image)")
    print("=" * 60)
    print("Tools: generate_ppt_html, html_to_pptx")
    print("URL: http://127.0.0.1:8005/mcp")
    print("=" * 60)
    mcp.run(transport="streamable-http")
