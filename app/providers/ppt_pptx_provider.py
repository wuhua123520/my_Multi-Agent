"""
PPT 转 PPTX Provider - Playwright + Pillow + python-pptx

tool: html_to_pptx
  输入：PPT HTML 字符串（或本地 HTML 文件路径）
  输出：.pptx 文件路径

依赖：
  - Playwright（Edge headless 全页截图，避免 html2image 的视口限制）
  - Pillow（图片裁剪）
  - python-pptx（PPT 拼装）

Windows: 用 Playwright 的 Edge channel（已安装）
Linux:   Playwright 的 Chromium headless
"""
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from app.core.config import settings

logger = logging.getLogger(__name__)

# 每张幻灯片尺寸
SLIDE_W, SLIDE_H = 1920, 1080

# 输出目录
OUTPUT_DIR = Path(settings.STORAGE_LOCAL_PATH) / "ppt_pptx"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 浏览器路径（用于 Playwright channel 或 html2image 备用）
if sys.platform == "win32":
    DEFAULT_BROWSER = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
else:
    DEFAULT_BROWSER = os.environ.get("HTML2IMAGE_BROWSER", "chromium-browser")

# Playwright launch_kwargs（延迟使用）
_PW_LAUNCH_KWARGS: Dict[str, Any] = {
    "headless": True,
    "args": ["--disable-gpu", "--no-sandbox"],
}
# Windows 优先用 Edge channel（与用户本机 Edge 同一内核）
if sys.platform == "win32":
    _PW_LAUNCH_KWARGS["channel"] = "msedge"


def _screenshot_and_slice(html_content: str, output_dir: Path) -> List[Image.Image]:
    """
    用 Playwright 全页截图（full_page=True），再用 Pillow 按 1080px 步长切出每张幻灯片。

    Args:
        html_content: HTML 字符串
        output_dir: 截图输出目录

    Returns:
        切好的 PIL Image 列表
    """
    html_path = output_dir / "slides.html"
    html_path.write_text(html_content, encoding="utf-8")
    file_url = html_path.resolve().as_uri()

    from playwright.sync_api import sync_playwright

    logger.info("[playwright] 启动浏览器 ...")
    t0 = time.time()
    slides: List[Image.Image] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(**_PW_LAUNCH_KWARGS)
        try:
            page = browser.new_page(viewport={"width": SLIDE_W, "height": SLIDE_H})
            page.goto(file_url, wait_until="networkidle", timeout=60000)
            page.wait_for_selector(".slide", timeout=15000)

            full_png = output_dir / "slides_full.png"
            page.screenshot(path=str(full_png), full_page=True)
            logger.info(f"[playwright] 截图完成，耗时 {time.time() - t0:.1f}s")

            full_img = Image.open(full_png).convert("RGB")
            page_w, page_h = full_img.size
            logger.info(f"[playwright] 全页图尺寸: {page_w}x{page_h}")

            for y in range(0, page_h, SLIDE_H):
                box = (0, y, SLIDE_W, min(y + SLIDE_H, page_h))
                crop = full_img.crop(box)
                if crop.size != (SLIDE_W, SLIDE_H):
                    canvas = Image.new("RGB", (SLIDE_W, SLIDE_H), (255, 255, 255))
                    canvas.paste(crop, (0, 0))
                    crop = canvas
                idx = y // SLIDE_H + 1
                crop.save(output_dir / f"slide_{idx:02d}.png")
                slides.append(crop)
                logger.info(f"[playwright] 第 {idx} 张 slide 已切出: {crop.size}")

            logger.info(f"[playwright] 切图完成，共 {len(slides)} 张")
        finally:
            browser.close()

    return slides


def _assemble_pptx(slide_images: List[Image.Image], output_path: Path) -> None:
    """将图片列表写入 PPTX 文件。"""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 用同一个文件不断覆盖写入（避免每张都写磁盘）
    tmp_path = OUTPUT_DIR / "_tmp_slide.png"
    for img in slide_images:
        img.save(tmp_path)
        sl = prs.slides.add_slide(blank)
        sl.shapes.add_picture(
            str(tmp_path),
            left=0,
            top=0,
            width=prs.slide_width,
            height=prs.slide_height,
        )

    prs.save(str(output_path))
    logger.info(f"[python-pptx] 已保存: {output_path} ({len(slide_images)} 张幻灯片)")


class PPTPptxProvider:
    """将 HTML 转为 PPTX 文件。"""

    def __init__(self, browser_executable: Optional[str] = None):
        self.browser_executable = (
            browser_executable
            or DEFAULT_BROWSER
        )

    async def convert(
        self,
        html_content: str,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        将 HTML 转为 PPTX。

        Args:
            html_content: PPT HTML 字符串（由 generate_ppt_html 返回），
                         也可以是本地 HTML 文件路径（以 .html 结尾）
            filename: 输出文件名（不含扩展名），默认自动生成

        Returns:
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
        # 如果传入的是文件路径，读取内容
        if html_content.endswith(".html") and "\n" not in html_content:
            p = Path(html_content)
            if p.exists():
                html_content = p.read_text(encoding="utf-8")
                logger.info(f"[PPTPptx] 从文件读取 HTML: {p}")

        pptx_id = filename or f"ppt_{uuid.uuid4().hex[:8]}"
        batch_dir = OUTPUT_DIR / pptx_id
        batch_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"[PPTPptx] 开始转换，输出目录: {batch_dir}")
        t0 = time.time()

        try:
            slides = await __import__("asyncio").to_thread(
                _screenshot_and_slice, html_content, batch_dir
            )
            if not slides:
                return {
                    "success": False,
                    "pptx_path": "",
                    "pptx_url": "",
                    "slide_count": 0,
                    "slide_images": [],
                    "error": "未检测到任何幻灯片，HTML 可能不包含 <section class='slide'> 元素",
                }

            pptx_path = OUTPUT_DIR / f"{pptx_id}.pptx"
            await __import__("asyncio").to_thread(
                _assemble_pptx, slides, pptx_path
            )

            elapsed = time.time() - t0

            # 构建访问 URL
            relative_path = pptx_path.relative_to(Path.cwd()) if pptx_path.is_relative_to(Path.cwd()) else pptx_path
            pptx_url = f"{settings.STORAGE_BASE_URL}/{relative_path}"

            slide_image_paths = [str(batch_dir / f"slide_{i:02d}.png") for i in range(1, len(slides) + 1)]

            logger.info(
                f"[PPTPptx] 完成: {len(slides)} 张幻灯片, {elapsed:.1f}s -> {pptx_path}"
            )

            return {
                "success": True,
                "pptx_path": str(pptx_path),
                "pptx_url": pptx_url,
                "slide_count": len(slides),
                "slide_images": slide_image_paths,
                "elapsed_seconds": round(elapsed, 1),
            }

        except Exception as e:
            logger.error(f"[PPTPptx] 失败: {e}")
            return {
                "success": False,
                "pptx_path": "",
                "pptx_url": "",
                "slide_count": 0,
                "slide_images": [],
                "error": str(e),
            }


# 全局实例
_ppt_pptx_provider: Optional[PPTPptxProvider] = None


def get_ppt_pptx_provider() -> PPTPptxProvider:
    global _ppt_pptx_provider
    if _ppt_pptx_provider is None:
        _ppt_pptx_provider = PPTPptxProvider()
    return _ppt_pptx_provider


def init_ppt_pptx_provider() -> PPTPptxProvider:
    global _ppt_pptx_provider
    _ppt_pptx_provider = PPTPptxProvider()
    return _ppt_pptx_provider
