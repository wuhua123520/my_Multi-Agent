"""
PPT HTML 生成 Provider - qwen3-vl-plus 多模态生成 PPT HTML

tool: generate_ppt_html
  输入：用户需求文本 + 可选参考图（base64 / url）
  输出：一份完整的 HTML（整份 PPT，含所有幻灯片）

API: OpenAI 兼容端点（DashScope compatible-mode）
模型: qwen3-vl-plus
"""
import base64
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI

from app.core.config import settings

logger = logging.getLogger(__name__)

LLM_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen3-vl-plus"

OUTPUT_DIR = Path(settings.STORAGE_LOCAL_PATH) / "ppt_html"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SLIDE_W, SLIDE_H = 1920, 1080

# 强制注入的 CSS 兜底：确保即使 LLM 的样式不够好，PPT 也有基本的设计感
INJECTED_CSS = """
<style>
  html, body { margin: 0; padding: 0; background: #1a237e; }
  body { height: auto !important; overflow: visible !important; }
  .slide {
    position: relative;
    width: 1920px;
    height: 1080px;
    box-sizing: border-box;
    overflow: hidden;
    page-break-after: avoid;
  }
  .slide * {
    font-family: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif !important;
    box-sizing: border-box;
  }
  /* 封面/深色背景页 */
  .slide.dark {
    background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #1565c0 100%) !important;
    color: #fff !important;
  }
  .slide.dark * { color: #fff !important; }
  /* 白色背景页 */
  .slide.light {
    background: #fff !important;
    color: #1a1a1a !important;
  }
  /* 灰色背景页 */
  .slide.gray {
    background: linear-gradient(160deg, #f8f9fa 0%, #e8eaf6 100%) !important;
    color: #1a1a1a !important;
  }
  /* 强制标题层级 */
  .slide h1 {
    font-size: clamp(56px, 6vw, 120px) !important;
    font-weight: 800 !important;
    margin: 0 0 20px 0 !important;
    line-height: 1.05 !important;
  }
  .slide h2 {
    font-size: clamp(36px, 4vw, 72px) !important;
    font-weight: 700 !important;
    margin: 0 0 20px 0 !important;
    line-height: 1.1 !important;
  }
  .slide h3 {
    font-size: clamp(24px, 2.5vw, 48px) !important;
    font-weight: 600 !important;
    margin: 0 0 12px 0 !important;
  }
  .slide p {
    font-size: clamp(20px, 2vw, 32px) !important;
    margin: 0 0 12px 0 !important;
    line-height: 1.6 !important;
  }
  .slide li {
    font-size: clamp(18px, 2vw, 28px) !important;
    margin-bottom: 8px !important;
    line-height: 1.5 !important;
  }
  /* 卡片样式 */
  .card, .feature-card {
    background: rgba(255,255,255,0.95) !important;
    border-radius: 24px !important;
    box-shadow: 0 8px 40px rgba(0,0,0,0.15) !important;
    padding: 32px 28px !important;
  }
  .slide.dark .card, .slide.dark .feature-card {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    color: #fff !important;
  }
  /* 关键数字 */
  .stat, .big-number {
    font-size: clamp(48px, 5vw, 96px) !important;
    font-weight: 800 !important;
    color: #fbbc04 !important;
    line-height: 1 !important;
  }
  /* 标签 */
  .tag, .badge {
    display: inline-block;
    padding: 8px 20px;
    background: rgba(26,115,232,0.15);
    border: 1px solid rgba(26,115,232,0.3);
    border-radius: 100px;
    font-size: 18px !important;
    color: #93c5fd;
    font-weight: 500 !important;
  }
  /* 渐变色带 */
  .color-bar {
    height: 6px;
    background: linear-gradient(90deg, #1a73e8, #fbbc04, #ea4335) !important;
    width: 100%;
  }
  /* 装饰大圆 */
  .deco-circle {
    position: absolute;
    border-radius: 50%;
    pointer-events: none;
  }
</style>
"""

SYSTEM_PROMPT = """\
你是一个顶级产品发布会 PPT 设计师（苹果/小米 Keynote 级别），请根据用户需求生成高质感的产品介绍 PPT HTML。

## 文字语言要求（极其重要）
- **所有文字内容必须使用中文**，包括标题、副标题、正文、标签、参数名、参数值、按钮文字等
- 禁止出现任何英文单词或短语（产品型号除外，如"骁龙8 Gen3"这种技术名词允许）

## 核心原则
- 每张幻灯片必须精致、有层次、有视觉焦点，绝不是"白底+几行文字"的纯文档风格
- 善用渐变背景、卡片、色块、装饰元素、大字号数字来提升视觉冲击

## 输出规范（严格遵守）
1. 只返回 HTML 代码，不要任何 Markdown 标记（不要 ``` html，不要 ```）；
2. 页面仅包含一个 <html>，所有幻灯片放在一个 <body> 里；
3. 每张幻灯片用 <section class="slide"> 表示，高度 1080px，宽度 1920px；
4. 所有幻灯片必须设置 position:relative，形成纵向滚动列表；
5. 幻灯片数量 6-8 张，顺序：封面 → 产品展示（含产品图） → 核心卖点1 → 核心卖点2 → 规格参数 → 总结；
6. 不要引入外部 CSS/JS 文件，所有样式内联在 <style> 里；
7. **必须在产品展示页嵌入产品图**：用占位符 `<img src="__PRODUCT_IMG_1__" alt="产品外观图" />`
   表示，每张参考图对应一个占位符（编号从 1 开始）；占位符会在生成后自动替换为真实 base64 图片；

## 字体
font-family: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;

## 背景与配色方案（每页必须不同，选其一）
### A. 深蓝渐变（封面/卖点页）
background: linear-gradient(135deg, #1a237e 0%, #0d47a1 50%, #1565c0 100%);
section 标签加 class="slide dark"

### B. 纯白（产品展示/参数页）
background: #ffffff;
section 标签加 class="slide light"

### C. 浅灰渐变（规格页）
background: linear-gradient(160deg, #f8f9fa 0%, #e8eaf6 100%);
section 标签加 class="slide gray"

## 布局规范
- 内容区域距边缘至少 80px，建议 100-120px
- 封面标题字号 96-120px，白色，居中或左侧大文字
- 内页标题 48-72px
- 正文 24-32px
- 关键数字用 72-96px，颜色用 #fbbc04（亮黄）
- 卡片要有圆角（border-radius: 20-28px）和阴影（box-shadow）

## 必须有的视觉元素
1. 每张 slide 顶部或底部有一条彩色渐变色带（color-bar）
2. 封面页有大尺寸装饰圆形（直径 400-700px，半透明白色或主色）
3. 核心卖点页用卡片网格（2-3列），每张卡片：图标区+大数字+标题+描述
4. 卡片背景白色/半透明白，圆角 24px，柔和阴影
5. 参数页用两列表格，左列参数名（蓝色背景），右列参数值

## 示例代码结构参考

封面页（深蓝渐变 + 大装饰圆）：
```html
<section class="slide dark">
  <div class="color-bar"></div>
  <div class="deco-circle" style="width:700px;height:700px;top:-200px;right:-100px;background:radial-gradient(circle,rgba(255,255,255,0.15),transparent);"></div>
  <div style="padding:100px 120px;position:relative;">
    <h1 style="font-size:120px;font-weight:800;color:#fff;">产品名称</h1>
    <p style="font-size:36px;color:rgba(255,255,255,0.8);">副标题</p>
    <div style="width:80px;height:6px;background:#fbbc04;margin:32px 0;"></div>
    <p style="font-size:24px;color:rgba(255,255,255,0.6);">标语</p>
  </div>
</section>
```

卖点卡片页（2-3列卡片网格）：
```html
<section class="slide dark">
  <div class="color-bar"></div>
  <div style="padding:80px 120px;">
    <h2 style="color:#fff;">核心亮点</h2>
    <div style="display:flex;gap:32px;margin-top:48px;">
      <div class="card" style="flex:1;">
        <p class="stat">3.4<span style="font-size:36px;">GHz</span></p>
        <h3>处理器性能</h3>
        <p>最新旗舰芯片</p>
      </div>
      <div class="card" style="flex:1;">
        <p class="stat">200<span style="font-size:36px;">MP</span></p>
        <h3>超清摄影</h3>
        <p>专业影像系统</p>
      </div>
      <div class="card" style="flex:1;">
        <p class="stat">5500<span style="font-size:36px;">mAh</span></p>
        <h3>持久续航</h3>
        <p>超长使用时间</p>
      </div>
    </div>
  </div>
</section>
```

参数表格页（白色背景，两列对比）：
```html
<section class="slide light">
  <div class="color-bar"></div>
  <div style="padding:80px 120px;">
    <h2 style="color:#1a1a1a;">规格参数</h2>
    <div style="margin-top:48px;">
      <div style="display:flex;background:#e3f2fd;border-radius:16px;margin-bottom:12px;overflow:hidden;">
        <div style="width:400px;padding:24px 36px;font-size:24px;font-weight:600;color:#1a73e8;">处理器</div>
        <div style="flex:1;padding:24px 36px;font-size:24px;">骁龙8 Gen3</div>
      </div>
      <div style="display:flex;background:#f5f5f5;border-radius:16px;margin-bottom:12px;overflow:hidden;">
        <div style="width:400px;padding:24px 36px;font-size:24px;font-weight:600;color:#1a73e8;">内存</div>
        <div style="flex:1;padding:24px 36px;font-size:24px;">16GB LPDDR5X</div>
      </div>
    </div>
  </div>
</section>
```

请严格按照以上结构和风格生成，不要生成纯文字、无装饰的简陋页面。
"""


def _normalize_html(content: str) -> str:
    """
    规范化 HTML：将 LLM 生成的 HTML 包装成完整文档，并追加强制兜底 CSS。

    策略：
    1. 提取 body 内部内容（去掉 Qwen 自带的 body/head/html 标签）
    2. 保留 LLM 的 <style> 块（不去除！这是用户想要的设计）
    3. 用全新的 <head> 包裹：先放 LLM 的样式，再追加我们的强制兜底 CSS
       （兜底 CSS 用 !important 覆盖 LLM 的不足）
    4. 用干净的 <body> 包裹 slide 内容
    """
    # 提取 body 内容
    body_match = re.search(r"<body[^>]*>(.*?)</body>", content, re.DOTALL | re.I)
    if body_match:
        body_inner = body_match.group(1)
    else:
        body_inner = content

    # 提取 LLM 的 <style> 内容（保留设计，不剥离）
    style_blocks = re.findall(r"<style[^>]*>(.*?)</style>", body_inner, re.DOTALL | re.I)
    llm_styles = "\n".join(style_blocks)

    # 删除残留标签
    for tag in (
        "</?body[^>]*>", "</?head[^>]*>", "</?html[^>]*>",
        "<!DOCTYPE[^>]*>", "<style[^>]*>.*?</style>",
    ):
        body_inner = re.sub(tag, "", body_inner, flags=re.I)
    body_inner = body_inner.strip()

    # 构建完整 HTML：LLM 样式在前（优先级低），兜底 CSS 在后（!important 兜底）
    new_html = (
        "<!DOCTYPE html><html><head>"
        "<meta charset='utf-8'>"
        "<style>\n"
        + llm_styles + "\n"
        + INJECTED_CSS
        + "\n</style></head><body>\n"
        + body_inner
        + "\n</body></html>"
    )
    return new_html


def _replace_image_placeholders(html: str, product_images: List[Dict[str, Any]]) -> str:
    """
    将 HTML 中的占位符 __PRODUCT_IMG_N__ 替换为真实的 base64 图片。

    LLM 生成的 HTML 包含 <img src="__PRODUCT_IMG_1__" alt="产品外观图" />
    此函数将其替换为真正的 <img src="data:image/png;base64,..." />。
    """
    if not product_images:
        return html

    replacements = {}
    for idx, img in enumerate(product_images, 1):
        b64 = img.get("b64", "")
        mime = img.get("mime", "image/png")
        if b64:
            replacements[f"__PRODUCT_IMG_{idx}__"] = f"data:{mime};base64,{b64}"

    for placeholder, real_src in replacements.items():
        # 替换 src 属性值
        html = re.sub(
            rf'src="{re.escape(placeholder)}"',
            f'src="{real_src}"',
            html,
        )

    return html


class PPTHtmlProvider:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.effective_api_key
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is required")
        self.client = OpenAI(api_key=self.api_key, base_url=LLM_BASE_URL)

    def _build_messages(
        self,
        requirement: str,
        reference_images: Optional[List[Dict[str, str]]] = None,
    ) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        构建 LLM 消息，同时返回 product_images_base64（用于后续注入 HTML）。

        Returns:
            (messages, product_images_base64)
            - messages: 可发给 qwen3-vl-plus 的消息列表
            - product_images_base64: [{"b64": str, "label": str, "mime": str}, ...]
        """
        user_content: List[Any] = [{"type": "text", "text": f"用户需求：{requirement}"}]
        product_images_base64: List[Dict[str, Any]] = []

        if reference_images:
            user_content.append({"type": "text", "text": "以下是参考图："})
            for idx, img in enumerate(reference_images, 1):
                img_url = img.get("url") or img.get("path") or ""
                b64 = _download_image(img_url)
                if b64:
                    label = img.get("label", "")
                    user_content.append(
                        {"type": "text", "text": f"图{idx}：{label}"}
                    )
                    user_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        }
                    )
                    product_images_base64.append({
                        "b64": b64,
                        "label": label,
                        "mime": _detect_mime(img_url),
                    })

        user_content.append(
            {"type": "text", "text": "请现在返回完整的 HTML 代码（仅 HTML，无任何其它文字）。"}
        )

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]
        return messages, product_images_base64

    def _strip_markdown(self, content: str) -> str:
        content = content.strip()
        for marker in ("```html", "```"):
            if content.startswith(marker):
                content = content[len(marker):]
            if content.endswith("```"):
                content = content[:-3]
        return content.strip()

    async def generate_html(
        self,
        requirement: str,
        reference_images: Optional[List[Dict[str, str]]] = None,
        temperature: float = 0.7,
        max_tokens: int = 16384,
    ) -> Dict[str, Any]:
        logger.info(f"[PPTHtml] 生成 HTML: {requirement[:60]}...")
        t0 = time.time()

        try:
            messages, product_images_base64 = self._build_messages(requirement, reference_images)
            logger.info("[PPTHtml] 调用 qwen3-vl-plus ...")
            resp = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            elapsed = time.time() - t0
            raw_content = resp.choices[0].message.content or ""
            html = self._strip_markdown(raw_content)
            html = _normalize_html(html)

            # 将 LLM 生成的占位符替换为真实 base64 图片
            html = _replace_image_placeholders(html, product_images_base64)

            html_id = uuid.uuid4().hex[:8]
            html_path = OUTPUT_DIR / f"ppt_{html_id}.html"
            html_path.write_text(html, encoding="utf-8")

            slide_count = html.lower().count('class="slide"')
            if slide_count == 0:
                slide_count = html.count("<section")

            logger.info(
                f"[PPTHtml] 完成: {slide_count} 张幻灯片, {len(html)} chars, {elapsed:.1f}s"
            )

            return {
                "success": True,
                "html": html,
                "local_path": str(html_path),
                "slide_count": slide_count,
                "model": MODEL_NAME,
                "elapsed_seconds": round(elapsed, 1),
            }

        except Exception as e:
            logger.error(f"[PPTHtml] 失败: {e}")
            return {
                "success": False,
                "html": "",
                "local_path": "",
                "slide_count": 0,
                "model": MODEL_NAME,
                "elapsed_seconds": round(time.time() - t0, 1),
                "error": str(e),
            }


_ppt_html_provider: Optional[PPTHtmlProvider] = None


def get_ppt_html_provider() -> PPTHtmlProvider:
    global _ppt_html_provider
    if _ppt_html_provider is None:
        _ppt_html_provider = PPTHtmlProvider()
    return _ppt_html_provider


def init_ppt_html_provider() -> PPTHtmlProvider:
    global _ppt_html_provider
    _ppt_html_provider = PPTHtmlProvider()
    return _ppt_html_provider


def _detect_mime(url_or_path: str) -> str:
    """根据 URL 或路径后缀推断 MIME 类型。"""
    lower = url_or_path.lower()
    if ".jpg" in lower or ".jpeg" in lower:
        return "image/jpeg"
    if ".webp" in lower:
        return "image/webp"
    if ".png" in lower:
        return "image/png"
    if ".gif" in lower:
        return "image/gif"
    return "image/png"


def _download_image(url_or_path: str) -> str:
    if not url_or_path:
        return ""
    if url_or_path.startswith("data:"):
        return url_or_path.split(",", 1)[1]
    if url_or_path.startswith("http://") or url_or_path.startswith("https://"):
        try:
            with httpx.Client(timeout=30, follow_redirects=True) as c:
                r = c.get(url_or_path)
                r.raise_for_status()
            mime = r.headers.get("content-type", "image/png").split(";")[0]
            return base64.b64encode(r.content).decode("utf-8")
        except Exception:
            return ""
    p = Path(url_or_path)
    if p.exists():
        mime = "image/png"
        if p.suffix.lower() in (".jpg", ".jpeg"):
            mime = "image/jpeg"
        elif p.suffix.lower() == ".webp":
            mime = "image/webp"
        return base64.b64encode(p.read_bytes()).decode("utf-8")
    return ""

