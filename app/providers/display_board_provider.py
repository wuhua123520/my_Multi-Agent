"""
Display Board Provider - 3D 多视角截图 → 展板图

展板图（PRD §8/§9）：
- 输入：3D 模型的多视角截图（多张） + 可选风格锚点（多视角图第一张或用户指定）
- 输出：单张展板图，保持与主图风格统一
- 后端：阿里云通义万相 wan2.7-image 同步 API（多图输入 + 文字提示词）
- 提示词工程：与产品图严格分离（展板图强调"风格统一 / 展板布局 / 留白"）

使用同步 API，无需轮询。
"""
import logging
import os
import uuid
import base64
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from pathlib import Path

import requests

from app.core.config import settings

logger = logging.getLogger(__name__)

# API 端点（与 wan27 共用）
API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"


class BaseDisplayBoardProvider(ABC):
    """展板图 Provider 基类"""

    @abstractmethod
    async def generate_display_board(
        self,
        screenshot_urls: List[str],
        prompt: str,
        style_anchor_url: Optional[str] = None,
        size: str = "2K",
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        """3D 多视角截图 + 提示词 → 展板图

        Args:
            screenshot_urls: 3D 截图 URL 列表（多视角，至少 1 张）
            prompt: 展板图描述（由 DisplayBoardAgent 用 LLM 起草）
            style_anchor_url: 风格锚点图 URL（一般是多视角图第一张，用于风格统一）
            size: 输出分辨率 1K / 2K
            negative_prompt: 负面提示词

        Returns:
            {"success": bool, "image_url": str, "local_path": str, "task_id": str, ...}
        """
        raise NotImplementedError


class DisplayBoardProvider(BaseDisplayBoardProvider):
    """真实 Provider —— 阿里云通义万相 wan2.7-image"""

    MODEL_NAME = "wan2.7-image"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.effective_api_key
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is required, please set in .env file")

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _create_output_dir(self) -> Path:
        output_dir = Path(settings.STORAGE_LOCAL_PATH) / "display_board"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    @staticmethod
    def _image_to_base64(image_input: str) -> str:
        if image_input.startswith(("http://", "https://", "data:")):
            return image_input
        path = Path(image_input)
        if path.exists():
            mime = "image/png"
            if path.suffix.lower() in (".jpg", ".jpeg"):
                mime = "image/jpeg"
            elif path.suffix.lower() == ".webp":
                mime = "image/webp"
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("utf-8")
            return f"data:{mime};base64,{b64}"
        return image_input

    def _build_content(
        self,
        images: List[str],
        text: str,
    ) -> List[Dict[str, Any]]:
        content = []
        for img in images:
            content.append({"image": self._image_to_base64(img)})
        content.append({"text": text})
        return content

    def _parse_response(self, result: Dict) -> Dict[str, Any]:
        """与 wan27_provider 解析逻辑一致（同步返回 results[0].url 或 choices[*].image）"""
        output = result.get("output", {})

        results = output.get("results", [])
        if results:
            urls = [r.get("url") or r.get("image_url") for r in results if r.get("url") or r.get("image_url")]
            if urls:
                return {
                    "success": True,
                    "image_url": urls[0],
                    "image_urls": urls,
                    "task_id": result.get("output", {}).get("task_id"),
                    "raw": result,
                }

        choices = output.get("choices", [])
        if choices:
            urls = []
            for choice in choices:
                msg = choice.get("message", {})
                content = msg.get("content", [])
                if isinstance(content, list):
                    for c in content:
                        if not isinstance(c, dict):
                            continue
                        img = c.get("image")
                        if isinstance(img, str):
                            urls.append(img)
                            continue
                        if isinstance(img, dict) and img.get("url"):
                            urls.append(img["url"])
                        url = c.get("image_url")
                        if url:
                            urls.append(url)
                url = choice.get("image_url")
                if url:
                    urls.append(url)
            if urls:
                return {
                    "success": True,
                    "image_url": urls[0],
                    "image_urls": urls,
                    "task_id": result.get("output", {}).get("task_id"),
                    "raw": result,
                }

        return {
            "success": False,
            "error": "无法从响应中解析图片URL",
            "raw": result,
        }

    def _call_api_sync(
        self,
        images: List[str],
        text: str,
        size: str = "2K",
        n: int = 1,
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        headers = self._get_headers()
        content = self._build_content(images, text)
        payload = {
            "model": self.MODEL_NAME,
            "input": {
                "messages": [{"role": "user", "content": content}]
            },
            "parameters": {
                "size": size,
                "n": n,
            }
        }
        if negative_prompt:
            payload["parameters"]["negative_prompt"] = negative_prompt

        logger.info(
            f"[DisplayBoard] sync call: model={self.MODEL_NAME}, "
            f"images={len(images)}, size={size}, n={n}"
        )
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=120)
            result = response.json()
            if response.status_code not in (200, 201):
                return {
                    "success": False,
                    "error": result.get("message", str(result)),
                    "error_code": result.get("code"),
                    "raw": result,
                }
            return self._parse_response(result)
        except requests.RequestException as e:
            logger.error(f"[DisplayBoard] request failed: {e}")
            return {"success": False, "error": f"Request failed: {e}"}

    def _download_image(self, url: str, category: str) -> str:
        output_dir = self._create_output_dir()
        filename = f"{category}_{uuid.uuid4().hex[:8]}.png"
        filepath = output_dir / filename
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(resp.content)
        return str(filepath)

    async def generate_display_board(
        self,
        screenshot_urls: List[str],
        prompt: str,
        style_anchor_url: Optional[str] = None,
        size: str = "2K",
        negative_prompt: str = "",
        save_local: bool = True,
    ) -> Dict[str, Any]:
        if not screenshot_urls:
            return {"success": False, "error": "screenshot_urls 不能为空"}

        # 风格锚点：第一张视角图作为 IP-Adapter 风格输入
        anchor = style_anchor_url or screenshot_urls[0]
        images = [anchor] + [u for u in screenshot_urls if u != anchor]

        result = self._call_api_sync(
            images=images,
            text=prompt,
            size=size,
            negative_prompt=negative_prompt,
        )
        result["prompt"] = prompt
        result["size"] = size
        result["screenshot_urls"] = screenshot_urls
        result["style_anchor_url"] = anchor

        if result.get("success") and save_local and result.get("image_url"):
            try:
                result["local_path"] = self._download_image(result["image_url"], "display_board")
            except Exception as e:
                result["local_save_error"] = str(e)
        return result


class MockDisplayBoardProvider(BaseDisplayBoardProvider):
    """Mock Provider"""

    async def generate_display_board(
        self,
        screenshot_urls: List[str],
        prompt: str,
        style_anchor_url: Optional[str] = None,
        size: str = "2K",
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        img_id = f"mock_display_{uuid.uuid4().hex[:8]}"
        return {
            "success": True,
            "image_url": f"https://picsum.photos/seed/{img_id}/1024/1024",
            "local_path": f"generated/display_board/{img_id}.png",
            "task_id": f"mock_task_{img_id}",
            "prompt": prompt,
            "size": size,
            "screenshot_urls": screenshot_urls,
            "style_anchor_url": style_anchor_url or (screenshot_urls[0] if screenshot_urls else None),
            "mock": True,
        }


# 全局 Provider（默认 Mock）
display_board_provider: BaseDisplayBoardProvider = MockDisplayBoardProvider()


def get_display_board_provider() -> BaseDisplayBoardProvider:
    global display_board_provider
    if isinstance(display_board_provider, MockDisplayBoardProvider):
        try:
            display_board_provider = DisplayBoardProvider()
        except Exception:
            pass
    return display_board_provider


def init_display_board_provider(use_real: bool = False) -> BaseDisplayBoardProvider:
    global display_board_provider
    if use_real:
        display_board_provider = DisplayBoardProvider()
    else:
        display_board_provider = MockDisplayBoardProvider()
    return display_board_provider
