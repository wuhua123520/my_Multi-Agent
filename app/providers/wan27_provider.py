"""
Wan2.7 Image Provider - 阿里云通义万相 wan2.7-image

支持：
- 文生图（text → image）
- 图像编辑（image + image + text → image）
  - 工具1: 3D截图 + 海报底图 + 提示词 → 海报图
  - 工具2: 3D截图 + 提示词 → 产品图

使用同步 API（无需轮询）

API文档: https://help.aliyun.com/zh/model-studio/wan-image-generation-and-editing-api-reference
"""
import logging
import os
import time
import uuid
import requests
import base64
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)

# API 端点（北京地域，同步调用）
API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"


class BaseWan27Provider(ABC):
    """Wan2.7 Provider 基类"""

    @abstractmethod
    async def generate_product_image(
        self,
        screenshot_urls: List[str],
        prompt: str,
        size: str = "2K",
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        """3D截图数组 + 提示词 → 产品图（多图输入+提示词，至少1张）"""
        raise NotImplementedError

    @abstractmethod
    async def generate_poster(
        self,
        screenshot_urls: List[str],
        poster_bg_url: str,
        prompt: str,
        size: str = "2K",
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        """3D截图数组 + 海报底图 + 提示词 → 海报图（多图输入+提示词，至少1张）"""
        raise NotImplementedError


class Wan27Provider(BaseWan27Provider):
    """
    阿里云通义万相 Wan2.7 Image Provider

    使用 wan2.7-image 模型（同步API，直接返回结果）
    支持图像编辑模式（多图输入 + 文字提示词）
    """

    MODEL_NAME = "wan2.7-image"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.effective_api_key
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is required, please set in .env file")

    def _get_headers(self) -> Dict[str, str]:
        """同步调用不需要 X-DashScope-Async 头"""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _create_output_dir(self) -> Path:
        output_dir = Path(settings.STORAGE_LOCAL_PATH) / "wan27"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    @staticmethod
    def _image_to_base64(image_input: str) -> str:
        """将本地路径转为base64 data URI；URL原样返回"""
        if image_input.startswith("http://") or image_input.startswith("https://"):
            return image_input
        if image_input.startswith("data:"):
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
        """构建 multimodal content 数组"""
        content = []
        for img in images:
            content.append({"image": self._image_to_base64(img)})
        content.append({"text": text})
        return content

    def _parse_response(self, result: Dict) -> Dict[str, Any]:
        """
        解析 API 响应（同步）

        wan2.7-image 同步调用在 output 中直接包含结果
        支持多种返回格式（results / choices / output.choices）
        """
        output = result.get("output", {})

        # 格式1: output.results[0].url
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

        # 格式2: output.choices[0].message.content[?].image_url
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
                        # content[].image 可能是直接 URL 字符串
                        img = c.get("image")
                        if isinstance(img, str):
                            urls.append(img)
                            continue
                        if isinstance(img, dict):
                            url = img.get("url")
                            if url:
                                urls.append(url)
                        # content[].image_url 字段
                        url = c.get("image_url")
                        if url:
                            urls.append(url)
                # choice 顶层 image_url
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
        """
        同步调用 wan2.7-image API（直接返回结果，无需轮询）

        Args:
            images: 图片URL/路径列表（最多9张参考图）
            text: 文字提示词
            size: 输出分辨率，wan2.7-image 支持 1K / 2K（默认）
            n: 生成数量 1-4
            negative_prompt: 负面提示词
        """
        headers = self._get_headers()

        content = self._build_content(images, text)

        payload = {
            "model": self.MODEL_NAME,
            "input": {
                "messages": [
                    {
                        "role": "user",
                        "content": content
                    }
                ]
            },
            "parameters": {
                "size": size,
                "n": n,
            }
        }

        if negative_prompt:
            payload["parameters"]["negative_prompt"] = negative_prompt

        logger.info(
            f"[Wan27] 同步调用: model={self.MODEL_NAME}, "
            f"images={len(images)}, size={size}, n={n}"
        )

        try:
            response = requests.post(
                API_URL,
                headers=headers,
                json=payload,
                timeout=120
            )
            result = response.json()

            logger.info(f"[Wan27] HTTP 状态码: {response.status_code}")

            if response.status_code not in (200, 201):
                return {
                    "success": False,
                    "error": result.get("message", str(result)),
                    "error_code": result.get("code"),
                    "raw": result,
                }

            return self._parse_response(result)

        except requests.RequestException as e:
            logger.error(f"[Wan27] 请求失败: {e}")
            return {
                "success": False,
                "error": f"Request failed: {e}",
            }

    async def generate_product_image(
        self,
        screenshot_urls: List[str],
        prompt: str,
        size: str = "2K",
        negative_prompt: str = "",
        save_local: bool = True,
    ) -> Dict[str, Any]:
        """
        3D截图数组 + 提示词 → 产品图

        Args:
            screenshot_urls: 3D模型截图URL数组（至少1张，取第一张作为主体参考）
            prompt: 产品图描述提示词
            size: 输出分辨率 1K/2K
            negative_prompt: 负面提示词
            save_local: 是否保存到本地

        Returns:
            {
                "success": bool,
                "image_url": str,
                "local_path": str (optional),
                "task_id": str,
                "prompt": str,
            }
        """
        if not screenshot_urls:
            return {"success": False, "error": "screenshot_urls 不能为空"}

        result = self._call_api_sync(
            images=screenshot_urls,
            text=prompt,
            size=size,
            negative_prompt=negative_prompt,
        )
        result["prompt"] = prompt
        result["size"] = size
        result["screenshot_urls"] = screenshot_urls

        if result.get("success") and save_local and result.get("image_url"):
            try:
                local_path = self._download_image(result["image_url"], "product_image")
                result["local_path"] = local_path
            except Exception as e:
                result["local_save_error"] = str(e)

        return result

    async def generate_poster(
        self,
        screenshot_urls: List[str],
        poster_bg_url: str,
        prompt: str,
        size: str = "2K",
        negative_prompt: str = "",
        save_local: bool = True,
    ) -> Dict[str, Any]:
        """
        3D截图数组 + 海报底图 + 提示词 → 海报图

        Args:
            screenshot_urls: 3D模型截图URL数组（至少1张，取第一张作为主体）
            poster_bg_url: 海报背景底图URL
            prompt: 合成描述提示词
            size: 输出分辨率 1K/2K
            negative_prompt: 负面提示词
            save_local: 是否保存到本地

        Returns:
            {
                "success": bool,
                "image_url": str,
                "local_path": str (optional),
                "task_id": str,
                "prompt": str,
            }
        """
        if not screenshot_urls:
            return {"success": False, "error": "screenshot_urls 不能为空"}

        result = self._call_api_sync(
            images=screenshot_urls + [poster_bg_url],
            text=prompt,
            size=size,
            negative_prompt=negative_prompt,
        )
        result["prompt"] = prompt
        result["size"] = size
        result["screenshot_urls"] = screenshot_urls
        result["poster_bg_url"] = poster_bg_url

        if result.get("success") and result.get("image_url") and save_local:
            try:
                local_path = self._download_image(result["image_url"], "poster")
                result["local_path"] = local_path
            except Exception as e:
                result["local_save_error"] = str(e)

        return result

    def _download_image(self, url: str, category: str) -> str:
        """下载图片到本地"""
        output_dir = self._create_output_dir()
        filename = f"{category}_{uuid.uuid4().hex[:8]}.png"
        filepath = output_dir / filename

        resp = requests.get(url, timeout=120)
        resp.raise_for_status()

        with open(filepath, "wb") as f:
            f.write(resp.content)

        return str(filepath)


class MockWan27Provider(BaseWan27Provider):
    """Mock Provider - 返回模拟数据，无需真实 API"""

    async def generate_product_image(
        self,
        screenshot_urls: List[str],
        prompt: str,
        size: str = "2K",
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        img_id = f"mock_{uuid.uuid4().hex[:8]}"
        return {
            "success": True,
            "image_url": f"https://picsum.photos/seed/{img_id}/1024/1024",
            "local_path": f"generated/wan27/product/{img_id}.png",
            "task_id": f"mock_task_{img_id}",
            "prompt": prompt,
            "size": size,
            "screenshot_urls": screenshot_urls,
            "mock": True,
        }

    async def generate_poster(
        self,
        screenshot_urls: List[str],
        poster_bg_url: str,
        prompt: str,
        size: str = "2K",
        negative_prompt: str = "",
    ) -> Dict[str, Any]:
        img_id = f"mock_{uuid.uuid4().hex[:8]}"
        return {
            "success": True,
            "image_url": f"https://picsum.photos/seed/{img_id}/1024/1024",
            "local_path": f"generated/wan27/poster/{img_id}.png",
            "task_id": f"mock_task_{img_id}",
            "prompt": prompt,
            "size": size,
            "screenshot_urls": screenshot_urls,
            "poster_bg_url": poster_bg_url,
            "mock": True,
        }


# 全局 Provider 实例（默认使用 Mock）
wan27_provider: BaseWan27Provider = MockWan27Provider()


def get_wan27_provider() -> BaseWan27Provider:
    """
    获取 Wan27 Provider 实例
    优先使用真实 Provider，失败时回退到 Mock
    """
    global wan27_provider
    if isinstance(wan27_provider, MockWan27Provider):
        try:
            wan27_provider = Wan27Provider()
        except Exception:
            pass
    return wan27_provider


def init_wan27_provider(use_real: bool = False) -> BaseWan27Provider:
    """
    初始化 Wan27 Provider

    Args:
        use_real: 是否使用真实 API（默认 False 使用 Mock）

    Returns:
        Provider 实例
    """
    global wan27_provider
    if use_real:
        wan27_provider = Wan27Provider()
    else:
        wan27_provider = MockWan27Provider()
    return wan27_provider
