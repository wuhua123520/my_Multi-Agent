"""
草图+提示词生成精细图 Provider - 阿里云通义万相 wanx-sketch-to-image-lite
"""
import os
import uuid
import time
import json
import logging
import base64
import requests
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)


class BaseSketchToImageProvider(ABC):
    """草图生图Provider基类"""

    @abstractmethod
    async def sketch_to_image(
        self,
        sketch: str,
        prompt: str,
        size: str = "1024*1024",
        **kwargs
    ) -> Dict[str, Any]:
        """根据草图和提示词生成精细图"""
        raise NotImplementedError


class WanxSketchToImageProvider(BaseSketchToImageProvider):
    """
    阿里云通义万相草图生图Provider

    使用 wanx-sketch-to-image-lite 模型
    API文档: https://help.aliyun.com/zh/model-studio/use-the-sketch-to-image-api
    """

    API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/image2image/image-synthesis"
    QUERY_URL = "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.effective_api_key
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is required")

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "X-DashScope-Async": "enable"
        }

    def _create_output_dir(self) -> Path:
        output_dir = Path(settings.STORAGE_LOCAL_PATH) / "sketch_to_image"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def _is_url(self, path: str) -> bool:
        """判断是否为URL"""
        return path.startswith("http://") or path.startswith("https://")

    def _download_and_upload(self, image_path: str) -> str:
        """
        下载本地图片并上传到临时存储，返回公网 URL
        用于本地图片需要先上传才能被阿里云 API 访问的场景
        """
        # 先下载图片
        with open(image_path, "rb") as f:
            image_data = f.read()

        # TODO: 上传到临时存储（如 OSS COS），返回公网 URL
        # 目前先尝试直接用 file:// 协议（可能不被支持）
        raise NotImplementedError(
            "本地图片暂不支持，请使用公网可访问的 URL。"
            "如需使用本地图片，请先上传到 OSS/COS 等存储服务。"
        )

    async def sketch_to_image(
        self,
        sketch: str,
        prompt: str,
        size: str = "1024*1024",
        save_local: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        草图+提示词生成精细图

        Args:
            sketch: 草图图片的公网可访问 URL（HTTP/HTTPS）
            prompt: 提示词，用于指导图片生成
            size: 图片尺寸，默认 "1024*1024"
            save_local: 是否保存到本地

        Returns:
            {
                "success": bool,
                "image_url": str,
                "local_path": str,
                "task_id": str
            }
        """
        headers = self._get_headers()

        # 构建请求体 - API 只支持 URL
        if not self._is_url(sketch):
            return {
                "success": False,
                "prompt": prompt,
                "error": "sketch 必须是公网可访问的 URL，不支持本地文件或 base64"
            }

        input_data = {
            "sketch_image_url": sketch,
            "prompt": prompt
        }

        # wanx-sketch-to-image-lite 只支持 768*768
        if size != "768*768":
            size = "768*768"

        payload = {
            "model": "wanx-sketch-to-image-lite",
            "input": input_data,
            "parameters": {
                "size": size
            }
        }

        # 步骤1: 创建异步任务
        response = requests.post(self.API_URL, headers=headers, json=payload, timeout=30)
        result = response.json()

        if response.status_code not in (200, 201):
            return {
                "success": False,
                "prompt": prompt,
                "error": result.get("message", str(result)),
                "error_code": result.get("code")
            }

        task_id = result.get("output", {}).get("task_id")
        if not task_id:
            return {
                "success": False,
                "prompt": prompt,
                "error": "No task_id in response"
            }

        # 步骤2: 轮询查询结果
        query_url = self.QUERY_URL.format(task_id=task_id)
        max_retries = 60
        poll_interval = 3  # 3秒轮询间隔

        for _ in range(max_retries):
            time.sleep(poll_interval)

            resp = requests.get(query_url, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
            resp_result = resp.json()

            status = resp_result.get("output", {}).get("task_status")
            logger.info(f"Task {task_id} status: {status}")

            if status == "SUCCEEDED":
                output = resp_result.get("output", {})

                # API 返回 results[0].url，不是 image_url
                results = output.get("results", [])
                image_url = None
                if results and len(results) > 0:
                    image_url = results[0].get("url")

                if not image_url:
                    return {
                        "success": False,
                        "prompt": prompt,
                        "task_id": task_id,
                        "error": "No image URL in results",
                        "debug_info": output
                    }

                result_dict = {
                    "success": True,
                    "prompt": prompt,
                    "image_url": image_url,
                    "task_id": task_id
                }

                # 保存到本地
                if save_local:
                    try:
                        output_dir = self._create_output_dir()
                        filename = f"sketch_{uuid.uuid4().hex[:8]}.png"
                        filepath = output_dir / filename

                        img_response = requests.get(image_url, timeout=60)
                        img_response.raise_for_status()

                        with open(filepath, "wb") as f:
                            f.write(img_response.content)

                        result_dict["local_path"] = str(filepath)
                    except Exception as e:
                        result_dict["local_save_error"] = str(e)

                return result_dict

            elif status == "FAILED":
                error_msg = resp_result.get("message") or resp_result.get("error", {}).get("message") or "Task failed"
                logger.error(f"[DEBUG] Task failed: {resp_result}")
                return {
                    "success": False,
                    "prompt": prompt,
                    "task_id": task_id,
                    "error": error_msg,
                    "debug_info": resp_result
                }

        return {
            "success": False,
            "prompt": prompt,
            "task_id": task_id,
            "error": "Timeout waiting for result"
        }


class MockSketchToImageProvider(BaseSketchToImageProvider):
    """Mock草图生图Provider - 返回模拟数据"""

    async def sketch_to_image(
        self,
        sketch: str,
        prompt: str,
        size: str = "1024*1024",
        **kwargs
    ) -> Dict[str, Any]:
        image_id = f"mock_sketch_{uuid.uuid4().hex[:8]}"
        return {
            "success": True,
            "prompt": prompt,
            "image_url": f"https://picsum.photos/seed/{image_id}/1024/1024",
            "local_path": f"generated/sketch_to_image/{image_id}.png",
            "task_id": f"mock_task_{image_id}",
            "size": size,
            "mock": True
        }


# 全局Provider实例
sketch_provider: BaseSketchToImageProvider = MockSketchToImageProvider()


def get_sketch_provider() -> BaseSketchToImageProvider:
    global sketch_provider

    if isinstance(sketch_provider, MockSketchToImageProvider):
        try:
            provider = WanxSketchToImageProvider()
            if provider.api_key:
                sketch_provider = provider
        except Exception:
            pass

    return sketch_provider


def init_sketch_provider(use_real: bool = False) -> BaseSketchToImageProvider:
    global sketch_provider

    if use_real:
        sketch_provider = WanxSketchToImageProvider()
    else:
        sketch_provider = MockSketchToImageProvider()

    return sketch_provider
