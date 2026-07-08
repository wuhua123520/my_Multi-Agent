"""
文生图 Provider - 阿里云通义万相 wan2.2-t2i-flash
"""
import os
import uuid
import time
import requests
from typing import Dict, Any, Optional, List
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import settings


class BaseText2ImageProvider(ABC):
    """文生图Provider基类"""

    @abstractmethod
    async def generate_image(
        self,
        prompt: str,
        size: str = "1280*1280",
        n: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """根据文本提示生成图片"""
        raise NotImplementedError


class WanxText2ImageProvider(BaseText2ImageProvider):
    """
    阿里云通义万相文生图Provider

    使用 wan2.2-t2i-flash 模型异步生成图片
    API文档: https://help.aliyun.com/zh/model-studio/text-to-image-api-reference
    """

    API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text2image/image-synthesis"
    QUERY_URL = "https://dashscope.aliyuncs.com/api/v1/tasks/{task_id}"

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化Provider

        Args:
            api_key: 阿里云API Key，优先从 settings.effective_api_key 获取
        """
        # 优先使用传入的 api_key，其次使用 settings.effective_api_key（统一配置）
        self.api_key = api_key or settings.effective_api_key
        if not self.api_key:
            raise ValueError("DASHSCOPE_API_KEY is required, please set in .env file")

    def _get_headers(self) -> Dict[str, str]:
        """获取请求头"""
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "X-DashScope-Async": "enable"
        }

    def _create_output_dir(self) -> Path:
        """创建输出目录"""
        output_dir = Path(settings.STORAGE_LOCAL_PATH) / "text2image"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    async def generate_image(
        self,
        prompt: str,
        size: str = "1280*1280",
        n: int = 1,
        negative_prompt: str = "",
        output_path: Optional[str] = None,
        save_local: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        异步生成图片

        Args:
            prompt: 图像描述文本
            size: 图片尺寸，默认 "1280*1280"，可选 "1024*1024", "720*1280" 等
            n: 生成数量，默认 1
            negative_prompt: 负面提示词
            output_path: 自定义输出路径
            save_local: 是否保存到本地

        Returns:
            包含生成结果信息的字典:
            {
                "success": bool,
                "image_url": str,  # 图片URL
                "local_path": str,  # 本地保存路径
                "task_id": str,  # 任务ID
                "prompt": str  # 使用的提示词
            }
        """
        headers = self._get_headers()

        payload = {
            "model": "wan2.2-t2i-flash",
            "input": {"prompt": prompt},
            "parameters": {
                "size": size,
                "n": n,
                "negative_prompt": negative_prompt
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
        poll_interval = 2

        for _ in range(max_retries):
            time.sleep(poll_interval)

            resp = requests.get(query_url, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
            resp_result = resp.json()

            status = resp_result.get("output", {}).get("task_status")

            if status == "SUCCEEDED":
                output = resp_result.get("output", {})

                # 提取图片URL
                image_url = None
                results = output.get("results", [])
                choices = output.get("choices", [])

                if results and len(results) > 0:
                    image_url = results[0].get("url")
                elif choices and len(choices) > 0:
                    image_url = choices[0].get("image_url")

                if not image_url:
                    return {
                        "success": False,
                        "prompt": prompt,
                        "task_id": task_id,
                        "error": "No image URL in results"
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
                        output_dir = Path(output_path) if output_path else self._create_output_dir()
                        filename = f"t2i_{uuid.uuid4().hex[:8]}.png"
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
                return {
                    "success": False,
                    "prompt": prompt,
                    "task_id": task_id,
                    "error": resp_result.get("message", "Task failed")
                }

        return {
            "success": False,
            "prompt": prompt,
            "task_id": task_id,
            "error": "Timeout waiting for result"
        }

    async def generate_images_batch(
        self,
        prompts: List[str],
        size: str = "1280*1280",
        n: int = 1,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        批量生成图片

        Args:
            prompts: 提示词列表
            size: 图片尺寸
            n: 每个提示词生成数量

        Returns:
            结果列表
        """
        results = []
        for prompt in prompts:
            result = await self.generate_image(prompt, size, n, **kwargs)
            results.append(result)
        return results


class MockText2ImageProvider(BaseText2ImageProvider):
    """Mock文生图Provider - 返回模拟数据"""

    async def generate_image(
        self,
        prompt: str,
        size: str = "1280*1280",
        n: int = 1,
        **kwargs
    ) -> Dict[str, Any]:
        """模拟生成图片"""
        import random

        image_id = f"mock_{uuid.uuid4().hex[:8]}"
        return {
            "success": True,
            "prompt": prompt,
            "image_url": f"https://picsum.photos/seed/{image_id}/1024/1024",
            "local_path": f"generated/text2image/{image_id}.png",
            "task_id": f"mock_task_{image_id}",
            "size": size,
            "mock": True
        }


# 全局Provider实例（默认使用Mock）
text2image_provider: BaseText2ImageProvider = MockText2ImageProvider()


def get_text2image_provider() -> BaseText2ImageProvider:
    """
    获取文生图Provider实例

    优先使用真实的Wanx provider，失败时回退到Mock
    """
    global text2image_provider

    if isinstance(text2image_provider, MockText2ImageProvider):
        try:
            provider = WanxText2ImageProvider()
            # 测试API是否可用
            test_result = provider.api_key
            if test_result:
                text2image_provider = provider
        except Exception:
            pass

    return text2image_provider


def init_text2image_provider(use_real: bool = False) -> BaseText2ImageProvider:
    """
    初始化文生图Provider

    Args:
        use_real: 是否使用真实API（默认False使用Mock）

    Returns:
        Provider实例
    """
    global text2image_provider

    if use_real:
        text2image_provider = WanxText2ImageProvider()
    else:
        text2image_provider = MockText2ImageProvider()

    return text2image_provider
