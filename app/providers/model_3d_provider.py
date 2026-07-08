"""
3D模型生成 Provider - Tripo-P1.0
"""
import time
import uuid
import base64
import requests
import logging
from typing import Dict, Any, Optional
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import settings

logger = logging.getLogger(__name__)


class BaseModel3DProvider(ABC):
    """3D模型Provider基类"""

    @abstractmethod
    async def generate_model(
        self,
        image_url: str,
        texture_quality: str = "standard",
        **kwargs
    ) -> Dict[str, Any]:
        """根据图片生成3D模型"""
        raise NotImplementedError


class TripoModel3DProvider(BaseModel3DProvider):
    """
    Tripo-P1.0 3D生成Provider

    使用阿里云 DashScope Tripo-P1.0 模型
    API文档: https://help.aliyun.com/zh/model-studio/3d-generation-api-overview
    """

    API_URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/video-generation/3d-generation"
    QUERY_URL = "https://dashscope.aliyuncs.com/api/v1/tasks/{}"

    def __init__(self, api_key: Optional[str] = None):
        """
        初始化Provider

        Args:
            api_key: 阿里云API Key，优先从 settings.effective_api_key 获取
        """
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
        output_dir = Path(settings.STORAGE_LOCAL_PATH) / "model3d"
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    async def generate_model(
        self,
        image_url: str,
        texture_quality: str = "standard",
        save_local: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        根据图片生成3D模型

        Args:
            image_url: 输入图片URL（支持 PNG、JPG、WebP，最小 512x512）
            texture_quality: 纹理质量，可选 "standard" 或 "high"
            save_local: 是否保存到本地（下载模型文件）

        Returns:
            包含生成结果信息的字典:
            {
                "success": bool,
                "task_id": str,
                "model_url": str,        # PBR模型URL (.glb)
                "preview_url": str,      # 预览图URL
                "video_url": str,        # 渲染视频URL
                "local_path": str,       # 本地保存路径
                "raw_results": dict      # 原始API响应
            }
        """
        headers = self._get_headers()

        # 直接使用 URL（支持公开 URL 和 OSS 临时 URL）
        image_input = image_url

        payload = {
            "model": "Tripo/Tripo-P1.0",
            "input": {"image": image_input},
            "parameters": {"texture_quality": texture_quality}
        }

        # 步骤1: 创建异步任务
        logger.info(f"[Tripo] Creating task with image: {image_url[:80]}...")
        response = requests.post(self.API_URL, headers=headers, json=payload, timeout=30)
        result = response.json()
        logger.info(f"[Tripo] Task creation response: {result}")

        if response.status_code not in (200, 201):
            return {
                "success": False,
                "image_url": image_url,
                "error": result.get("message", str(result)),
                "error_code": result.get("code")
            }

        task_id = result.get("output", {}).get("task_id")
        if not task_id:
            return {
                "success": False,
                "image_url": image_url,
                "error": "No task_id in response"
            }

        # 步骤2: 轮询查询结果 (3D生成需要更长时间)
        query_url = self.QUERY_URL.format(task_id)
        max_retries = 120  # 最多等待10分钟
        poll_interval = 5

        for _ in range(max_retries):
            time.sleep(poll_interval)

            resp = requests.get(query_url, headers={"Authorization": f"Bearer {self.api_key}"}, timeout=30)
            resp_result = resp.json()

            status = resp_result.get("output", {}).get("task_status")
            logger.info(f"[Tripo] Task {task_id} status: {status}")

            if status == "SUCCEEDED":
                output = resp_result.get("output", {})
                results = output.get("results", [])

                if results and len(results) > 0:
                    model_data = results[0]
                else:
                    return {
                        "success": False,
                        "task_id": task_id,
                        "error": "No results in response"
                    }

                result_dict = {
                    "success": True,
                    "task_id": task_id,
                    "model_url": model_data.get("pbr_model_url"),
                    "preview_url": model_data.get("rendered_image_url"),
                    "video_url": model_data.get("render_video_url"),
                    "raw_results": results
                }

                # 可选：下载模型到本地
                if save_local and model_data.get("pbr_model_url"):
                    try:
                        output_dir = self._create_output_dir()
                        filename = f"3d_{uuid.uuid4().hex[:8]}.glb"
                        filepath = output_dir / filename

                        model_response = requests.get(
                            model_data["pbr_model_url"],
                            timeout=120,
                            stream=True
                        )
                        model_response.raise_for_status()

                        with open(filepath, "wb") as f:
                            for chunk in model_response.iter_content(chunk_size=8192):
                                f.write(chunk)

                        result_dict["local_path"] = str(filepath)
                    except Exception as e:
                        result_dict["local_save_error"] = str(e)

                return result_dict

            elif status == "FAILED":
                return {
                    "success": False,
                    "task_id": task_id,
                    "error": resp_result.get("message", "Task failed")
                }

        return {
            "success": False,
            "task_id": task_id,
            "error": "Timeout waiting for result (max 10 minutes)"
        }


class MockModel3DProvider(BaseModel3DProvider):
    """Mock 3D生成Provider - 返回模拟数据"""

    async def generate_model(
        self,
        image_url: str,
        texture_quality: str = "standard",
        **kwargs
    ) -> Dict[str, Any]:
        """模拟生成3D模型"""
        import random

        model_id = f"mock_{uuid.uuid4().hex[:8]}"
        return {
            "success": True,
            "task_id": f"mock_task_{model_id}",
            "model_url": f"https://example.com/models/{model_id}.glb",
            "preview_url": f"https://picsum.photos/seed/{model_id}/512/512",
            "video_url": None,
            "local_path": f"generated/model3d/{model_id}.glb",
            "mock": True
        }


# 全局Provider实例（默认使用Mock）
model_3d_provider: BaseModel3DProvider = MockModel3DProvider()


def get_model_3d_provider() -> BaseModel3DProvider:
    """
    获取3D模型Provider实例

    优先使用真实的Tripo provider，失败时回退到Mock
    """
    global model_3d_provider

    if isinstance(model_3d_provider, MockModel3DProvider):
        try:
            provider = TripoModel3DProvider()
            if provider.api_key:
                model_3d_provider = provider
        except Exception:
            pass

    return model_3d_provider


def init_model_3d_provider(use_real: bool = False) -> BaseModel3DProvider:
    """
    初始化3D模型Provider

    Args:
        use_real: 是否使用真实API（默认False使用Mock）

    Returns:
        Provider实例
    """
    global model_3d_provider

    if use_real:
        model_3d_provider = TripoModel3DProvider()
    else:
        model_3d_provider = MockModel3DProvider()

    return model_3d_provider
