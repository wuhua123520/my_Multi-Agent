"""
Tavily 联网搜索 Provider

提供真实互联网图片搜索能力，供 MCP Server 内部使用。
"""
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


class BaseSearchProvider(ABC):
    """搜索 Provider 基类"""

    @abstractmethod
    async def search(
        self,
        query: str,
        num_results: int = 5,
        include_images: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """执行搜索"""
        pass


class MockSearchProvider(BaseSearchProvider):
    """Mock 搜索 Provider"""

    async def search(
        self,
        query: str,
        num_results: int = 5,
        include_images: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        logger.info(f"[MockSearch] query={query}, num_results={num_results}")
        return {
            "success": True,
            "query": query,
            "images": [],
            "results": [],
            "error": None
        }


class TavilySearchProvider(BaseSearchProvider):
    """Tavily 搜索 Provider"""

    def __init__(self, api_key: Optional[str] = None):
        from app.core.config import settings
        self.api_key = api_key or settings.TAVILY_API_KEY or ""
        self.base_url = "https://api.tavily.com/search"

    def _translate_to_english(self, chinese_text: str) -> str:
        """翻译方法已移除，请在 prompt 中直接翻译"""
        return chinese_text

    async def search(
        self,
        query: str,
        num_results: int = 5,
        include_images: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        import aiohttp

        if not self.api_key:
            logger.warning("TAVILY_API_KEY 未设置，使用 Mock 结果")
            return await MockSearchProvider().search(query, num_results, include_images)

        try:
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            body = {
                "query": query,
                "max_results": num_results,
                "include_images": include_images,
                "include_answer": False,
                "include_raw_content": False,
            }

            async with aiohttp.ClientSession() as session:
                async with session.post(
                    self.base_url,
                    headers=headers,
                    json=body,
                    timeout=aiohttp.ClientTimeout(total=30)
                ) as resp:
                    if resp.status != 200:
                        return {"success": False, "error": f"Tavily API error: {resp.status}"}

                    data = await resp.json()
                    # Tavily 返回的 images 是字符串列表，直接取
                    raw_images = data.get("images", [])
                    if isinstance(raw_images, list):
                        images = [img if isinstance(img, str) else img.get("url", "") for img in raw_images][:num_results]
                    else:
                        images = []

                    results = data.get("results", [])
                    if isinstance(results, list):
                        results = results[:num_results]

                    return {
                        "success": True,
                        "query": query,
                        "images": images,
                        "results": data.get("results", []),
                        "error": None
                    }

        except Exception as e:
            logger.error(f"Tavily 搜索失败: {e}")
            return {"success": False, "error": str(e)}


# ==================== 全局实例 ====================

_search_provider: Optional[BaseSearchProvider] = None


def init_search_provider(provider: Optional[BaseSearchProvider] = None) -> None:
    """初始化全局搜索 Provider"""
    global _search_provider
    _search_provider = provider


def get_search_provider() -> BaseSearchProvider:
    """获取全局搜索 Provider（懒加载，动态读取 API Key）"""
    global _search_provider
    if _search_provider is None:
        # 每次都创建新实例，确保读取最新的环境变量
        _search_provider = TavilySearchProvider()
    return _search_provider


# 不再使用全局默认实例，改用懒加载
# search_provider = TavilySearchProvider()
