"""配置文件"""
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
import os
from pathlib import Path


def _get_dashscope_api_key() -> Optional[str]:
    """获取阿里云百炼 API Key"""
    return os.getenv("DASHSCOPE_API_KEY") or os.getenv("LLM_API_KEY")


class Settings(BaseSettings):
    """应用配置"""

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parent.parent.parent / ".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="allow"
    )

    # 应用配置
    APP_NAME: str = "手绘驱动3D建模系统"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # 数据库配置
    DATABASE_URL: str = "sqlite:///./data/agent_system.db"

    # 存储配置
    STORAGE_TYPE: str = "local"  # local / minio / oss / s3
    STORAGE_LOCAL_PATH: str = "./data/uploads"
    STORAGE_BASE_URL: str = "http://localhost:8000/uploads"

    # MinIO/OSS/S3 配置 (可选)
    S3_ENDPOINT: Optional[str] = None
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None
    S3_BUCKET: Optional[str] = None

    # 阿里云百炼 API Key（统一配置）
    DASHSCOPE_API_KEY: Optional[str] = None

    # LLM 配置 (阿里云通义千问)
    LLM_PROVIDER: str = "openai"  # openai / anthropic / mock
    LLM_MODEL: str = "qwen3.5-flash"
    LLM_BASE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    LLM_API_KEY: Optional[str] = None  # 优先使用 DASHSCOPE_API_KEY
    LLM_TEMPERATURE: float = 0.7
    LLM_MAX_TOKENS: int = 16384

    # Tavily 联网搜索 API Key
    TAVILY_API_KEY: Optional[str] = None

    @property
    def effective_api_key(self) -> Optional[str]:
        """获取有效的 API Key（兼容新旧配置）"""
        return self.DASHSCOPE_API_KEY or self.LLM_API_KEY


settings = Settings()

# 兼容处理：如果 LLM_API_KEY 未设置但 DASHSCOPE_API_KEY 有值，使用 DASHSCOPE_API_KEY
if not settings.LLM_API_KEY and settings.DASHSCOPE_API_KEY:
    settings.LLM_API_KEY = settings.DASHSCOPE_API_KEY

# 确保存储目录存在
os.makedirs(settings.STORAGE_LOCAL_PATH, exist_ok=True)
