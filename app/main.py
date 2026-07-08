"""FastAPI 应用入口"""
import logging
from datetime import datetime
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

from app.core.config import settings
from app.core.database import init_db
from app.api.routes_projects import router as projects_router
from app.graph.langgraph_workflow import set_active_checkpointer, shutdown_checkpointer
from app.api.routes_text2image import router as text2image_router
from app.api.routes_upload import router as upload_router
from app.models.schemas import HealthResponse
from app.llm import init_llm_client, LLMConfigurationError

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    # 启动时
    logger.info(f"启动 {settings.APP_NAME} v{settings.APP_VERSION}")

    # LLM 配置校验
    llm_status = check_llm_configuration()
    if llm_status["status"] == "error":
        logger.error(f"LLM 配置错误: {llm_status['message']}")
        logger.error("系统将以 LIMITED 模式运行，部分 AI 功能不可用")
    elif llm_status["status"] == "warning":
        logger.warning(f"LLM 警告: {llm_status['message']}")
        logger.warning("系统将以 LIMITED 模式运行")
    else:
        logger.info(f"LLM 配置完成: {llm_status['message']}")

    # 初始化数据库
    init_db()
    logger.info("数据库初始化完成")

    # 初始化 async checkpointer + 编译 graph（必须在任何 /workflow/generate 调用前完成）
    try:
        await set_active_checkpointer()
    except Exception as e:
        logger.error(f"AsyncSqliteSaver 初始化失败: {e}", exc_info=True)
        raise

    # 确保上传目录存在
    os.makedirs(settings.STORAGE_LOCAL_PATH, exist_ok=True)
    logger.info(f"存储目录: {settings.STORAGE_LOCAL_PATH}")

    # LLM 冷启预热：避免首条用户请求多花 5~15s 等 ChatOpenAI/AsyncOpenAI 懒初始化
    try:
        from langchain_core.messages import HumanMessage
        from app.llm import get_llm_client
        client = get_llm_client()
        # 同步 + 异步各跑一次，覆盖两种调用路径
        await client.client.ainvoke([HumanMessage(content="ping")])
        await client.client.ainvoke([HumanMessage(content="pong")])
        logger.info("LLM 冷启预热完成（2 轮）")
    except Exception as e:
        logger.warning(f"LLM 冷启预热失败（不影响启动）: {e}")

    yield

    # 关闭时
    try:
        await shutdown_checkpointer()
    except Exception as e:
        logger.warning(f"shutdown_checkpointer 异常: {e}")
    logger.info("应用关闭")


def check_llm_configuration() -> dict:
    """
    检查 LLM 配置

    Returns:
        dict: 状态信息
    """
    provider = settings.LLM_PROVIDER

    # Mock 模式，直接通过
    if provider == "mock":
        return {
            "status": "ok",
            "message": f"使用 Mock LLM ({provider})"
        }

    # 检查 API Key
    if not settings.LLM_API_KEY:
        return {
            "status": "error",
            "message": "LLM_API_KEY 未配置，请设置环境变量 LLM_API_KEY"
        }

    # 检查 Provider
    if provider not in ["openai", "anthropic"]:
        return {
            "status": "warning",
            "message": f"未知的 LLM Provider: {provider}，将尝试使用"
        }

    # 尝试初始化 LLM 客户端
    try:
        init_llm_client(
            provider=provider,
            model=settings.LLM_MODEL,
            api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            enable_thinking=False,
        )
        return {
            "status": "ok",
            "message": f"LLM Provider: {provider}, Model: {settings.LLM_MODEL}"
        }
    except LLMConfigurationError as e:
        return {
            "status": "error",
            "message": str(e)
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"LLM 初始化失败: {e}"
        }


# 创建 FastAPI 应用
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="手绘驱动3D建模与产品介绍PPT生成系统 - 基于FastAPI + LangGraph的多智能体协作后端",
    lifespan=lifespan,
)

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:3001",
        "http://localhost:3002",
        "http://localhost:3003",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:3002",
        "http://127.0.0.1:3003",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录（用于提供上传文件的访问）
if os.path.exists(settings.STORAGE_LOCAL_PATH):
    app.mount("/uploads", StaticFiles(directory=settings.STORAGE_LOCAL_PATH), name="uploads")

# 注册路由
app.include_router(projects_router)
app.include_router(text2image_router)
app.include_router(upload_router)


@app.get("/", tags=["root"])
async def root():
    """根路径"""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """健康检查"""
    llm_status = check_llm_configuration()
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        timestamp=datetime.now()
    )


@app.get("/llm/status", tags=["llm"])
async def llm_status():
    """LLM 配置状态"""
    status = check_llm_configuration()
    return {
        "provider": settings.LLM_PROVIDER,
        "model": settings.LLM_MODEL,
        "status": status["status"],
        "message": status["message"]
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8008,
        reload=False,
        log_level="info"
    )
