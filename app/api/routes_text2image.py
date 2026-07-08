"""文生图API路由 - MCP接口"""
import logging
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.agents import ReferenceAgent

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/text2image", tags=["text2image"])


class Text2ImageRequest(BaseModel):
    """文生图请求"""
    prompt: str = Field(..., description="图像描述文本")
    size: str = Field(default="1280*1280", description="图片尺寸")
    n: int = Field(default=1, ge=1, le=4, description="生成数量")
    negative_prompt: str = Field(default="", description="负面提示词")
    project_id: Optional[str] = Field(default=None, description="关联项目ID（可选）")


class Text2ImageBatchRequest(BaseModel):
    """批量文生图请求"""
    prompts: List[str] = Field(..., description="图像描述文本列表")
    size: str = Field(default="1280*1280", description="图片尺寸")
    n: int = Field(default=1, ge=1, le=4, description="每个提示词生成数量")


class Text2ImageResponse(BaseModel):
    """文生图响应"""
    success: bool
    prompt: str
    image_url: Optional[str] = None
    local_path: Optional[str] = None
    task_id: Optional[str] = None
    error: Optional[str] = None


class Text2ImageWithSaveResponse(BaseModel):
    """文生图响应（包含数据库记录）"""
    success: bool
    prompt: str
    image: Optional[dict] = None
    error: Optional[str] = None


@router.post("/generate", response_model=Text2ImageResponse)
async def generate_image(request: Text2ImageRequest):
    """
    生成图片

    接收文本提示词，调用阿里云通义万相API生成图片。

    - **prompt**: 图像描述文本（如："一间有着精致窗户的花店"）
    - **size**: 图片尺寸，默认 "1280*1280"，可选 "1024*1024", "720*1280" 等
    - **n**: 生成数量，默认1，最多4
    - **negative_prompt**: 负面提示词，用于指定不想出现的内容
    """
    logger.info(f"[MCP] Text2Image generate request: {request.prompt[:50]}...")

    try:
        result = await ReferenceAgent.text2image(
            prompt=request.prompt,
            size=request.size,
            n=request.n,
            negative_prompt=request.negative_prompt
        )

        return Text2ImageResponse(
            success=result.get("success", False),
            prompt=result.get("prompt", request.prompt),
            image_url=result.get("image_url"),
            local_path=result.get("local_path"),
            task_id=result.get("task_id"),
            error=result.get("error")
        )

    except Exception as e:
        logger.error(f"[MCP] Text2Image error: {e}")
        return Text2ImageResponse(
            success=False,
            prompt=request.prompt,
            error=str(e)
        )


@router.post("/generate/save", response_model=Text2ImageWithSaveResponse)
async def generate_and_save_image(
    request: Text2ImageRequest,
    db: Session = Depends(get_db)
):
    """
    生成图片并保存到数据库

    与 /generate 类似，但会将生成的图片保存到指定项目的资产记录中。

    - **project_id**: 关联的项目ID（必填）
    """
    if not request.project_id:
        raise HTTPException(status_code=400, detail="project_id is required for save operation")

    logger.info(f"[MCP] Text2Image generate and save: project={request.project_id}")

    try:
        result = await ReferenceAgent.text2image_and_save(
            db=db,
            project_id=request.project_id,
            prompt=request.prompt,
            name=None,
            size=request.size,
            n=request.n,
            negative_prompt=request.negative_prompt
        )

        return Text2ImageWithSaveResponse(
            success=result.get("success", False),
            prompt=result.get("prompt", request.prompt),
            image=result.get("image"),
            error=result.get("error")
        )

    except Exception as e:
        logger.error(f"[MCP] Text2Image save error: {e}")
        return Text2ImageWithSaveResponse(
            success=False,
            prompt=request.prompt,
            error=str(e)
        )


@router.post("/generate/batch", response_model=List[Text2ImageResponse])
async def batch_generate_images(request: Text2ImageBatchRequest):
    """
    批量生成图片

    接收多个提示词，批量生成图片。

    - **prompts**: 提示词列表
    - **size**: 图片尺寸
    - **n**: 每个提示词生成数量
    """
    logger.info(f"[MCP] Text2Image batch generate: {len(request.prompts)} prompts")

    try:
        from app.providers.text2image_provider import get_text2image_provider

        provider = get_text2image_provider()
        results = await provider.generate_images_batch(
            prompts=request.prompts,
            size=request.size,
            n=request.n
        )

        return [
            Text2ImageResponse(
                success=r.get("success", False),
                prompt=r.get("prompt", ""),
                image_url=r.get("image_url"),
                local_path=r.get("local_path"),
                task_id=r.get("task_id"),
                error=r.get("error")
            )
            for r in results
        ]

    except Exception as e:
        logger.error(f"[MCP] Text2Image batch error: {e}")
        return [
            Text2ImageResponse(success=False, prompt=p, error=str(e))
            for p in request.prompts
        ]
