"""文件上传相关路由"""
import os
import uuid
import logging
import httpx
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from app.core.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/upload", tags=["upload"])

# COS 上传配置
COS_UPLOAD_URL = "https://caj.guangshaai.com/api/cos/upload"
COS_TOKEN = "GbTHiKWvqZHSl5ozbUnlYXQK9epocCKBi91ESzEr-evF7Em0aqiNyoYne5wkuE3Xy5fgtXdcCwrtFZjVqinBTg"


class UploadResponse(BaseModel):
    success: bool
    message: str = ""
    data: dict = None


@router.post("/file", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """上传文件到 COS 存储（通过后端代理避免 CORS）"""
    # 允许的图片类型
    allowed_types = ["image/jpeg", "image/png", "image/webp", "image/gif"]
    
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400, 
            detail=f"不支持的文件类型: {file.content_type}，支持的类型: {', '.join(allowed_types)}"
        )
    
    # 读取文件内容
    content = await file.read()
    
    # 检查文件大小 (最大 10MB)
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="文件大小超过 10MB 限制")
    
    # 通过后端代理上传到 COS（避免 CORS 问题）
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            files = {"file": (file.filename or "image.png", content, file.content_type)}
            headers = {"X-Internal-Token": COS_TOKEN}
            
            response = await client.post(
                COS_UPLOAD_URL,
                files=files,
                headers=headers
            )
            
            if response.status_code == 200:
                result = response.json()
                if result.get("success"):
                    logger.info(f"文件上传成功: {result.get('data', {}).get('url')}")
                    return UploadResponse(
                        success=True,
                        message=result.get("msg", "上传成功"),
                        data={
                            "url": result.get("data", {}).get("url"),
                            "filename": file.filename,
                            "size": len(content),
                            "content_type": file.content_type
                        }
                    )
                else:
                    raise HTTPException(status_code=400, detail=result.get("msg", "上传失败"))
            else:
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"COS 上传失败: {response.text}"
                )
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="上传超时，请重试")
    except Exception as e:
        logger.error(f"上传失败: {e}")
        raise HTTPException(status_code=500, detail=f"上传失败: {str(e)}")
