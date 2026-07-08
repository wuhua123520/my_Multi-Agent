"""文件存储抽象层"""
import os
import shutil
import uuid
from typing import Optional
from fastapi import UploadFile
from app.core.config import settings


class BaseStorage:
    """存储基类"""

    async def save_file(self, file: UploadFile, project_id: str, asset_type: str) -> str:
        """保存文件并返回访问路径"""
        raise NotImplementedError

    async def get_file_url(self, file_path: str) -> str:
        """获取文件访问URL"""
        raise NotImplementedError

    def delete_file(self, file_path: str) -> bool:
        """删除文件"""
        raise NotImplementedError


class LocalStorage(BaseStorage):
    """本地文件系统存储"""

    def __init__(self):
        self.base_path = settings.STORAGE_LOCAL_PATH

    async def save_file(self, file: UploadFile, project_id: str, asset_type: str) -> str:
        """保存文件到本地"""
        # 创建项目目录
        project_dir = os.path.join(self.base_path, project_id, asset_type)
        os.makedirs(project_dir, exist_ok=True)

        # 生成唯一文件名
        ext = os.path.splitext(file.filename or ".bin")[1] or ".bin"
        filename = f"{uuid.uuid4().hex}{ext}"
        file_path = os.path.join(project_dir, filename)

        # 保存文件
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)

        # 返回相对路径
        return os.path.join(project_id, asset_type, filename)

    async def get_file_url(self, file_path: str) -> str:
        """获取本地文件访问URL"""
        return f"{settings.STORAGE_BASE_URL}/{file_path}"

    def delete_file(self, file_path: str) -> bool:
        """删除本地文件"""
        full_path = os.path.join(self.base_path, file_path)
        if os.path.exists(full_path):
            os.remove(full_path)
            return True
        return False


# 全局存储实例
storage: BaseStorage = LocalStorage()


async def save_upload_file(file: UploadFile, project_id: str, asset_type: str) -> str:
    """保存上传文件的便捷函数"""
    return await storage.save_file(file, project_id, asset_type)


def get_file_url(file_path: str) -> str:
    """获取文件URL"""
    return storage.get_file_url(file_path)


def delete_file(file_path: str) -> bool:
    """删除文件"""
    return storage.delete_file(file_path)
