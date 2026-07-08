"""资产服务"""
import uuid
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from fastapi import UploadFile
from app.models.db import Asset, AssetType, AssetSource
from app.core.storage import save_upload_file

logger = logging.getLogger(__name__)


class AssetService:
    """资产服务"""

    @staticmethod
    async def create_asset_from_upload(
        db: Session,
        project_id: str,
        file: UploadFile,
        asset_type: str,
        name: Optional[str] = None,
        extra_data: Optional[Dict[str, Any]] = None
    ) -> Asset:
        """从上传文件创建资产"""
        # 保存文件
        file_path = await save_upload_file(file, project_id, asset_type)

        # 获取文件大小
        file.file.seek(0, 2)  # Seek to end
        file_size = file.file.tell()
        file.file.seek(0)  # Reset to start

        # 清除同类型旧资产的 is_current 标记
        db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == asset_type
        ).update({"is_current": False})

        asset = Asset(
            id=str(uuid.uuid4()),
            project_id=project_id,
            asset_type=asset_type,
            name=name or file.filename,
            file_path=file_path,
            file_size=file_size,
            extra_data=extra_data or {},
            is_current=True,
        )
        db.add(asset)
        db.commit()
        db.refresh(asset)
        logger.info(f"创建资产: {asset.id}, 类型: {asset_type}")
        return asset

    @staticmethod
    def create_asset(
        db: Session,
        project_id: str,
        asset_type: str,
        name: Optional[str] = None,
        file_path: Optional[str] = None,
        file_url: Optional[str] = None,
        file_size: Optional[int] = None,
        extra_data: Optional[Dict[str, Any]] = None,
        source: Optional[str] = None,
        parent_asset_id: Optional[str] = None,
        source_node: Optional[str] = None,
    ) -> Asset:
        """创建资产（用于内部生成）

        新增血缘字段（PRD §7 产物清单）：
        - source: AI_GENERATED / USER_UPLOADED
        - parent_asset_id: 上游资产 ID
        - source_node: 产生该资产的工作流节点 / Agent 名
        """
        # 清除同类型旧资产的 is_current 标记
        db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == asset_type
        ).update({"is_current": False})

        asset = Asset(
            id=str(uuid.uuid4()),
            project_id=project_id,
            asset_type=asset_type,
            name=name,
            file_path=file_path,
            file_url=file_url,
            file_size=file_size,
            extra_data=extra_data or {},
            is_current=True,
            source=source or AssetSource.AI_GENERATED.value,
            parent_asset_id=parent_asset_id,
            source_node=source_node,
        )
        db.add(asset)
        db.commit()
        db.refresh(asset)
        logger.info(
            f"创建资产: {asset.id}, 类型: {asset_type}, "
            f"source={asset.source}, parent={parent_asset_id}, node={source_node}"
        )
        return asset

    @staticmethod
    def get_asset(db: Session, asset_id: str) -> Optional[Asset]:
        """获取资产"""
        return db.query(Asset).filter(Asset.id == asset_id).first()

    @staticmethod
    def get_assets_by_type(db: Session, project_id: str, asset_type: str) -> List[Asset]:
        """获取指定类型的资产"""
        return db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == asset_type
        ).order_by(Asset.created_at.desc()).all()

    @staticmethod
    def get_current_asset(db: Session, project_id: str, asset_type: str) -> Optional[Asset]:
        """获取指定类型的最新资产"""
        return db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == asset_type,
            Asset.is_current == True
        ).order_by(Asset.created_at.desc()).first()

    @staticmethod
    def get_all_assets(db: Session, project_id: str) -> List[Asset]:
        """获取项目的所有资产"""
        return db.query(Asset).filter(
            Asset.project_id == project_id
        ).order_by(Asset.created_at.desc()).all()

    @staticmethod
    def update_asset_metadata(db: Session, asset_id: str, extra_data: Dict[str, Any]) -> Optional[Asset]:
        """更新资产元数据"""
        asset = db.query(Asset).filter(Asset.id == asset_id).first()
        if asset:
            asset.extra_data = {**asset.extra_data, **extra_data}
            db.commit()
            db.refresh(asset)
        return asset

    @staticmethod
    def set_current_asset(db: Session, project_id: str, asset_type: str, asset_id: str) -> bool:
        """设置当前活跃资产"""
        # 先将同类型的其他资产设为非当前
        db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == asset_type
        ).update({"is_current": False})

        # 设置目标资产为当前
        asset = db.query(Asset).filter(Asset.id == asset_id).first()
        if asset:
            asset.is_current = True
            db.commit()
            return True
        return False

    @staticmethod
    def delete_asset(db: Session, asset_id: str) -> bool:
        """删除资产"""
        asset = db.query(Asset).filter(Asset.id == asset_id).first()
        if asset:
            db.delete(asset)
            db.commit()
            logger.info(f"删除资产: {asset_id}")
            return True
        return False

    @staticmethod
    def get_reference_images(db: Session, project_id: str) -> List[Asset]:
        """获取参考图列表"""
        return AssetService.get_assets_by_type(db, project_id, AssetType.REFERENCE.value)

    @staticmethod
    def get_sketch(db: Session, project_id: str) -> Optional[Asset]:
        """获取手绘草图"""
        return AssetService.get_current_asset(db, project_id, AssetType.SKETCH.value)

    @staticmethod
    def get_refined_image(db: Session, project_id: str) -> Optional[Asset]:
        """获取精细效果图"""
        return AssetService.get_current_asset(db, project_id, AssetType.REFINED_IMAGE.value)

    @staticmethod
    def get_model_3d(db: Session, project_id: str) -> Optional[Asset]:
        """获取3D模型"""
        return AssetService.get_current_asset(db, project_id, AssetType.MODEL_3D.value)

    @staticmethod
    def get_product_images(db: Session, project_id: str) -> List[Asset]:
        """获取产品图列表（不包含展板图 / 海报）"""
        all_imgs = db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == AssetType.PRODUCT_IMAGE.value,
        ).all()
        # 展板图独立资产类型后，老的塞在 PRODUCT_IMAGE 里的海报会留在原 enum；
        # 这里用 extra_data.tool == "generate_poster" 排除掉海报。
        return [
            a for a in all_imgs
            if not (isinstance(a.extra_data, dict) and a.extra_data.get("tool") == "generate_poster")
        ]

    @staticmethod
    def get_display_boards(db: Session, project_id: str) -> List[Asset]:
        """获取展板图列表"""
        return AssetService.get_assets_by_type(
            db, project_id, AssetType.DISPLAY_BOARD.value
        )

    @staticmethod
    def get_poster_images(db: Session, project_id: str) -> List[Asset]:
        """
        获取海报图列表（兼容旧数据）。

        新数据：海报落入 AssetType.PRODUCT_IMAGE 但带 source_node / extra_data.tool 标记。
        老数据：可能直接打的是 generate_poster。
        """
        all_imgs = db.query(Asset).filter(
            Asset.project_id == project_id,
            Asset.asset_type == AssetType.PRODUCT_IMAGE.value,
        ).all()
        posters = [
            a for a in all_imgs
            if isinstance(a.extra_data, dict) and a.extra_data.get("tool") == "generate_poster"
        ]
        posters.sort(key=lambda a: a.created_at, reverse=True)
        return posters

    @staticmethod
    def get_ppt(db: Session, project_id: str) -> Optional[Asset]:
        """获取PPT"""
        return AssetService.get_current_asset(db, project_id, AssetType.PPT.value)
