"""项目服务"""
import uuid
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from app.models.db import Project, ProjectState
from app.models.schemas import ProjectCreate, DesignBrief, ExecutionPlan

logger = logging.getLogger(__name__)


class ProjectService:
    """项目服务"""

    @staticmethod
    def create_project(db: Session, project_data: ProjectCreate) -> Project:
        """创建项目"""
        project = Project(
            id=str(uuid.uuid4()),
            name=project_data.name or f"项目_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            current_state=ProjectState.INIT.value,
        )
        db.add(project)
        db.commit()
        db.refresh(project)
        logger.info(f"创建项目: {project.id}")
        return project

    @staticmethod
    def get_project(db: Session, project_id: str) -> Optional[Project]:
        """获取项目"""
        return db.query(Project).filter(Project.id == project_id).first()

    @staticmethod
    def update_project_state(db: Session, project_id: str, state: str) -> Optional[Project]:
        """更新项目状态"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.current_state = state
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
            logger.info(f"项目 {project_id} 状态更新为: {state}")
        return project

    @staticmethod
    def update_project_mode(db: Session, project_id: str, mode: str) -> Optional[Project]:
        """更新项目运行模式"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.mode = mode
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
        return project

    @staticmethod
    def update_project_target(db: Session, project_id: str, target: str) -> Optional[Project]:
        """更新项目目标"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.target = target
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
        return project

    @staticmethod
    def update_design_brief(db: Session, project_id: str, design_brief: Dict[str, Any]) -> Optional[Project]:
        """更新设计需求摘要"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.design_brief = design_brief
            project.requirement = design_brief.get("requirement", project.requirement)
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
            logger.info(f"项目 {project_id} 更新 design_brief")
        return project

    @staticmethod
    def update_plan(db: Session, project_id: str, plan: Dict[str, Any]) -> Optional[Project]:
        """更新执行计划"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.plan = plan
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
            logger.info(f"项目 {project_id} 更新执行计划: {plan.get('target')}")
        return project

    @staticmethod
    def update_current_step(db: Session, project_id: str, step: str) -> Optional[Project]:
        """更新当前步骤"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.current_step = step
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
        return project

    @staticmethod
    def update_requirement(db: Session, project_id: str, requirement: str) -> Optional[Project]:
        """更新用户需求描述"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.requirement = requirement
            project.updated_at = datetime.utcnow()
            db.commit()
            db.refresh(project)
            logger.info(f"项目 {project_id} 更新需求: {requirement[:50]}...")
        return project

    @staticmethod
    def list_projects(db: Session, skip: int = 0, limit: int = 100) -> List[Project]:
        """获取项目列表"""
        return db.query(Project).offset(skip).limit(limit).all()

    @staticmethod
    def delete_project(db: Session, project_id: str) -> bool:
        """删除项目"""
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            db.delete(project)
            db.commit()
            logger.info(f"删除项目: {project_id}")
            return True
        return False
