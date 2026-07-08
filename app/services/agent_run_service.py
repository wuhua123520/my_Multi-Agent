"""Agent执行记录服务"""
import uuid
import logging
import time
from datetime import datetime
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from app.models.db import AgentRun, AgentStatus, AgentName

logger = logging.getLogger(__name__)


class AgentRunService:
    """Agent执行记录服务"""

    @staticmethod
    def create_run(
        db: Session,
        project_id: str,
        agent_name: str,
        step_name: Optional[str] = None,
        input_data: Optional[Dict[str, Any]] = None
    ) -> AgentRun:
        """创建Agent执行记录"""
        run = AgentRun(
            id=str(uuid.uuid4()),
            project_id=project_id,
            agent_name=agent_name,
            step_name=step_name,
            input_data=input_data or {},
            status=AgentStatus.PENDING.value,
            started_at=datetime.utcnow(),
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        logger.info(f"创建Agent运行记录: {run.id}, Agent: {agent_name}")
        return run

    @staticmethod
    def start_run(db: Session, run_id: str) -> Optional[AgentRun]:
        """开始执行"""
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if run:
            run.status = AgentStatus.RUNNING.value
            run.started_at = datetime.utcnow()
            db.commit()
            db.refresh(run)
            logger.info(f"Agent开始执行: {run_id}")
        return run

    @staticmethod
    def complete_run(
        db: Session,
        run_id: str,
        output_data: Dict[str, Any]
    ) -> Optional[AgentRun]:
        """完成执行"""
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if run:
            run.status = AgentStatus.COMPLETED.value
            run.output_data = output_data
            run.finished_at = datetime.utcnow()
            if run.started_at:
                run.execution_time = (run.finished_at - run.started_at).total_seconds()
            db.commit()
            db.refresh(run)
            logger.info(f"Agent执行完成: {run_id}, 耗时: {run.execution_time}s")
        return run

    @staticmethod
    def fail_run(db: Session, run_id: str, error_message: str) -> Optional[AgentRun]:
        """执行失败"""
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if run:
            run.status = AgentStatus.FAILED.value
            run.error_message = error_message
            run.finished_at = datetime.utcnow()
            if run.started_at:
                run.execution_time = (run.finished_at - run.started_at).total_seconds()
            db.commit()
            db.refresh(run)
            logger.error(f"Agent执行失败: {run_id}, 错误: {error_message}")
        return run

    @staticmethod
    def skip_run(db: Session, run_id: str, reason: str = "") -> Optional[AgentRun]:
        """跳过执行"""
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if run:
            run.status = AgentStatus.SKIPPED.value
            run.error_message = reason
            run.finished_at = datetime.utcnow()
            db.commit()
            db.refresh(run)
            logger.info(f"Agent执行跳过: {run_id}, 原因: {reason}")
        return run

    @staticmethod
    def get_run(db: Session, run_id: str) -> Optional[AgentRun]:
        """获取执行记录"""
        return db.query(AgentRun).filter(AgentRun.id == run_id).first()

    @staticmethod
    def get_runs_by_project(db: Session, project_id: str) -> List[AgentRun]:
        """获取项目的所有执行记录"""
        return db.query(AgentRun).filter(
            AgentRun.project_id == project_id
        ).order_by(AgentRun.started_at.desc()).all()

    @staticmethod
    def get_latest_run(db: Session, project_id: str, agent_name: Optional[str] = None) -> Optional[AgentRun]:
        """获取最新的执行记录"""
        query = db.query(AgentRun).filter(AgentRun.project_id == project_id)
        if agent_name:
            query = query.filter(AgentRun.agent_name == agent_name)
        return query.order_by(AgentRun.started_at.desc()).first()

    @staticmethod
    def update_run_input(db: Session, run_id: str, input_data: Dict[str, Any]) -> Optional[AgentRun]:
        """更新输入数据"""
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if run:
            run.input_data = input_data
            db.commit()
            db.refresh(run)
        return run

    @staticmethod
    def update_run_output(db: Session, run_id: str, output_data: Dict[str, Any]) -> Optional[AgentRun]:
        """更新输出数据"""
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if run:
            run.output_data = output_data
            db.commit()
            db.refresh(run)
        return run


# 便捷函数
def create_agent_run(db: Session, project_id: str, agent_name: str, step_name: Optional[str] = None):
    """创建并返回执行记录"""
    return AgentRunService.create_run(db, project_id, agent_name, step_name)


def complete_agent_run(db: Session, run_id: str, output_data: Dict[str, Any]):
    """完成执行"""
    return AgentRunService.complete_run(db, run_id, output_data)


def fail_agent_run(db: Session, run_id: str, error: str):
    """执行失败"""
    return AgentRunService.fail_run(db, run_id, error)
