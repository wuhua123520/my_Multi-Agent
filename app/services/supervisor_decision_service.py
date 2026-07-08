"""SupervisorDecision 服务 - 持久化 LangGraph Supervisor 每次决策"""
import uuid
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List
from sqlalchemy.orm import Session
from app.models.db import SupervisorDecision

logger = logging.getLogger(__name__)


class SupervisorDecisionService:
    """Supervisor 决策记录的 CRUD"""

    @staticmethod
    def create_decision(
        db: Session,
        project_id: str,
        next_agent: str,
        reasoning: str = "",
        feedback_to_agent: str = "",
        skip_to: Optional[str] = None,
        decision_source: str = "llm",  # "llm" | "fallback"
        user_message: str = "",
        state_snapshot: Optional[Dict[str, Any]] = None,
    ) -> SupervisorDecision:
        """
        记录一次 supervisor 决策。

        Args:
            db: 数据库会话
            project_id: 项目 ID
            next_agent: 决策结果（agent 节点名 / __end__）
            reasoning: LLM 解释
            feedback_to_agent: 传给子 agent 的反馈
            skip_to: 跳过的目标步骤
            decision_source: "llm" | "fallback"
            user_message: 决策时用户最新消息（便于回溯）
            state_snapshot: 决策时的 state 关键字段
        """
        decision = SupervisorDecision(
            id=str(uuid.uuid4()),
            project_id=project_id,
            next_agent=next_agent,
            reasoning=reasoning[:1000] if reasoning else "",
            feedback_to_agent=feedback_to_agent[:2000] if feedback_to_agent else "",
            skip_to=skip_to,
            decision_source=decision_source,
            user_message=user_message[:2000] if user_message else "",
            state_snapshot=state_snapshot or {},
        )
        db.add(decision)
        db.commit()
        db.refresh(decision)
        logger.info(
            f"[supervisor_decision] project={project_id} → {next_agent} "
            f"(source={decision_source})"
        )
        return decision

    @staticmethod
    def get_recent_decisions(
        db: Session,
        project_id: str,
        limit: int = 20,
    ) -> List[SupervisorDecision]:
        """获取最近的决策记录（按时间倒序）"""
        return db.query(SupervisorDecision).filter(
            SupervisorDecision.project_id == project_id
        ).order_by(SupervisorDecision.created_at.desc()).limit(limit).all()

    @staticmethod
    def get_latest_decision(
        db: Session,
        project_id: str,
    ) -> Optional[SupervisorDecision]:
        """获取最近一次决策"""
        return db.query(SupervisorDecision).filter(
            SupervisorDecision.project_id == project_id
        ).order_by(SupervisorDecision.created_at.desc()).first()