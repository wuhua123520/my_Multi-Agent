"""SQLAlchemy 数据库模型"""
from datetime import datetime
from typing import Optional, List
from sqlalchemy import Column, String, Text, Integer, Float, DateTime, ForeignKey, Enum, JSON, Boolean
from sqlalchemy.orm import relationship
from app.core.database import Base
import enum


class ProjectState(str, enum.Enum):
    """项目状态枚举"""
    INIT = "init"
    REFERENCE_READY = "reference_ready"
    SKETCH_UPLOADED = "sketch_uploaded"
    PROCESSING = "processing"
    PAUSED = "paused"
    WAITING_FOR_SELECTION = "waiting_for_selection"  # 等待用户在分叉处选择（如微调分叉）
    WAITING_FOR_USER_UPLOAD = "waiting_for_user_upload"  # 等待用户回传（如微调后的多视角图）
    COMPLETED = "completed"
    FAILED = "failed"


class RunMode(str, enum.Enum):
    """运行模式枚举"""
    AUTO = "auto"
    STEP_BY_STEP = "step_by_step"


class TargetType(str, enum.Enum):
    """目标类型枚举"""
    TO_3D = "to_3d"
    TO_PRODUCT_IMAGE = "to_product_image"
    TO_PPT = "to_ppt"
    TO_REFINED_IMAGE = "to_refined_image"  # 生成精细效果图
    TO_DISPLAY_BOARD = "to_display_board"  # 生成展板图
    UNKNOWN = "unknown"


class AssetType(str, enum.Enum):
    """资产类型枚举"""
    REFERENCE = "reference"
    SKETCH = "sketch"
    REFINED_IMAGE = "refined_image"
    MODEL_3D = "model_3d"
    DISPLAY_BOARD = "display_board"  # 展板图（PRD §8/§9 独立阶段）
    PRODUCT_IMAGE = "product_image"
    PPT_OUTLINE = "ppt_outline"  # PPT大纲（中间产物，用户确认后生成PPT）
    PPT = "ppt"


class AssetSource(str, enum.Enum):
    """资产来源"""
    AI_GENERATED = "ai_generated"     # AI 生成（走 MCP）
    USER_UPLOADED = "user_uploaded"   # 用户本地上传 / 外部回传


class AgentName(str, enum.Enum):
    """智能体名称枚举"""
    PLANNER = "planner"
    REFERENCE = "reference"
    REFINED_IMAGE = "refined_image"
    MODEL_3D = "model_3d"
    DISPLAY_BOARD = "display_board"   # 展板图
    PRODUCT_IMAGE = "product_image"
    PPT = "ppt"


class AgentStatus(str, enum.Enum):
    """智能体执行状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class Project(Base):
    """项目模型"""
    __tablename__ = "projects"

    id = Column(String(36), primary_key=True)
    name = Column(String(255), nullable=True)
    current_state = Column(String(50), default=ProjectState.INIT.value)
    mode = Column(String(50), nullable=True)
    target = Column(String(50), nullable=True)
    design_brief = Column(JSON, default=dict)
    requirement = Column(Text, nullable=True)
    plan = Column(JSON, nullable=True)
    current_step = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # 关联
    assets = relationship("Asset", back_populates="project", cascade="all, delete-orphan")
    agent_runs = relationship("AgentRun", back_populates="project", cascade="all, delete-orphan")
    events = relationship("ProjectEvent", back_populates="project", cascade="all, delete-orphan")
    supervisor_decisions = relationship(
        "SupervisorDecision", back_populates="project", cascade="all, delete-orphan"
    )


class Asset(Base):
    """资产模型"""
    __tablename__ = "assets"

    id = Column(String(36), primary_key=True)
    project_id = Column(String(36), ForeignKey("projects.id"), nullable=False)
    asset_type = Column(String(50), nullable=False)
    name = Column(String(255), nullable=True)
    file_path = Column(String(512), nullable=True)
    file_url = Column(String(1024), nullable=True)
    file_size = Column(Integer, nullable=True)
    extra_data = Column(JSON, default=dict)
    is_current = Column(Boolean, default=True)
    # 血缘 & 来源（PRD §7 产物清单要求）
    source = Column(String(50), default=AssetSource.AI_GENERATED.value)
    parent_asset_id = Column(String(36), ForeignKey("assets.id"), nullable=True)
    source_node = Column(String(100), nullable=True)  # 产生该资产的工作流节点 / Agent 名
    created_at = Column(DateTime, default=datetime.utcnow)

    # 关联
    project = relationship("Project", back_populates="assets")
    parent = relationship("Asset", remote_side=[id], backref="children")


class AgentRun(Base):
    """Agent执行记录模型"""
    __tablename__ = "agent_runs"

    id = Column(String(36), primary_key=True)
    project_id = Column(String(36), ForeignKey("projects.id"), nullable=False)
    agent_name = Column(String(50), nullable=False)
    step_name = Column(String(100), nullable=True)
    input_data = Column(JSON, default=dict)
    output_data = Column(JSON, default=dict)
    status = Column(String(50), default=AgentStatus.PENDING.value)
    error_message = Column(Text, nullable=True)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    execution_time = Column(Float, nullable=True)

    # 关联
    project = relationship("Project", back_populates="agent_runs")


class ProjectEvent(Base):
    """项目事件日志模型"""
    __tablename__ = "project_events"

    id = Column(String(36), primary_key=True)
    project_id = Column(String(36), ForeignKey("projects.id"), nullable=False)
    event_type = Column(String(100), nullable=False)
    message = Column(Text, nullable=False)
    data = Column(JSON, default=dict)
    created_at = Column(DateTime, default=datetime.utcnow)

    # 关联
    project = relationship("Project", back_populates="events")


class SupervisorDecision(Base):
    """
    Supervisor 决策记录表。

    每次 LangGraph supervisor 节点调用 MainAgent.supervisor_decide() 时，
    无论走 LLM 还是 fallback，都把决策结果写到这里。
    用途：
    - 审计/调试：能看到 supervisor 历史上每一步的决策
    - 分析：统计 supervisor 在哪些场景会 fallback / 决策错误
    - 续跑支持：从这里恢复 chat_history + supervisor_decision
    """
    __tablename__ = "supervisor_decisions"

    id = Column(String(36), primary_key=True)
    project_id = Column(String(36), ForeignKey("projects.id"), nullable=False, index=True)
    next_agent = Column(String(64), nullable=False)  # 决策结果：派哪个 agent / __end__
    reasoning = Column(Text, default="")  # LLM 给出的一行解释
    feedback_to_agent = Column(Text, default="")  # 传给子 agent 的反馈
    skip_to = Column(String(64), nullable=True)  # 用户想跳到的步骤名（可能为 null）
    decision_source = Column(String(16), nullable=False)  # "llm" | "fallback" | "rule"
    user_message = Column(Text, default="")  # 决策时用户的最新消息（便于回溯）
    state_snapshot = Column(JSON, default=dict)  # 决策时的 WorkflowState 关键字段快照
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    # 关联
    project = relationship("Project", back_populates="supervisor_decisions")
