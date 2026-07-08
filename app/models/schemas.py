"""Pydantic 数据模式"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum


class ProjectState(str, Enum):
    """项目状态枚举"""
    INIT = "init"
    REFERENCE_READY = "reference_ready"
    SKETCH_UPLOADED = "sketch_uploaded"
    PROCESSING = "processing"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"


class RunMode(str, Enum):
    """运行模式枚举"""
    AUTO = "auto"
    STEP_BY_STEP = "step_by_step"


class TargetType(str, Enum):
    """目标类型枚举"""
    TO_3D = "to_3d"
    TO_PRODUCT_IMAGE = "to_product_image"
    TO_PPT = "to_ppt"
    TO_REFINED_IMAGE = "to_refined_image"  # 生成精细效果图
    UNKNOWN = "unknown"
    NEED_CLARIFICATION = "need_clarification"


class AssetType(str, Enum):
    """资产类型枚举"""
    REFERENCE = "reference"
    SKETCH = "sketch"
    REFINED_IMAGE = "refined_image"
    MODEL_3D = "model_3d"
    PRODUCT_IMAGE = "product_image"
    PPT = "ppt"


class AgentName(str, Enum):
    """智能体名称枚举"""
    PLANNER = "planner"
    REFERENCE = "reference"
    REFINED_IMAGE = "refined_image"
    MODEL_3D = "model_3d"
    PRODUCT_IMAGE = "product_image"
    PPT = "ppt"


class AgentStatus(str, Enum):
    """智能体执行状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


# ========== Project Schemas ==========

class DesignBrief(BaseModel):
    """设计需求摘要"""
    product_type: Optional[str] = None
    style: Optional[str] = None
    scenario: Optional[str] = None
    materials: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    color_preference: Optional[str] = None


class PlanStep(BaseModel):
    """执行计划步骤"""
    step_name: str
    agent_name: str
    description: str


class ExecutionPlan(BaseModel):
    """执行计划"""
    target: str
    steps: List[PlanStep]


# ========== Request Schemas ==========

class ProjectCreate(BaseModel):
    """创建项目请求"""
    name: Optional[str] = None


class ReferenceRequest(BaseModel):
    """参考图生成请求"""
    requirement: str = Field(..., description="用户自然语言需求描述")
    source: Optional[str] = Field(
        default=None,
        description="图片来源: text2image=文生图, web_search=联网搜索, auto=自动选择(默认)"
    )


class CompleteAnalysisRequest(BaseModel):
    """完整分析请求 - 一次调用完成所有分析"""
    requirement: str = Field(..., description="用户自然语言需求描述")
    mode: RunMode = Field(default=RunMode.STEP_BY_STEP, description="运行模式: auto=自动模式, step_by_step=逐步模式")
    current_step: Optional[str] = Field(default=None, description="当前步骤名（用于处理'继续'等指令）")


class CompleteAnalysisResponse(BaseModel):
    """完整分析响应"""
    design_brief: dict = Field(..., description="设计需求摘要")
    target: str = Field(..., description="目标类型")
    target_confidence: float = Field(..., description="目标置信度")
    target_reasoning: Optional[str] = Field(None, description="目标识别理由")
    steps: List[str] = Field(..., description="执行步骤")
    step_descriptions: List[str] = Field(default_factory=list, description="步骤描述")
    estimated_duration: Optional[str] = Field(None, description="预估耗时")
    needs_clarification: bool = Field(False, description="是否需要澄清")
    clarification_question: Optional[str] = Field(None, description="澄清问题")


class RunRequest(BaseModel):
    """执行任务请求"""
    mode: RunMode = Field(default=RunMode.STEP_BY_STEP, description="运行模式: auto 或 step_by_step")
    target: str = Field(..., description="用户目标描述，如 '帮我生成3D图'")


class ConfirmRequest(BaseModel):
    """确认继续请求"""
    confirmed: bool = Field(default=True, description="是否确认继续")


class RetryRequest(BaseModel):
    """重试请求"""
    step_name: Optional[str] = Field(default=None, description="要重试的步骤名，不填则重试当前步骤")
    adjustment: Optional[str] = Field(default=None, description="用户的调整意见，将传递给智能体")


# ========== Response Schemas ==========

class AssetResponse(BaseModel):
    """资产响应"""
    id: str
    project_id: str
    asset_type: str
    name: Optional[str] = None
    file_path: Optional[str] = None
    file_url: Optional[str] = None
    file_size: Optional[int] = None
    extra_data: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    model_config = {"from_attributes": True}


class AgentRunResponse(BaseModel):
    """Agent执行记录响应"""
    id: str
    project_id: str
    agent_name: str
    step_name: Optional[str] = None
    input_data: Dict[str, Any] = Field(default_factory=dict)
    output_data: Dict[str, Any] = Field(default_factory=dict)
    status: str
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None
    execution_time: Optional[float] = None

    class Config:
        from_attributes = True


class ProjectEventResponse(BaseModel):
    """项目事件响应"""
    id: str
    project_id: str
    event_type: str
    message: str
    data: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime

    class Config:
        from_attributes = True


class ReferenceResult(BaseModel):
    """参考图生成结果"""
    design_brief: DesignBrief
    reference_images: List[AssetResponse]


class ProjectResponse(BaseModel):
    """项目响应"""
    id: str
    name: Optional[str] = None
    current_state: str
    mode: Optional[str] = None
    target: Optional[str] = None
    design_brief: Dict[str, Any] = Field(default_factory=dict)
    requirement: Optional[str] = None
    plan: Optional[Dict[str, Any]] = None
    current_step: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    # 关联数据
    assets: List[AssetResponse] = Field(default_factory=list)
    reference_images: List[AssetResponse] = Field(default_factory=list)
    sketch: Optional[AssetResponse] = None
    refined_image: Optional[AssetResponse] = None
    model_3d: Optional[AssetResponse] = None
    product_images: List[AssetResponse] = Field(default_factory=list)
    ppt: Optional[AssetResponse] = None

    class Config:
        from_attributes = True


class RunResponse(BaseModel):
    """执行任务响应"""
    project_id: str
    status: str
    message: str
    plan: Optional[ExecutionPlan] = None
    current_step: Optional[str] = None


class GenerateRequest(BaseModel):
    """主智能体统一生成请求"""
    project_id: str = Field(..., description="项目ID")
    message: str = Field(..., description="用户输入/需求描述")
    sketch_url: Optional[str] = Field(default=None, description="草图URL（可选，有则传）")
    screenshot_urls: Optional[List[str]] = Field(default=None, description="Three.js 截图 URL 列表（前端上传 COS 后传）")


class GenerateResponse(BaseModel):
    """主智能体统一生成响应（对话模式）

    一个 POST 一次响应，前端无需 SSE/轮询：
    - urls: 本轮子智能体生成的 URL 列表（图片/glb/视频 等）
    - message: 主智能体的回复 + 追问/确认话术
    - status: 当前对话状态
    """
    project_id: str
    status: str = Field(
        ...,
        description="状态: clarify(追问)/waiting_confirm(等待确认)/dispatched(已派发下一步)/completed(完成)/error(出错)",
    )
    message: str = Field(..., description="返回给前端显示的消息（含追问/确认话术）")
    urls: List[str] = Field(default_factory=list, description="本轮子智能体生成的 URL 列表")
    current_step: Optional[str] = Field(default=None, description="当前步骤名")
    data: Optional[Dict[str, Any]] = Field(default=None, description="附加数据")


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str
    timestamp: datetime


class WorkflowGenerateRequest(BaseModel):
    """LangGraph 工作流生成请求（启动 / 续跑 合一）

    首次启动：project_id + message，graph 从 START 跑起
    续跑：project_id + resume=True + optional feedback，前端收到 waiting_confirm 后点按钮触发
    """
    project_id: str = Field(..., description="项目ID")
    message: str = Field(default="", description="用户输入（首次启动用，续跑时可不填）")
    resume: bool = Field(default=False, description="是否为续跑（从 interrupt 恢复）")
    action: str = Field(default="confirm", description="confirm=满意，regenerate=重试")
    feedback: Optional[str] = Field(default=None, description="用户反馈（regenerate 时填写）")
    screenshot_urls: Optional[List[str]] = Field(default=None, description="3D 截图 URL 列表（confirm 3D 模型时传）")
    sketch_url: Optional[str] = Field(default=None, description="草图 URL（可选）")


class WorkflowResponse(BaseModel):
    """LangGraph 工作流统一响应"""
    project_id: str
    status: str = Field(
        description="waiting_confirm=等待用户确认 / completed=流程完成 / error=出错"
    )
    message: str = Field(description="返回给前端的消息")
    urls: List[str] = Field(default_factory=list, description="本轮生成的资产 URL")
    current_step: Optional[str] = Field(default=None, description="当前步骤名")
    is_interrupted: bool = Field(default=False, description="是否在 confirm 节点挂起")
    data: Optional[Dict[str, Any]] = Field(default=None, description="附加数据（asset_ids / next_options 等）")
