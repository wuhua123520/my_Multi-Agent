"""LangGraph 状态定义 - LangGraph 1.x 版本"""
from datetime import datetime
from typing import Dict, Any, Optional, List
from typing_extensions import TypedDict


class ArtifactLogEntry(TypedDict):
    """产物清单条目（追加式合并，血缘可追溯）

    记录全流程每件产物及其类型与血缘（由何上游、经何节点生成）。
    产物以对象存储引用记录，二进制不入状态。
    产物清单是"任意入口、续跑、血缘回溯"三项能力的共同支撑。
    """
    asset_id: str           # 资产 ID
    asset_type: str         # 资产类型，同 AssetType 枚举
    asset_url: str          # 资产 URL（预览用）
    name: str               # 资产名称
    source_node: str        # 产生该资产的工作流节点名
    parent_asset_ids: List[str]  # 上游资产 ID 列表（血缘）
    iteration: int          # 该节点当前迭代轮次（0=首次）
    created_at: str         # ISO 时间戳
    is_current: bool        # 是否为该类型的当前最新版
    extra_data: Dict[str, Any]  # 额外数据（prompt、参数等）


class WorkflowState(TypedDict):
    """LangGraph Workflow 状态定义"""

    # ===== 项目基础 =====
    project_id: str
    db_session: Any  # SQLAlchemy Session，不进 graph 但节点需要
    requirement: Optional[str]
    message: Optional[str]
    mode: str  # "auto" | "step_by_step"

    # ===== 规划层（MainAgent 输出） =====
    target: str
    design_brief: Dict[str, Any]
    plan: Optional[Dict[str, Any]]
    steps: List[str]  # 待执行的步骤名列表
    current_step_index: int
    target_step: Optional[str]  # MainAgent 指定从哪步开始

    # ===== 资产 =====  （legacy，节点逐迁至 artifact_log）
    reference_images: List[Dict[str, Any]]
    sketch_asset_id: Optional[str]
    refined_image_asset_id: Optional[str]
    refined_image_url: Optional[str]
    model_3d_asset_id: Optional[str]
    screenshot_urls: List[str]
    display_board_asset_ids: List[str]
    product_image_asset_ids: List[str]
    poster_asset_id: Optional[str]
    ppt_outline_asset_id: Optional[str]
    ppt_asset_id: Optional[str]

    # ===== 产物清单（追加式合并 + 血缘跟踪） =====
    # PRD §7：核心产物记录，追加式写入，支持血缘回溯
    artifact_log: List[ArtifactLogEntry]

    # ===== 精细图迭代控制 =====
    refine_feedback: Optional[str]  # 用户不满意时的反馈
    refine_iteration_count: int  # 精细图迭代次数，防无限循环

    # ===== 微调分叉 =====
    fine_tune_choice: Optional[str]  # "auto" | "user_upload"

    # ===== 图生图当前提示词（供迭代） =====
    refined_image_prompt: Optional[str]

    # ===== 精细图迭代控制 =====
    refine_feedback: Optional[str]  # 用户不满意时的反馈
    refine_iteration_count: int  # 精细图迭代次数，防无限循环

    # ===== PPT 两阶段确认状态 =====
    awaiting_confirmation: Optional[str]  # 当前等待用户确认的步骤名，如 "generate_ppt_outline"

    # ===== 执行控制 =====
    regenerate_current_step: bool

    # ===== 结果 =====
    results: Dict[str, Any]
    errors: Dict[str, str]
    current_step: Optional[str]
    current_state: str  # "init"|"paused"|"processing"|"completed"|"failed"|"waiting_for_sketch"
    is_complete: bool
    error_message: Optional[str]

    # ===== Agent 执行记录 =====
    agent_runs: List[Dict[str, Any]]

    # ===== Supervisor 多智能体对话（LangGraph Supervisor 模式核心）=====
    chat_history: List[Dict[str, Any]]  # [{role: user|assistant|system|tool, content, name?}]
    supervisor_decision: Optional[Dict[str, Any]]  # 最近一次 supervisor LLM 的决策结果
    supervisor_decision_history: List[Dict[str, Any]]  # 历史决策记录，用于审计/调试


def get_initial_state(
    project_id: str,
    requirement: str = None,
    message: str = None,
    mode: str = "auto",
) -> WorkflowState:
    """构建初始状态（路由层调用，传入 db 除外）"""
    return WorkflowState(
        project_id=project_id,
        db_session=None,
        requirement=requirement,
        message=message,
        mode=mode,
        target="",
        design_brief={},
        plan=None,
        steps=[],
        current_step_index=-1,
        target_step=None,
        reference_images=[],
        sketch_asset_id=None,
        refined_image_asset_id=None,
        refined_image_url=None,
        model_3d_asset_id=None,
        screenshot_urls=[],
        display_board_asset_ids=[],
        product_image_asset_ids=[],
        poster_asset_id=None,
        ppt_outline_asset_id=None,
        ppt_asset_id=None,
        refine_feedback=None,
        refine_iteration_count=0,
        fine_tune_choice=None,
        refined_image_prompt=None,
        awaiting_confirmation=None,
        regenerate_current_step=False,
        results={},
        errors={},
        current_step=None,
        current_state="init",
        is_complete=False,
        error_message=None,
        agent_runs=[],
        artifact_log=[],
        chat_history=[],
        supervisor_decision=None,
        supervisor_decision_history=[],
    )


def build_state_from_project(
    project_id: str,
    requirement: str,
    message: str,
    mode: str,
    target: str,
    steps: List[str],
    design_brief: Dict[str, Any],
    plan: Dict[str, Any],
    target_step: Optional[str],
    reference_images: List[Dict],
    sketch_asset_id: Optional[str],
    refined_image_asset_id: Optional[str],
    model_3d_asset_id: Optional[str],
    screenshot_urls: List[str],
    product_image_asset_ids: List[str],
    regenerate_current_step: bool,
    current_step: Optional[str],
    current_step_index: int,
) -> WorkflowState:
    """从项目数据库状态构建 WorkflowState（路由层调用）"""
    return WorkflowState(
        project_id=project_id,
        db_session=None,
        requirement=requirement,
        message=message,
        mode=mode,
        target=target,
        design_brief=design_brief,
        plan=plan,
        steps=steps,
        current_step_index=current_step_index,
        target_step=target_step,
        reference_images=reference_images,
        sketch_asset_id=sketch_asset_id,
        refined_image_asset_id=refined_image_asset_id,
        refined_image_url=None,
        model_3d_asset_id=model_3d_asset_id,
        screenshot_urls=screenshot_urls,
        display_board_asset_ids=[],
        product_image_asset_ids=product_image_asset_ids,
        poster_asset_id=None,
        ppt_outline_asset_id=None,
        ppt_asset_id=None,
        refine_feedback=None,
        refine_iteration_count=0,
        fine_tune_choice=None,
        refined_image_prompt=None,
        awaiting_confirmation=None,
        regenerate_current_step=regenerate_current_step,
        results={},
        errors={},
        current_step=current_step,
        current_state="init",
        is_complete=False,
        error_message=None,
        agent_runs=[],
        artifact_log=[],
        chat_history=[],
        supervisor_decision=None,
        supervisor_decision_history=[],
    )


# ==================== 产物清单操作函数 ====================
# PRD §7：追加式合并，血缘跟踪，支持任意入口、续跑、血缘回溯


def _make_entry(
    asset_id: str,
    asset_type: str,
    asset_url: str,
    name: str,
    source_node: str,
    parent_asset_ids: List[str],
    iteration: int,
    extra_data: Optional[Dict[str, Any]] = None,
) -> ArtifactLogEntry:
    """构造一个产物条目。"""
    return ArtifactLogEntry(
        asset_id=asset_id,
        asset_type=asset_type,
        asset_url=asset_url,
        name=name,
        source_node=source_node,
        parent_asset_ids=parent_asset_ids,
        iteration=iteration,
        created_at=datetime.utcnow().isoformat(),
        is_current=True,
        extra_data=extra_data or {},
    )


def append_artifact(
    log: List[ArtifactLogEntry],
    entry: ArtifactLogEntry,
) -> List[ArtifactLogEntry]:
    """
    追加产物条目，同时将同类型旧条目标记为非 current（追加式合并）。

    Args:
        log: 当前产物清单
        entry: 新产物条目

    Returns:
        更新后的产物清单
    """
    for e in log:
        if e["asset_type"] == entry["asset_type"]:
            e["is_current"] = False
    return log + [entry]


def get_current_artifact(
    log: List[ArtifactLogEntry],
    asset_type: str,
) -> Optional[ArtifactLogEntry]:
    """获取某类型的当前最新版产物。"""
    for e in reversed(log):
        if e["asset_type"] == asset_type and e["is_current"]:
            return e
    return None


def get_artifact_by_id(
    log: List[ArtifactLogEntry],
    asset_id: str,
) -> Optional[ArtifactLogEntry]:
    """按 asset_id 查询产物。"""
    for e in log:
        if e["asset_id"] == asset_id:
            return e
    return None


def get_ancestors(
    log: List[ArtifactLogEntry],
    asset_id: str,
    visited: Optional[set] = None,
) -> List[ArtifactLogEntry]:
    """
    回溯某产物的血缘祖先。
    用于：展示"这张展板图是怎么来的"、任意入口时判断前置产物是否存在。
    """
    if visited is None:
        visited = set()
    entry = get_artifact_by_id(log, asset_id)
    if entry is None:
        return []
    ancestors = []
    for parent_id in entry["parent_asset_ids"]:
        if parent_id in visited:
            continue
        visited.add(parent_id)
        parent = get_artifact_by_id(log, parent_id)
        if parent:
            ancestors.append(parent)
            ancestors.extend(get_ancestors(log, parent_id, visited))
    return ancestors


def get_latest_iteration(
    log: List[ArtifactLogEntry],
    asset_type: str,
) -> int:
    """获取某类型当前最高迭代轮次。"""
    return max(
        (e["iteration"] for e in log if e["asset_type"] == asset_type),
        default=-1,
    )


def entry_to_dict(entry: ArtifactLogEntry) -> Dict[str, Any]:
    """产物条目转字典（兼容旧 legacy 字段格式）。"""
    return {
        "id": entry["asset_id"],
        "asset_type": entry["asset_type"],
        "file_url": entry["asset_url"],
        "name": entry["name"],
        "source_node": entry["source_node"],
        "parent_asset_ids": entry["parent_asset_ids"],
        "iteration": entry["iteration"],
        "created_at": entry["created_at"],
        "is_current": entry["is_current"],
        "extra_data": entry["extra_data"],
    }
