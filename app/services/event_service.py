"""事件日志服务"""
import uuid
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any
from sqlalchemy.orm import Session
from app.models.db import ProjectEvent

logger = logging.getLogger(__name__)


# SSE 事件的"听众"分类：
#   - user    ：需要展示给终端用户看的对话/进度（例如助手追问、生成完成、出错提示）
#   - system  ：纯后端执行轨迹，仅供调试/审计（agent_start、state_change、user_action 记账等）
# 前端按 audience 过滤：只渲染 user 事件，避免把"项目已创建：机器人"这类流水账当成助手消息画出来。
AUDIENCE_USER = "user"
AUDIENCE_SYSTEM = "system"


USER_FACING_TOOLS = {"text2image", "image_to_image", "model_3d", "ppt", "sketch_to_image", "product_image"}


def _flatten_agent_urls(result: Dict[str, Any]) -> List[str]:
    """
    把 tool_results 里的 image_url / file_url / url 全拍平成顶层 urls[] 列表。
    前端拿 url 不需要再钻 4 层。
    """
    urls: List[str] = []
    if not isinstance(result, dict):
        return urls

    # 1. 老格式: result["tool_results"][tool_name]["image_url"/"file_url"/"url"]
    tool_results = result.get("tool_results") or {}
    if isinstance(tool_results, dict):
        for tool_name, tool_out in tool_results.items():
            if not isinstance(tool_out, dict):
                continue
            url = tool_out.get("image_url") or tool_out.get("file_url") or tool_out.get("url")
            if url:
                urls.append(url)

    # 2. 直接挂在 result 顶层
    for key in ("image_url", "file_url", "url", "output_url", "model_url"):
        v = result.get(key)
        if isinstance(v, str) and v:
            urls.append(v)
        elif isinstance(v, list):
            urls.extend([u for u in v if isinstance(u, str)])

    # 去重保序
    seen = set()
    return [u for u in urls if not (u in seen or seen.add(u))]


class EventService:
    """事件日志服务"""

    @staticmethod
    def create_event(
        db: Session,
        project_id: str,
        event_type: str,
        message: str,
        data: Optional[Dict[str, Any]] = None,
        audience: Optional[str] = None,
    ) -> ProjectEvent:
        """创建事件日志
        audience:
          - "user"   → 展示给最终用户
          - "system" → 仅供后端审计/调试，前端应忽略
          - None     → 根据 event_type 自动推断（默认 user 友好类型，其他 system）
        """
        resolved_audience = audience or EventService._default_audience(event_type)
        event = ProjectEvent(
            id=str(uuid.uuid4()),
            project_id=project_id,
            event_type=event_type,
            message=message,
            data={**(data or {}), "audience": resolved_audience},
        )
        db.add(event)
        db.commit()
        db.refresh(event)
        logger.info(f"项目 {project_id} 事件: [{event_type}] audience={resolved_audience} {message}")
        return event

    @staticmethod
    def _default_audience(event_type: str) -> str:
        """事件类型 → 默认听众分类"""
        # 这些类型面向用户：对话/追问、完成、出错提示，以及每个生成步骤的开始/完成/阻塞通知
        user_facing = {
            "intent_clarify",
            "intent_done",
            "workflow_waiting",
            "workflow_complete",
            "workflow_error",
            "step_start",       # "参考图生成中…" 等
            "step_complete",     # "[参考图] 已生成"
            "step_blocked",      # "缺少素材"
            "step_paused",      # 步骤暂停等待确认
            "clarify",
            "done",
        }
        return AUDIENCE_USER if event_type in user_facing else AUDIENCE_SYSTEM

    @staticmethod
    def get_events(db: Session, project_id: str, limit: int = 100) -> List[ProjectEvent]:
        """获取项目的事件日志"""
        return db.query(ProjectEvent).filter(
            ProjectEvent.project_id == project_id
        ).order_by(ProjectEvent.created_at.desc()).limit(limit).all()

    @staticmethod
    def log_agent_start(db: Session, project_id: str, agent_name: str, step_name: Optional[str] = None):
        """记录Agent开始执行（系统内部，不展示给用户）"""
        message = f"{agent_name} 开始执行"
        if step_name:
            message += f" - {step_name}"
        return EventService.create_event(
            db, project_id, "agent_start", message,
            {"agent_name": agent_name, "step_name": step_name},
            audience=AUDIENCE_SYSTEM,
        )

    @staticmethod
    def log_agent_complete(
        db: Session,
        project_id: str,
        agent_name: str,
        result: Dict[str, Any],
        step_name: Optional[str] = None,
    ):
        """
        记录 Agent 执行完成。

        - 拍平 URL 到顶层 `urls[]`，前端直接 `event.payload.urls[0]` 拿
        - 标记 `audience=user`，确保前端 SSE 流能收到
        - 同时保留 `tool_results` 原始结构（前端可选使用）

        示例输出 payload：
          {
            "audience": "user",
            "agent_name": "reference",
            "step_name": "generate_reference",
            "urls": ["https://oss.../ref1.jpg"],
            "tool_results": {...}
          }
        """
        urls = _flatten_agent_urls(result)
        resolved_step = step_name or (result or {}).get("step_name")

        data: Dict[str, Any] = {
            "agent_name": agent_name,
            "step_name": resolved_step,
            "urls": urls,
        }
        # 保留原始 tool_results（兼容老前端 + 后端调试）
        if isinstance(result, dict) and "tool_results" in result:
            data["tool_results"] = result["tool_results"]
        if isinstance(result, dict) and "result_summary" in result:
            data["result_summary"] = str(result["result_summary"])[:500]

        return EventService.create_event(
            db,
            project_id,
            "agent_complete",
            f"{agent_name} 执行完成",
            data,
            audience=AUDIENCE_USER,  # ★ 关键：让前端能收到
        )

    @staticmethod
    def log_agent_error(db: Session, project_id: str, agent_name: str, error: str):
        """记录Agent执行错误（系统内部，不展示给用户）"""
        return EventService.create_event(
            db, project_id, "agent_error",
            f"{agent_name} 执行失败: {error}",
            {"agent_name": agent_name, "error": error},
            audience=AUDIENCE_SYSTEM,
        )

    @staticmethod
    def log_state_change(db: Session, project_id: str, old_state: str, new_state: str):
        """记录状态变更（系统内部，不展示给用户）"""
        return EventService.create_event(
            db, project_id, "state_change",
            f"状态从 {old_state} 变为 {new_state}",
            {"old_state": old_state, "new_state": new_state},
            audience=AUDIENCE_SYSTEM,
        )

    @staticmethod
    def log_user_action(db: Session, project_id: str, action: str, details: Optional[Dict] = None):
        """记录用户操作（系统内部记账，不展示给用户）"""
        return EventService.create_event(
            db, project_id, "user_action",
            f"用户操作: {action}",
            {"action": action, "details": details or {}},
            audience=AUDIENCE_SYSTEM,
        )

    @staticmethod
    def log_step_confirm(db: Session, project_id: str, step_name: str):
        """记录步骤确认（系统内部记账）"""
        return EventService.create_event(
            db, project_id, "step_confirm",
            f"用户确认继续执行: {step_name}",
            {"step_name": step_name},
            audience=AUDIENCE_SYSTEM,
        )

    @staticmethod
    def log_step_retry(db: Session, project_id: str, step_name: str, adjustment: Optional[str] = None):
        """记录步骤重试（系统内部记账）"""
        message = f"用户要求重试: {step_name}"
        if adjustment:
            message += f"，调整意见: {adjustment}"
        return EventService.create_event(
            db, project_id, "step_retry",
            message,
            {"step_name": step_name, "adjustment": adjustment},
            audience=AUDIENCE_SYSTEM,
        )

    # ========== SSE 轮询辅助 ==========

    @staticmethod
    def poll_new_events(db: Session, project_id: str, last_event_id: Optional[str] = None, timeout: int = 30) -> List[ProjectEvent]:
        """
        轮询新事件（用于 SSE 长轮询）。

        Args:
            db: 数据库会话
            project_id: 项目ID
            last_event_id: 上次已知的最新事件ID（传 None 则从最新往前查）
            timeout: 超时时间（秒），超过此时间无新事件则返回空列表

        Returns:
            新事件列表（按时间升序）
        """
        import time
        start = time.time()
        while time.time() - start < timeout:
            query = db.query(ProjectEvent).filter(
                ProjectEvent.project_id == project_id
            )
            if last_event_id:
                query = query.filter(ProjectEvent.id > last_event_id)
            events = query.order_by(ProjectEvent.created_at.asc()).all()
            if events:
                return events
            db.expire_all()
            time.sleep(0.5)
        return []

    @staticmethod
    def get_latest_event_id(db: Session, project_id: str) -> Optional[str]:
        """获取项目的最新事件ID"""
        event = db.query(ProjectEvent).filter(
            ProjectEvent.project_id == project_id
        ).order_by(ProjectEvent.created_at.desc()).first()
        return event.id if event else None

    # ========== Supervisor 多智能体对话历史 ==========

    # user 角色触发的事件类型（用户输入）
    _USER_EVENT_TYPES = {
        "user_action",          # submit_requirement, upload_sketch, retry_step ...
        "user_message",         # 通用用户消息（如果以后引入）
        "user_confirm",         # 用户在 confirm 节点的确认
    }

    # assistant 角色触发的事件类型（系统对用户的回复）
    _ASSISTANT_EVENT_TYPES = {
        "intent_clarify",
        "intent_done",
        "step_start",
        "step_complete",
        "step_blocked",
        "step_paused",
        "clarify",
        "done",
        "workflow_waiting",
        "workflow_complete",
        "workflow_error",
    }

    @staticmethod
    def get_chat_history(
        db: Session,
        project_id: str,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """
        从 ProjectEvent 表中装配 LangGraph Supervisor 用的 chat_history。

        返回格式（与 OpenAI messages 兼容）：
            [
                {"role": "user",      "content": "...", "name": "...", "created_at": "..."},
                {"role": "assistant", "content": "...", "name": "...", "created_at": "..."},
                ...
            ]

        装配规则：
        - event_type ∈ _USER_EVENT_TYPES → role=user
        - event_type ∈ _ASSISTANT_EVENT_TYPES → role=assistant
        - 其他（agent_start/agent_complete/state_change 等纯系统事件）→ 跳过
        - 按 created_at 升序，取最近 limit 条

        Args:
            db: 数据库会话
            project_id: 项目 ID
            limit: 最多返回的消息数

        Returns:
            按时间正序的 chat_history 列表（最近的 limit 条）
        """
        # 取最近 N 条事件（按时间倒序取，再反转成时间正序）
        events = db.query(ProjectEvent).filter(
            ProjectEvent.project_id == project_id
        ).order_by(ProjectEvent.created_at.desc()).limit(limit * 3).all()
        # 反转成正序
        events = list(reversed(events))

        chat_history: List[Dict[str, Any]] = []
        for ev in events:
            data = ev.data or {}
            audience = data.get("audience", "")

            # 决定 role
            if ev.event_type in EventService._USER_EVENT_TYPES:
                role = "user"
            elif ev.event_type in EventService._ASSISTANT_EVENT_TYPES or audience == AUDIENCE_USER:
                role = "assistant"
            else:
                # 纯系统事件（agent_start/state_change 等）→ 跳过
                continue

            # 提取 user_action 的具体内容（从 details 里取）
            content = ev.message
            if ev.event_type == "user_action":
                details = data.get("details") or {}
                # 优先取 details 里的 message/requirement/feedback，否则用 message
                content = (
                    details.get("message")
                    or details.get("requirement")
                    or details.get("feedback")
                    or details.get("adjustment")
                    or ev.message
                )

            chat_history.append({
                "role": role,
                "content": content,
                "name": data.get("agent_name") or ev.event_type,
                "event_type": ev.event_type,
                "created_at": ev.created_at.isoformat() if ev.created_at else None,
            })

            if len(chat_history) >= limit:
                break

        logger.debug(f"[EventService.get_chat_history] project={project_id} 返回 {len(chat_history)} 条")
        return chat_history
