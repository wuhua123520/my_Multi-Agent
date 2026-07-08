"""MainAgent - 主智能体统一调度入口

职责：
- 意图识别（单步）
- 完整分析（LLM 一次调用返回 design_brief + target + plan）
- 目标判断、计划生成
- 根据意图或计划 dispatch 到子 Agent
"""
import logging
import json
import re
import random
from typing import Dict, Any, Optional, List
from sqlalchemy.orm import Session

from app.models.db import TargetType
from app.models.schemas import ExecutionPlan, PlanStep
from app.llm import (
    get_llm_client,
    LLMConfigurationError,
    MAIN_AGENT_INTENT_PROMPT,
    MAIN_AGENT_UNIFIED_PROMPT,
    SUPERVISOR_DECISION_PROMPT,
    CompleteAnalysisSchema,
    FOLLOW_UP_PROMPT_TEMPLATE,
    FOLLOW_UP_OUTPUT_FORMAT_LAST,
    FOLLOW_UP_OUTPUT_FORMAT_NON_LAST,
    FOLLOW_UP_FIXED_QUESTIONS,
    FOLLOW_UP_LAST_STEP_RULE,
    FOLLOW_UP_NON_LAST_STEP_RULE,
)

logger = logging.getLogger(__name__)

# 引用 langgraph_workflow 里的常量（最大迭代次数，防止 supervisor 决策导致无限迭代）
try:
    from app.graph.langgraph_workflow import REFINE_MAX_ITERATIONS
except ImportError:
    REFINE_MAX_ITERATIONS = 3


# ========== 意图识别结果（统一版）==========


class IntentAction:
    """
    统一版意图识别结果（对话模式）

    字段说明：
    - action: clarify(追问槽位) | confirm(确认) | regenerate(重跑) |
              skip(跳过) | replan(重新规划) | dispatch(调度子智能体) | done(完成)
    - reply: 返回给用户的消息（自然语言）
    - slot: 追问的槽位名
    - clarification_question: 追问的具体问题
    - target_step: 要调度的子智能体步骤名
    - feedback: 重新生成时的用户调整反馈
    - skip_step: 被跳过的步骤
    - resume: 是否为恢复执行（confirm 场景）
    """

    def __init__(
        self,
        action: str,
        reasoning: str = "",
        reply: str = "",
        slot: Optional[str] = None,
        clarification_question: Optional[str] = None,
        target_step: Optional[str] = None,
        feedback: Optional[str] = None,
        skip_step: Optional[str] = None,
        resume: bool = False,
        extracted_product_type: Optional[str] = None,
    ):
        self.action = action
        self.reasoning = reasoning
        self.reply = reply
        self.slot = slot
        self.clarification_question = clarification_question
        self.target_step = target_step
        self.feedback = feedback
        self.skip_step = skip_step
        self.resume = resume
        self.extracted_product_type = extracted_product_type

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "reasoning": self.reasoning,
            "reply": self.reply,
            "slot": self.slot,
            "clarification_question": self.clarification_question,
            "target_step": self.target_step,
            "feedback": self.feedback,
            "skip_step": self.skip_step,
            "resume": self.resume,
            "extracted_product_type": self.extracted_product_type,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IntentAction":
        return cls(
            action=data.get("action", "reply"),
            reasoning=data.get("reasoning", ""),
            reply=data.get("reply", ""),
            slot=data.get("slot"),
            clarification_question=data.get("clarification_question"),
            target_step=data.get("target_step"),
            feedback=data.get("feedback"),
            skip_step=data.get("skip_step"),
            resume=data.get("resume", False),
            extracted_product_type=data.get("extracted_product_type"),
        )

    @classmethod
    def from_llm_json(cls, content: str) -> "IntentAction":
        """从 LLM 返回的 JSON 字符串解析"""
        try:
            json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                data = json.loads(content)
            return cls.from_dict(data)
        except (json.JSONDecodeError, Exception):
            # 兜底：正则提取
            return cls._fallback_parse(content)

    @classmethod
    def _fallback_parse(cls, content: str) -> "IntentAction":
        """JSON 解析失败时的兜底解析"""
        # 尝试正则提取关键字段
        action_m = re.search(r'"action"\s*:\s*"([^"]+)"', content)
        reply_m = re.search(r'"reply"\s*:\s*"([^"]*)"', content)
        target_m = re.search(r'"target_step"\s*:\s*"([^"]*)"', content)
        slot_m = re.search(r'"slot"\s*:\s*"([^"]*)"', content)

        return cls(
            action=action_m.group(1) if action_m else "clarify",
            reply=reply_m.group(1) if reply_m else "抱歉，我无法理解您的意思，请重新描述一下。",
            target_step=target_m.group(1) if target_m and target_m.group(1) else None,
            slot=slot_m.group(1) if slot_m and slot_m.group(1) else None,
        )


class IntentResult:
    """意图识别结果（单步）"""
    def __init__(
        self,
        intent: str,
        reasoning: str,
        message: str,
        skip_reference: bool = False,
        regenerate: bool = False,
        continue_step: bool = False,
    ):
        self.intent = intent
        self.reasoning = reasoning
        self.message = message
        self.skip_reference = skip_reference
        self.regenerate = regenerate
        self.continue_step = continue_step

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "IntentResult":
        return cls(
            intent=data.get("intent", "reply"),
            reasoning=data.get("reasoning", ""),
            message=data.get("message", ""),
            skip_reference=data.get("skip_reference", False),
            regenerate=data.get("regenerate", False),
            continue_step=data.get("continue_step", False),
        )


# ========== 步骤映射 ==========

STEP_AGENT_MAP = {
    "generate_refined_image": "refined_image",
    "generate_3d_model": "model_3d",
    "generate_display_board": "display_board",
    "generate_product_image": "product_image",
    "generate_ppt_outline": "ppt",
    "generate_ppt": "ppt",
}

# 每个 step 对应调 ProductImageAgent 时传的 source（仅对 product_image 类 step 有意义）
STEP_PRODUCT_IMAGE_SOURCE = {
    "generate_product_image": "product_image",
}

STEP_DESC_MAP = {
    "generate_refined_image": "生成精细效果图",
    "generate_3d_model": "生成3D模型",
    "generate_display_board": "生成展板图",
    "generate_product_image": "生成产品图",
    "generate_ppt_outline": "生成PPT大纲",
    "generate_ppt": "生成PPT",
}

# 全量步骤顺序（主链路：草图必选 → 效果图 → 3D → 展板 → 产品图 → PPT大纲 → PPT）
FULL_STEP_SEQUENCE = [
    "generate_refined_image",
    "generate_3d_model",
    "generate_display_board",
    "generate_product_image",
    "generate_ppt_outline",
    "generate_ppt",
]

# 路由层 STEP_SEQUENCE
STEP_SEQUENCE = [
    "generate_refined_image",
    "generate_3d_model",
    "generate_display_board",
    "generate_product_image",
    "generate_ppt_outline",
    "generate_ppt",
]

# 每个步骤对应的"下一步要做什么"
NEXT_STEP_DESC_MAP = {
    "generate_refined_image": "基于精细效果图生成 3D 模型",
    "generate_3d_model": "基于 3D 模型生成展板图",
    "generate_display_board": "基于展板图生成产品图",
    "generate_product_image": "基于产品图生成 PPT",
    "generate_ppt_outline": "基于大纲生成完整 PPT",
    "generate_ppt": None,  # 最后一步，无下一步
}

# step → agent 反向映射（让 supervisor 在 awaiting 时知道下一步派哪个 agent）
STEP_TO_AGENT: Dict[str, str] = {
    "generate_refined_image": "refined_image_agent",
    "generate_3d_model": "model_3d_agent",
    "generate_display_board": "display_board_agent",
    "generate_product_image": "product_image_agent",
    "generate_ppt_outline": "ppt_agent",
    "generate_ppt": "ppt_agent",
}


class MainAgent:
    """
    主智能体 - 统一调度入口

    职责：
    - 用 LLM 分析用户消息意图（基于 WorkflowState）
    - 完整分析（design_brief + target + plan）一次 LLM 调用
    - 目标判断、计划生成、验证、下一步推断
    - 根据意图/计划 dispatch 到子 Agent
    """

    # 目标关键词映射（按优先级排序，精确匹配优先）
    TARGET_KEYWORDS = {
        TargetType.TO_PPT.value: [
            "ppt", "PPT", "介绍材料", "演示文稿", "生成PPT",
            "生成介绍", "生成演示", "产品介绍",
        ],
        TargetType.TO_PRODUCT_IMAGE.value: [
            "产品图", "渲染图", "效果图", "产品渲染",
            "生成产品图", "生成渲染图", "生成效果图",
        ],
        TargetType.TO_3D.value: [
            "3d", "3D", "三维", "立体", "模型",
            "生成3d", "生成3D", "生成三维", "生成立体",
        ],
    }

    # 执行计划模板（LLM 计划的后备）
    PLAN_TEMPLATES = {
        TargetType.TO_REFINED_IMAGE.value: [
            PlanStep(step_name="generate_refined_image", agent_name="refined_image", description="生成精细效果图"),
        ],
        TargetType.TO_3D.value: [
            PlanStep(step_name="generate_refined_image", agent_name="refined_image", description="生成精细效果图"),
            PlanStep(step_name="generate_3d_model", agent_name="model_3d", description="生成3D模型"),
        ],
        TargetType.TO_DISPLAY_BOARD.value: [
            PlanStep(step_name="generate_refined_image", agent_name="refined_image", description="生成精细效果图"),
            PlanStep(step_name="generate_3d_model", agent_name="model_3d", description="生成3D模型"),
            PlanStep(step_name="generate_display_board", agent_name="display_board", description="生成展板图"),
        ],
        TargetType.TO_PRODUCT_IMAGE.value: [
            PlanStep(step_name="generate_refined_image", agent_name="refined_image", description="生成精细效果图"),
            PlanStep(step_name="generate_3d_model", agent_name="model_3d", description="生成3D模型"),
            PlanStep(step_name="generate_display_board", agent_name="display_board", description="生成展板图"),
            PlanStep(step_name="generate_product_image", agent_name="product_image", description="生成产品图"),
        ],
        TargetType.TO_PPT.value: [
            PlanStep(step_name="generate_refined_image", agent_name="refined_image", description="生成精细效果图"),
            PlanStep(step_name="generate_3d_model", agent_name="model_3d", description="生成3D模型"),
            PlanStep(step_name="generate_display_board", agent_name="display_board", description="生成展板图"),
            PlanStep(step_name="generate_product_image", agent_name="product_image", description="生成产品图"),
            PlanStep(step_name="generate_ppt_outline", agent_name="ppt", description="生成产品介绍PPT"),
        ],
    }

    # ========== 统一意图识别（对话模式 - 单 prompt）==========

    @classmethod
    async def analyze_intent_with_context(
        cls,
        message: str,
        state: Dict[str, Any],
    ) -> IntentAction:
        """
        统一版意图识别（对话模式）。

        一个 prompt 承载：槽位追问 + 意图识别 + 子智能体调度。

        Args:
            message: 用户消息
            state: 当前 WorkflowState

        Returns:
            IntentAction: 结构化意图 + 回复消息
        """
        has_reference = bool(state.get("reference_images"))
        has_sketch = state.get("sketch_asset_id") is not None
        has_refined_image = bool(state.get("refined_image_asset_id"))
        has_3d_model = bool(state.get("model_3d_asset_id"))
        workflow_state = state.get("current_state", "init")
        product_type = state.get("product_type") or ""
        history = state.get("history") or ""
        current_step = state.get("last_completed_step") or "None"

        prompt = MAIN_AGENT_UNIFIED_PROMPT \
            .replace("{has_reference}", str(has_reference)) \
            .replace("{has_sketch}", str(has_sketch)) \
            .replace("{has_refined_image}", str(has_refined_image)) \
            .replace("{has_3d_model}", str(has_3d_model)) \
            .replace("{workflow_state}", workflow_state) \
            .replace("{product_type}", product_type) \
            .replace("{history}", history) \
            .replace("{current_step}", current_step) \
            .replace("{message}", message)

        try:
            llm = get_llm_client()
            response = await llm.generate(prompt)
            content = response.get("content", "")
            logger.info(f"[main_agent] 统一意图识别 LLM 返回: {content[:200]}")

            intent = IntentAction.from_llm_json(content)
            logger.info(f"[main_agent] 意图: action={intent.action}, target_step={intent.target_step}, "
                        f"reply={intent.reply[:50] if intent.reply else ''}")
            return intent

        except LLMConfigurationError as e:
            logger.warning(f"[main_agent] LLM 未配置，降级规则匹配: {e}")
            return cls._rule_based_intent_action(message, state)
        except Exception as e:
            logger.error(f"[main_agent] 意图识别失败: {e}")
            return cls._rule_based_intent_action(message, state)

    @classmethod
    def _rule_based_intent_action(cls, message: str, state: Dict[str, Any]) -> IntentAction:
        """
        基于规则的意图识别（完全覆盖设计工坊链路）。
        规则按优先级：确认/继续 > 重新生成 > 图片用途指定 > 缺产品追问 > 自动调度 > 完成。

        主链路：草图(必选) → 效果图 → 3D → 展板图 → 产品图 → PPT大纲 → PPT
        """
        has_sketch = state.get("sketch_asset_id") is not None
        has_refined_image = bool(state.get("refined_image_asset_id"))
        has_3d_model = bool(state.get("model_3d_asset_id"))
        has_display_board = bool(state.get("display_board_asset_id"))
        has_product_image = bool(state.get("product_image_asset_ids"))
        has_ppt = bool(state.get("ppt_asset_id"))
        msg_lower = message.lower().strip()

        # 确认/继续
        confirm_kw = ["可以", "行", "好的", "继续", "下一步", "确认", "ok", "确定", "好"]
        if any(kw in msg_lower for kw in confirm_kw):
            if has_ppt:
                return IntentAction(action="confirm", reasoning="用户确认，完成PPT",
                                    reply="好的，PPT 已完成。",
                                    target_step="generate_ppt", resume=True)
            if has_product_image:
                return IntentAction(action="confirm", reasoning="用户确认，继续生成PPT",
                                    reply="好的，我将继续生成PPT。",
                                    target_step="generate_ppt_outline", resume=True)
            if has_display_board:
                return IntentAction(action="confirm", reasoning="用户确认，继续生成产品图",
                                    reply="好的，我将继续生成产品图。",
                                    target_step="generate_product_image", resume=True)
            if has_3d_model:
                return IntentAction(action="confirm", reasoning="用户确认，继续生成展板图",
                                    reply="好的，先生成展板图。",
                                    target_step="generate_display_board", resume=True)
            if has_refined_image:
                return IntentAction(action="confirm", reasoning="用户确认，继续生成3D",
                                    reply="好的，我将继续生成3D模型。",
                                    target_step="generate_3d_model", resume=True)
            return IntentAction(action="clarify", slot="product_type",
                                reasoning="无资产，无法确认",
                                reply="好的，请问您想生成什么产品的设计方案？")

        # 重新生成/调整
        regen_kw = ["重新生成", "再来", "换个", "改一下", "调整", "换种"]
        if any(kw in msg_lower for kw in regen_kw):
            if has_ppt:
                return IntentAction(action="regenerate", reasoning="用户要求重跑PPT",
                                    reply="好的，我会重新生成PPT。",
                                    target_step="generate_ppt", feedback=message)
            if has_product_image:
                return IntentAction(action="regenerate", reasoning="用户要求重跑产品图",
                                    reply="好的，我会重新生成产品图。",
                                    target_step="generate_product_image", feedback=message)
            if has_display_board:
                return IntentAction(action="regenerate", reasoning="用户要求重跑展板图",
                                    reply="好的，我会重新生成展板图。",
                                    target_step="generate_display_board", feedback=message)
            if has_3d_model:
                return IntentAction(action="regenerate", reasoning="用户要求重跑3D",
                                    reply="好的，我会重新生成3D模型。",
                                    target_step="generate_3d_model", feedback=message)
            if has_refined_image:
                return IntentAction(action="regenerate", reasoning="用户要求重跑效果图",
                                    reply="好的，我会根据反馈重新生成效果图。",
                                    target_step="generate_refined_image", feedback=message)
            return IntentAction(action="dispatch", reasoning="无资产可重跑，从头开始",
                                reply="好的，我将从头开始生成。",
                                target_step="generate_refined_image")

        # 图片用途指定（草图/参考图/效果图）
        img_kw = ["上传", "发了", "收到", "图片", "图"]
        if any(kw in msg_lower for kw in img_kw):
            return IntentAction(action="clarify", slot="image_usage",
                                reasoning="用户上传了图但没说用途",
                                reply="已收到图片。请问您希望我把这张图作为什么使用？作为草图、参考图，还是直接作为效果图来使用？",
                                clarification_question="请问这张图是作为草图、参考图，还是直接作为效果图来使用？")

        # 跳过参考图
        skip_ref_kw = ["不要参考图", "跳过参考图", "跳过这步"]
        if any(kw in msg_lower for kw in skip_ref_kw):
            if has_sketch:
                return IntentAction(action="skip", reasoning="跳过参考图，直接用草图生成效果图",
                                    reply="好的，我将跳过参考图步骤。",
                                    skip_step="generate_reference", target_step="generate_refined_image")
            return IntentAction(action="clarify", slot="product_type",
                                reasoning="无草图，跳过后无法继续",
                                reply="好的，跳过参考图。但目前没有草图，请先上传草图。")

        # 缺产品类型追问
        product_kw = ["沙发", "椅子", "桌子", "灯", "柜", "床", "茶几", "柜子", "台灯"]
        if not any(kw in msg_lower for kw in product_kw) and not has_sketch and not has_refined_image:
            return IntentAction(action="clarify", slot="product_type",
                                reasoning="用户没说产品类型",
                                reply="好的，我可以帮您设计方案。请问您想生成什么类型的产品？比如沙发、椅子、桌子、灯具等。",
                                clarification_question="请问您想生成什么类型的产品？")

        # 自动调度：根据已有资产推进
        if has_ppt:
            return IntentAction(action="done", reasoning="PPT已生成，流程完成",
                                reply="产品介绍PPT已生成完成！")

        if has_product_image:
            return IntentAction(action="dispatch", reasoning="有产品图，生成PPT",
                                reply="好的，我将为您生成产品介绍PPT。",
                                target_step="generate_ppt_outline")

        if has_display_board:
            return IntentAction(action="dispatch", reasoning="有展板图，生成产品图",
                                reply="好的，我将基于展板图生成产品图。",
                                target_step="generate_product_image")

        if has_3d_model:
            return IntentAction(action="dispatch", reasoning="有3D模型，生成展板图",
                                reply="好的，我将基于3D模型生成展板图。",
                                target_step="generate_display_board")

        if has_refined_image:
            return IntentAction(action="dispatch", reasoning="有效果图，生成3D",
                                reply="好的，我将基于效果图生成3D模型。",
                                target_step="generate_3d_model")

        if has_sketch:
            return IntentAction(action="dispatch", reasoning="有草图，生成效果图",
                                reply="好的，我将基于草图生成精细效果图。",
                                target_step="generate_refined_image")

        # 什么都没有 → 请上传草图
        return IntentAction(action="clarify", slot="sketch_upload",
                            reasoning="无草图，需要上传草图",
                            reply="请先上传您的手绘草图，这是生成效果图的基础。",
                            clarification_question="请上传您的手绘草图")

        if "这是参考图" in msg_lower or "上传参考图" in msg_lower:
            return IntentAction(action="dispatch", reasoning="用户指定图片为参考图，走参考图链路",
                               reply="好的，我会参考这张图的风格和方向生成效果图，再生成3D模型。",
                               target_step="generate_refined_image")

        # 第8行："这是草图"
        if "这是草图" in msg_lower or ("上传草图" in msg_lower and "不是" not in msg_lower):
            return IntentAction(action="dispatch", reasoning="用户指定图片为草图，走草图链路",
                               reply="好的，我将根据草图生成效果图，再生成3D模型。",
                               target_step="generate_refined_image")

        # 第10行："这是效果图"
        if "这是效果图" in msg_lower or "这是最终效果" in msg_lower:
            return IntentAction(action="clarify", slot="direct_3d",
                               reasoning="用户说图是效果图，询问是否直接建模",
                               reply="好的，这张图可以作为效果图使用。是否直接基于它生成3D模型？",
                               clarification_question="是否直接基于这张效果图生成3D模型？")

        # 第11行："直接按这个生成3D"
        if "直接按这个生成" in msg_lower or "直接生成3d" in msg_lower or "直接生成3D" in msg_lower:
            return IntentAction(action="dispatch", reasoning="用户要求直接建模",
                               reply="好的，我将基于这张图直接生成3D模型。",
                               target_step="generate_3d_model")

        # 第19行：切换目标
        switch_kw = ["不要", "换成", "改做", "改成", "换成一个"]
        if any(kw in msg_lower for kw in switch_kw):
            return IntentAction(action="replan", reasoning="用户切换目标，重新规划",
                               reply="好的，您的目标已变更。我将根据新的目标重新规划生成流程。")

        product_kw = ["沙发", "椅子", "桌子", "灯", "柜", "床", "茶几", "柜子", "台灯"]
        has_product = any(kw in msg_lower for kw in product_kw)

        # 第3行：没说产品类型
        if not has_product:
            if not has_reference and not has_refined_image and not has_3d_model:
                return IntentAction(
                    action="clarify", slot="product_type",
                    reasoning="用户没说产品类型",
                    reply="好的，我可以帮您生成3D模型。请问您想生成什么类型的产品？比如沙发、椅子、桌子、灯具等。",
                    clarification_question="请问您想生成什么类型的产品？"
                )
            return IntentAction(
                action="clarify", slot="product_type",
                reasoning="用户没说产品类型",
                reply="请问您想生成什么类型的产品？",
                clarification_question="请问您想生成什么类型的产品？"
            )

        # 第2/5行：有产品类型，无参照
        if not has_reference and not has_refined_image and not has_3d_model:
            return IntentAction(
                action="clarify", slot="reference_source",
                reasoning="产品类型明确，但没有参照，需要询问来源",
                reply="好的，目前没有参考图或草图作为参照。您希望我先生成参考图，还是您上传草图？",
                clarification_question="好的，目前没有参考图或草图作为参照。您希望我先生成参考图，还是您上传草图？"
            )

        # 第6/7行：上传了图但没说用途
        img_kw = ["上传", "发了", "收到", "图片", "图"]
        if any(kw in msg_lower for kw in img_kw):
            return IntentAction(
                action="clarify", slot="image_usage",
                reasoning="用户上传了图但没说用途",
                reply="已收到图片。请问您希望我把这张图作为什么使用？",
                clarification_question="请问这张图是作为参考图还是草图？"
            )

        # 自动调度：有参照但缺后续步骤
        if has_reference and not has_refined_image:
            return IntentAction(
                action="dispatch", reasoning="有参考图，自动调度生成效果图",
                reply="好的，我将基于参考图生成精细效果图。",
                target_step="generate_refined_image"
            )

        if has_refined_image and not has_3d_model:
            return IntentAction(
                action="dispatch", reasoning="有效果图，自动调度生成3D模型",
                reply="好的，我将基于效果图生成3D模型。",
                target_step="generate_3d_model"
            )

        # 第18行：3D已完成
        if has_3d_model:
            return IntentAction(action="done", reasoning="3D链路全部完成",
                               reply="3D模型已生成完成，恭喜！")

        return IntentAction(action="clarify", slot="product_type",
                           reasoning="无法判断意图",
                           reply="抱歉，我无法理解您的意思，请重新描述一下。",
                           clarification_question="请问您想生成什么类型的产品？")

    # ========== 子智能体完成后的追问/确认话术生成 ==========

    @classmethod
    async def generate_follow_up_reply(
        cls,
        target_step: str,
        urls: List[str],
        state: Dict[str, Any],
        user_message: str = "",
        history: str = "",
    ) -> str:
        """
        子智能体完成后，主智能体生成追问/确认话术。

        这是多智能体系统的核心协作点之一：
        - 子智能体（ReferenceAgent / RefinedImageAgent / Model3DAgent）只负责生成产物
        - 主智能体（这里）结合 WorkflowState（已包含刚生成的资产）+ 对话历史 +
          本轮产物 URL，**作为多智能体系统的"对外接口"** 给用户 1 句自然追问/确认。

        设计原则：
        - **主智能体必须调用 LLM**：体现多智能体协作（看到完整 state 后思考）
        - **结构化 JSON 输出**：拆成 report（报告产物） + question（询问用户）两个字段
        - **物理上不可能替用户决定下一步**：代码侧拼接 `report + question`，LLM 没有"尾巴"可写

        Args:
            target_step: 本轮完成的步骤名（如 generate_reference）
            urls: 本轮子智能体生成的 URL 列表（图片/glb/video 等）
            state: 当前 WorkflowState（应已包含刚生成的资产）
            user_message: 用户当前消息（可能包含调整反馈）
            history: 近期对话历史

        Returns:
            自然语言话术（str）
        """
        # 从 state 抽取上下文（标准 LangGraph state 字段）
        design_brief = state.get("design_brief") or {}
        product_type = (
            design_brief.get("product_type")
            or (state.get("requirement") or user_message or "").strip()[:12]
        )
        requirement = (
            design_brief.get("requirement")
            or state.get("requirement")
            or user_message
            or ""
        ).strip()
        user_feedback = design_brief.get("user_feedback", "")
        count = len(urls)

        # 资产状态（让 LLM 知道整体进度；口径与 SUPERVISOR_DECISION_PROMPT 对齐）
        has_sketch = state.get("sketch_asset_id") is not None
        has_reference = bool(state.get("reference_images"))
        has_refined_image = bool(state.get("refined_image_asset_id"))
        has_3d_model = bool(state.get("model_3d_asset_id"))
        has_display_board = state.get("display_board_asset_ids") is not None and bool(
            state.get("display_board_asset_ids")
        )
        has_product_image = bool(state.get("product_image_asset_ids"))
        has_ppt = bool(state.get("ppt_asset_id"))

        step_desc = STEP_DESC_MAP.get(target_step, target_step)

        # 用 NEXT_STEP_DESC_MAP 为 None 作为"最后一步"判据（与 FULL_STEP_SEQUENCE 解耦）
        next_step_desc = NEXT_STEP_DESC_MAP.get(target_step)
        is_last_step = next_step_desc is None

        # 用 LLM 结构化生成：拆成 report + question + (next_hint) 三个字段
        # - report: 简短报告本步完成（**不写数量**）
        # - question: 询问用户是否满意（固定问句）
        # - next_hint: 如果不是最后一步，**描述下一步干嘛**（事实陈述，不是替用户决定）
        if is_last_step or next_step_desc is None:
            step_rule = FOLLOW_UP_LAST_STEP_RULE.format(step_desc=step_desc)
            output_format_hint = FOLLOW_UP_OUTPUT_FORMAT_LAST
        else:
            step_rule = FOLLOW_UP_NON_LAST_STEP_RULE.format(
                next_step_desc=next_step_desc, step_desc=step_desc
            )
            output_format_hint = FOLLOW_UP_OUTPUT_FORMAT_NON_LAST
        fixed_questions_str = " / ".join(FOLLOW_UP_FIXED_QUESTIONS)

        # history 兜底：调用方未传时，从 state.chat_history 提取
        if not history and state.get("chat_history"):
            chat_history = state.get("chat_history") or []
            history_lines = []
            for msg in chat_history[-6:]:
                role = msg.get("role", "")
                content = (msg.get("content") or "")[:200]
                if role and content:
                    history_lines.append(f"[{role}] {content}")
            history = "\n".join(history_lines) if history_lines else "(无)"

        prompt = FOLLOW_UP_PROMPT_TEMPLATE.format(
            step_desc=step_desc,
            target_step=target_step,
            count=count,
            product_type=product_type or "未确定",
            requirement=requirement or "未提供",
            user_feedback=user_feedback or "(无)",
            has_sketch=has_sketch,
            has_reference=has_reference,
            has_refined_image=has_refined_image,
            has_3d_model=has_3d_model,
            has_display_board=has_display_board,
            has_product_image=has_product_image,
            has_ppt=has_ppt,
            history=history or "(无)",
            step_rule=step_rule,
            fixed_questions=fixed_questions_str,
            output_format_hint=output_format_hint,
        )

        # LLM 调用：主智能体的"思考"过程（这是多智能体协作的核心）
        try:
            llm = get_llm_client()
            response = await llm.generate(prompt=prompt)
            content = (response.get("content", "") or "").strip()

            # 解析 JSON
            import re as _re
            json_match = _re.search(r"\{.*?\}", content, _re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                report = (data.get("report") or "").strip()
                question = (data.get("question") or "").strip()
                next_hint_raw = data.get("next_hint")
                next_hint = (next_hint_raw or "").strip() if next_hint_raw else ""

                # 校验 report + question
                if report and question and 3 <= len(report) <= 60 and 2 <= len(question) <= 20:
                    # 二次防御：report 里不允许出现数量描述 + 禁用词
                    forbidden_in_report = [
                        "下一步",  # next_hint 才允许
                        "那就", "咱们就", "我就去", "喜欢的话我", "如果OK就",
                        "张", "个", "份", "件",  # 数量词
                    ]
                    has_count_word = False
                    for w in ["张", "个", "份", "件"]:
                        # 必须在 report 中是"数字+量词"模式
                        if _re.search(rf"\d+\s*{w}", report):
                            has_count_word = True
                            break
                    if not any(w in report for w in forbidden_in_report) and not has_count_word:
                        if question.endswith("？") or question.endswith("?"):
                            # 拼接：report + question + (next_hint)
                            final = f"{report}{question}"
                            if next_hint and not is_last_step:
                                # next_hint 二次防御：不允许诱导下一步
                                forbidden_in_next = ["咱们就", "喜欢的话", "如果OK", "替您", "帮您"]
                                if not any(w in next_hint for w in forbidden_in_next):
                                    # 用逗号/分号分隔
                                    final = f"{final}，{next_hint}"
                                    logger.info(f"[MainAgent.generate_follow_up_reply] LLM: {final}")
                                    return final
                                else:
                                    logger.warning(
                                        f"[MainAgent.generate_follow_up_reply] next_hint 含禁用词: "
                                        f"'{next_hint[:30]}...'"
                                    )
                            else:
                                logger.info(f"[MainAgent.generate_follow_up_reply] LLM (last step): {final}")
                                return final
                    else:
                        logger.warning(
                            f"[MainAgent.generate_follow_up_reply] report 含禁用词/数量: '{report[:30]}...'"
                        )
                else:
                    logger.warning(
                        f"[MainAgent.generate_follow_up_reply] LLM 字段异常: "
                        f"report='{report[:30]}' question='{question[:30]}'"
                    )
        except LLMConfigurationError as e:
            logger.warning(f"[MainAgent.generate_follow_up_reply] LLM 未配置，降级模板: {e}")
        except Exception as e:
            logger.warning(f"[MainAgent.generate_follow_up_reply] LLM 失败，降级模板: {e}")

        # Fallback：LLM 不可用或输出异常时，用规则模板
        templates_pool = {
            "generate_reference": [
                f"{product_type}参考图已生成" if product_type else "参考图已生成",
                "参考图做好了",
            ],
            "generate_refined_image": [
                f"{product_type}精细效果图已生成" if product_type else "精细效果图已生成",
                "精细效果图做好了",
            ],
            "generate_3d_model": [
                f"{product_type} 3D 模型已生成" if product_type else "3D 模型已生成",
                "3D 模型做好了",
            ],
            "generate_product_image": [
                "产品图已生成",
            ],
            "generate_ppt": [
                "PPT 已生成",
            ],
        }
        questions = ["您看对吗？", "满意吗？", "喜欢吗？", "OK 吗？", "可以吗？"]
        report = random.choice(templates_pool.get(target_step, [f"{step_desc}已完成"]))
        question = random.choice(questions)
        if user_feedback:
            report = f"已按反馈调整，{report}"
        final = f"{report}{question}"
        # Fallback 也处理下一步
        if not is_last_step and next_step_desc:
            final = f"{final}，接下来会{next_step_desc}"
        logger.info(f"[MainAgent.generate_follow_up_reply] fallback: {final}")
        return final

    # ========== 意图识别（单步 - 保留兼容）==========

    @classmethod
    async def analyze_intent(
        cls,
        message: str,
        state: Dict[str, Any],
    ) -> IntentResult:
        """
        用 LLM 分析用户意图

        Args:
            message: 用户消息
            state: 当前状态（WorkflowState，包含资产信息）

        Returns:
            IntentResult: 意图分析结果
        """
        has_reference = len(state.get("reference_images", [])) > 0
        has_sketch = state.get("sketch_asset_id") is not None
        has_refined_image = state.get("refined_image_asset_id") is not None
        has_3d_model = state.get("model_3d_asset_id") is not None
        has_poster_image = state.get("poster_image_asset_id") is not None
        has_product_image = len(state.get("product_image_asset_ids", [])) > 0
        has_ppt = state.get("ppt_asset_id") is not None
        requirement = state.get("requirement", "")
        saved_plan = state.get("saved_plan", {})
        design_brief = state.get("design_brief", {})

        prompt = MAIN_AGENT_INTENT_PROMPT.format(
            has_reference=str(has_reference),
            has_sketch=str(has_sketch),
            has_refined_image=str(has_refined_image),
            has_3d_model=str(has_3d_model),
            has_poster_image=str(has_poster_image),
            has_product_image=str(has_product_image),
            has_ppt=str(has_ppt),
            message=message,
        )

        # 补充项目上下文
        context_lines = []
        if requirement:
            context_lines.append(f"【原始需求】{requirement}")
        if saved_plan:
            steps = saved_plan.get("steps", [])
            context_lines.append(f"【当前计划步骤】{steps}")
        if design_brief:
            brief_parts = [f"{k}={v}" for k, v in design_brief.items() if v and k != "requirement"]
            if brief_parts:
                context_lines.append(f"【设计摘要】{', '.join(brief_parts)}")

        project_context = "\n".join(context_lines) if context_lines else "（暂无）"

        full_prompt = prompt.format(project_context=project_context)

        try:
            llm = get_llm_client()
            response = await llm.generate(full_prompt)
            content = response.get("content", "")

            json_match = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
            else:
                data = json.loads(content)

            logger.info(f"LLM 意图识别: {data.get('intent')}, reasoning: {data.get('reasoning', '')[:100]}")
            return IntentResult.from_dict(data)

        except LLMConfigurationError as e:
            logger.warning(f"LLM 未配置，使用规则匹配: {e}")
            return cls._rule_based_intent(message, state)
        except Exception as e:
            logger.error(f"意图分析失败: {e}")
            return cls._rule_based_intent(message, state)

    @classmethod
    def _rule_based_intent(cls, message: str, state: Dict[str, Any]) -> IntentResult:
        """基于规则的意图识别（LLM 不可用时使用）"""
        has_sketch = state.get("sketch_asset_id") is not None
        has_refined_image = state.get("refined_image_asset_id") is not None
        has_3d_model = state.get("model_3d_asset_id") is not None
        has_display_board = bool(state.get("display_board_asset_id"))
        has_product_image = len(state.get("product_image_asset_ids", [])) > 0
        has_ppt = state.get("ppt_asset_id") is not None

        msg_lower = message.lower()

        if any(kw in msg_lower for kw in ["重新生成", "再来"]):
            if has_ppt:
                return IntentResult("generate_ppt", "重新生成PPT", "好的，重新生成PPT")
            if has_product_image:
                return IntentResult("generate_product_image", "重新生成产品图", "好的，重新生成产品图")
            if has_display_board:
                return IntentResult("generate_display_board", "重新生成展板图", "好的，重新生成展板图")
            if has_3d_model:
                return IntentResult("generate_3d_model", "重新生成3D", "好的，重新生成3D模型")
            if has_refined_image:
                return IntentResult("generate_refined_image", "重新生成精细图", "好的，重新生成精细效果图")
            return IntentResult("generate_refined_image", "重新生成精细图", "好的，重新生成精细效果图")

        if any(kw in msg_lower for kw in ["继续", "下一步"]):
            if has_ppt:
                return IntentResult("generate_ppt_outline", "继续", "好的，继续生成PPT")
            if has_product_image:
                return IntentResult("generate_ppt_outline", "继续生成PPT", "好的，继续生成PPT")
            if has_display_board:
                return IntentResult("generate_product_image", "继续生成产品图", "好的，继续生成产品图")
            if has_3d_model:
                return IntentResult("generate_display_board", "先生成展板图", "好的，先生成展板图")
            if has_refined_image:
                return IntentResult("generate_3d_model", "继续生成3D", "好的，继续生成3D模型")
            return IntentResult("reply", "无可继续的步骤", "当前没有需要继续的步骤")

        if not has_sketch:
            return IntentResult("upload_sketch", "第1步：上传草图", "请先上传您的手绘草图，这是生成效果图的基础")
        if not has_refined_image:
            return IntentResult("generate_refined_image", "第2步：生成精细图", "好的，开始生成精细效果图")
        if not has_3d_model:
            return IntentResult("generate_3d_model", "第3步：生成3D", "好的，开始生成3D模型")
        if not has_display_board:
            return IntentResult("generate_display_board", "第4步：生成展板图", "好的，先生成展板图")
        if not has_product_image:
            return IntentResult("generate_product_image", "第5步：生成产品图", "好的，开始生成产品图")
        return IntentResult("generate_ppt_outline", "第6步：生成PPT", "好的，开始生成PPT")

    # ========== 完整分析（DEPRECATED - 2026-07-03 架构改造） ==========
    # 原因：见 PRD §六"分层阶梯，能低层解决绝不上高层"。
    # 路由层纯规则预生成 steps（app/api/routes_projects.py::infer_steps），
    # supervisor_decide 每次看资产决定下一步，不再需要 LLM 制定计划。
    # 此方法保留为空 stub 仅为不破坏外部脚本；调用方应当迁移到新机制。

    @classmethod
    async def analyze_complete(
        cls,
        requirement: str,
        mode: str = "auto",
        current_step: str = None,
        project_context: dict = None,
    ) -> CompleteAnalysisSchema:
        """
        ⚠️ DEPRECATED：完整分析。
        返回一个空 schema（fallback_analysis 的产物），调用方应当迁移到路由层 infer_steps。
        """
        logger.warning("[DEPRECATED] analyze_complete 不再被主链路使用，请迁移到 infer_steps()")
        return cls._fallback_analysis(requirement, mode, current_step, project_context or {})

    @classmethod
    def _build_context_summary(cls, context: dict) -> str:
        """构建项目上下文摘要（保留供 legacy /projects/analyze 使用）"""
        parts = []
        parts.append("【当前项目状态】")
        parts.append(f"- 有参考图: {context.get('has_reference', False)}")
        parts.append(f"- 有草图: {context.get('has_sketch', False)}")
        parts.append(f"- 有精细图: {context.get('has_refined_image', False)}")
        parts.append(f"- 有3D模型: {context.get('has_3d_model', False)}")

        saved_plan = context.get("saved_plan", {})
        if saved_plan:
            steps = saved_plan.get("steps", [])
            parts.append(f"- 已保存的计划步骤: {steps}")
            target = saved_plan.get("target", "")
            if target:
                parts.append(f"- 目标: {target}")

        design_brief = context.get("design_brief", {})
        if design_brief:
            brief_parts = []
            for k, v in design_brief.items():
                if v and k != "requirement":
                    brief_parts.append(f"{k}={v}")
            if brief_parts:
                parts.append(f"- 设计摘要: {', '.join(brief_parts)}")

        return "\n".join(parts)

    @classmethod
    def _fallback_analysis(
        cls,
        requirement: str,
        mode: str = "auto",
        current_step: str = None,
        project_context: dict = None,
    ) -> CompleteAnalysisSchema:
        """回退分析 - 使用规则匹配"""
        target = cls.determine_target(requirement, current_step) if requirement else "to_3d"
        if target == "unknown":
            target = "to_3d"

        plan = cls.generate_plan(target, mode)

        # 判断是否为细化/重新生成意图（fallback 场景）
        # 如果用户新提供了草图 → 重新生成精细图
        has_new_sketch = project_context and project_context.get("has_new_sketch", False)
        # 如果用户消息包含修改关键词，且当前已停在某个生成步骤之后 → 重新生成当前步骤
        refine_keywords = ["改成", "改为", "变成", "换", "调整", "改动",
                          "重新生成", "再来", "重新画", "换一个", "换个", "重新"]
        is_refine_intent = requirement and any(kw in requirement for kw in refine_keywords)
        has_generated_content = current_step and current_step not in ("", "generate_refined_image")
        regenerate_current_step = (has_new_sketch and "refined" not in current_step.lower()) or \
                                  (is_refine_intent and has_generated_content)

        if regenerate_current_step:
            logger.info(f"Fallback 检测到细化意图: has_new_sketch={has_new_sketch}, "
                        f"is_refine_intent={is_refine_intent}, current_step={current_step}")

        # 判断是否为纯确认（fallback 场景）
        confirm_keywords = ["继续", "下一步", "确认", "好", "可以", "行", "retry", "confirm", "continue"]
        is_pure_confirm = requirement and any(kw in requirement for kw in confirm_keywords)
        has_reference = project_context and project_context.get("has_reference", False)

        # 当 target=unknown 且项目已有保存的计划时，沿用原计划继续执行
        saved_plan = project_context and project_context.get("saved_plan", {})
        saved_steps = saved_plan.get("steps", []) if saved_plan else []
        if target == "unknown" and saved_steps:
            logger.info(f"Fallback target=unknown，沿用已有计划: {saved_steps}")
            target = saved_plan.get("target", "to_3d")
            plan_steps = [PlanStep(step_name=s, agent_name=cls._step_to_agent(s), description="") for s in saved_steps]
            plan = ExecutionPlan(target=target, steps=plan_steps)
        else:
            plan = cls.generate_plan(target, mode)

        next_step_desc = None
        if is_pure_confirm and has_refined_image:
            next_step_desc = "3D模型"

        # 根据已有资产判断 target_step
        has_refined_image = project_context and project_context.get("has_refined_image", False)
        has_3d_model = project_context and project_context.get("has_3d_model", False)
        has_product_image = project_context and project_context.get("has_product_image", False)

        if regenerate_current_step or is_refine_intent:
            # 细化/重新生成：从第一个未完成的步骤开始
            if not has_refined_image:
                target_step = "generate_refined_image"
            elif not has_3d_model:
                target_step = "generate_3d_model"
            elif not has_product_image:
                target_step = "generate_product_image"
            else:
                target_step = "generate_refined_image"  # 全部完成，从精细图重新开始
        else:
            # 正常执行：从第一个未完成的步骤开始（草图必选，参考图可选）
            has_sketch = project_context and project_context.get("has_sketch", False)
            has_refined_image = project_context and project_context.get("has_refined_image", False)
            has_3d_model = project_context and project_context.get("has_3d_model", False)
            has_product_image = project_context and project_context.get("has_product_image", False)
            has_ppt = project_context and project_context.get("has_ppt", False)

            if not has_sketch:
                target_step = "upload_sketch"
            elif not has_refined_image:
                target_step = "generate_refined_image"
            elif not has_3d_model:
                target_step = "generate_3d_model"
            elif not has_product_image and not has_poster_image:
                target_step = "generate_display_board"
            elif not has_product_image:
                target_step = "generate_product_image"
            else:
                target_step = plan.steps[0].step_name if plan.steps else "generate_refined_image"

        return CompleteAnalysisSchema(
            target=target,
            target_confidence=1.0,
            target_reasoning="使用规则匹配",
            steps=[s.step_name for s in plan.steps],
            step_descriptions=[s.description for s in plan.steps],
            estimated_duration="约5分钟",
            next_step_description=next_step_desc,
            current_step_description=plan.steps[0].description if plan.steps else None,
            needs_clarification=is_pure_confirm and has_sketch and not regenerate_current_step,
            clarification_question="精细图想要什么风格或细节？" if is_pure_confirm and has_sketch and not regenerate_current_step else None,
            regenerate_current_step=regenerate_current_step,
            target_step=target_step,
            target_step_reasoning="基于已有资产判断",
        )

    # ========== 目标判断 ==========

    @classmethod
    def determine_target(cls, user_input: str, current_step: str = None) -> str:
        """
        根据用户输入判断目标类型

        Args:
            user_input: 用户自然语言输入
            current_step: 当前步骤名（用于判断"继续"）

        Returns:
            目标类型 (to_3d, to_product_image, to_ppt, to_refined_image)
        """
        user_input_lower = user_input.lower()

        continue_keywords = ["继续", "下一步", "继续生成", "生成下一个"]
        for keyword in continue_keywords:
            if keyword in user_input_lower and current_step:
                if current_step == "generate_refined_image":
                    return "to_3d"
                elif current_step == "generate_3d_model":
                    return "to_product_image"
                elif current_step == "generate_product_image":
                    return "to_ppt"

        refined_keywords = ["精细图", "效果图", "精细效果图", "生成精细", "生成效果"]
        for keyword in refined_keywords:
            if keyword in user_input_lower:
                return "to_refined_image"

        priority_order = [
            TargetType.TO_PPT.value,
            TargetType.TO_PRODUCT_IMAGE.value,
            TargetType.TO_3D.value,
        ]

        for target in priority_order:
            keywords = cls.TARGET_KEYWORDS.get(target, [])
            for keyword in keywords:
                if keyword.lower() in user_input_lower:
                    logger.info(f"规则判断目标: {user_input} -> {target}")
                    return target

        logger.info(f"无法判断目标: {user_input} -> unknown")
        return TargetType.UNKNOWN.value

    # ========== LLM 响应解析 ==========

    @classmethod
    def _parse_analysis_response(cls, content: str) -> dict:
        """
        解析 LLM 返回的 JSON 字符串为 dict。

        策略（按优先级）：
        1. 正则提取 ```json ... ``` 包裹的内容
        2. 正则提取 { ... } 结构
        3. 尝试直接 json.loads
        4. 返回空 dict 触发 fallback
        """
        import re
        if not content or not content.strip():
            return {}

        # 策略1：提取 markdown json 代码块
        json_match = re.search(r"```json\s*([\s\S]*?)\s*```", content)
        if json_match:
            json_str = json_match.group(1).strip()
        else:
            # 策略2：提取第一个 { ... } 结构
            json_match = re.search(r"\{[\s\S]*\}", content)
            if json_match:
                json_str = json_match.group(0)
            else:
                # 策略3：直接尝试
                json_str = content.strip()

        try:
            data = json.loads(json_str)
            return data
        except json.JSONDecodeError as e:
            logger.warning(f"JSON 解析失败: {e}, content: {content[:200]}")
            # 策略4：尝试从错误位置继续，修复常见格式问题
            # 例如 Python dict 语法: 'key': value → "key": value
            fixed = re.sub(r"'([^']+)':", r'"\1":', json_str)
            try:
                return json.loads(fixed)
            except:
                logger.warning(f"JSON 修复后仍失败，返回空 dict")
                return {}

    # ========== 计划生成 ==========

    @classmethod
    def _step_to_agent(cls, step_name: str) -> str:
        """将步骤名映射到 agent 名"""
        mapping = {
            "generate_refined_image": "refined_image",
            "generate_3d_model": "model_3d",
            "generate_display_board": "display_board",
            "generate_product_image": "product_image",
            "generate_ppt_outline": "ppt",
            "generate_ppt": "ppt",
        }
        return mapping.get(step_name, "refined_image")

    @classmethod
    def generate_plan(cls, target: str, mode: str = "auto") -> ExecutionPlan:
        """
        根据目标生成执行计划

        Args:
            target: 目标类型 (to_3d, to_product_image, to_ppt)
            mode: 运行模式
                - auto: 根据目标生成对应步骤
                - step_by_step: 只生成当前第一步

        Returns:
            执行计划
        """
        if target == TargetType.UNKNOWN.value:
            return ExecutionPlan(target=target, steps=[])

        all_steps = cls.PLAN_TEMPLATES.get(target, [])

        if mode == "step_by_step" and all_steps:
            steps = [all_steps[0]]
        else:
            steps = all_steps

        plan = ExecutionPlan(target=target, steps=steps)
        logger.info(f"生成执行计划: mode={mode}, target={target}, 步骤数: {len(steps)}")
        return plan

    @classmethod
    def validate_plan(cls, plan: ExecutionPlan) -> bool:
        """验证执行计划的合法性"""
        if plan.target == TargetType.UNKNOWN.value:
            logger.warning("执行计划目标无效")
            return False
        if not plan.steps:
            logger.warning("执行计划没有步骤")
            return False
        return True

    @classmethod
    def get_next_step(cls, plan: ExecutionPlan, current_step_index: int) -> Optional[PlanStep]:
        """获取下一步骤"""
        if current_step_index + 1 < len(plan.steps):
            return plan.steps[current_step_index + 1]
        return None

    @classmethod
    def is_plan_complete(cls, plan: ExecutionPlan, current_step_index: int) -> bool:
        """检查计划是否完成"""
        return current_step_index >= len(plan.steps) - 1

    @classmethod
    def convert_llm_plan_to_execution_plan(cls, llm_plan: Any, mode: str = "auto") -> ExecutionPlan:
        """将 LLM 生成的计划转换为 ExecutionPlan"""
        steps = []
        for step_name in llm_plan.steps:
            agent = STEP_AGENT_MAP.get(step_name, "unknown")
            desc = STEP_DESC_MAP.get(step_name, step_name)
            steps.append(PlanStep(
                step_name=step_name,
                agent_name=agent,
                description=desc,
            ))

        if mode == "step_by_step" and steps:
            steps = [steps[0]]

        return ExecutionPlan(target=llm_plan.target, steps=steps)

    # ========== 设计需求分析 ==========

    @classmethod
    def analyze_design_brief(cls, requirement: str) -> Dict[str, Any]:
        """
        ⚠️ DEPRECATED：分析需求（2026-07-03 架构改造）。
        主链路不再预生成 design_brief；产品类型/风格等由子 Agent 从 requirement 自行提取。
        此函数保留仅为兼容老入口 POST /projects/{id}/reference。
        """
        return {"requirement": requirement}

    # ========== 前端工具方法 ==========

    @classmethod
    def get_available_agents(cls) -> List[Dict[str, str]]:
        """获取可用的子 Agent 列表（用于前端展示）"""
        return [
            {"id": "refined_image", "name": "精细效果图", "description": "AI 图生图，生成精细效果图"},
            {"id": "model_3d", "name": "3D模型", "description": "生成 3D 模型"},
            {"id": "product_image", "name": "产品图", "description": "生成产品渲染图"},
            {"id": "ppt", "name": "PPT", "description": "生成产品介绍 PPT"},
        ]

    @classmethod
    def get_step_options(cls, current_step: str) -> List[Dict[str, Any]]:
        """
        获取当前步骤后可选的下一个步骤

        Args:
            current_step: 当前步骤名

        Returns:
            可选的步骤列表
        """
        if current_step not in STEP_SEQUENCE:
            return []

        try:
            current_index = STEP_SEQUENCE.index(current_step)
            remaining_steps = STEP_SEQUENCE[current_index + 1:]

            options = []
            for step in remaining_steps:
                options.append({
                    "step_name": step,
                    "description": STEP_DESC_MAP.get(step, step),
                    "agent": STEP_AGENT_MAP.get(step, "unknown"),
                })
            return options
        except ValueError:
            return []

    # ========== 主入口（单步） ==========

    @classmethod
    async def handle(cls, message: str, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理用户消息的主入口

        Args:
            message: 用户消息
            state: 当前状态（WorkflowState）

        Returns:
            {
                "intent": "意图类型",
                "message": "返回给前端显示的消息",
                "data": {...}
            }
        """
        logger.info(f"MainAgent 处理: {message[:50]}...")

        intent_result = await cls.analyze_intent(message, state)

        if intent_result.intent == "upload_sketch":
            return {
                "intent": intent_result.intent,
                "message": intent_result.message,
                "data": {
                    "reference_images": state.get("reference_images", []),
                },
            }

        if intent_result.intent == "done":
            return {
                "intent": intent_result.intent,
                "message": intent_result.message,
                "data": {
                    "reference_images": state.get("reference_images", []),
                    "sketch_asset_id": state.get("sketch_asset_id"),
                    "refined_image_asset_id": state.get("refined_image_asset_id"),
                    "model_3d_asset_id": state.get("model_3d_asset_id"),
                },
            }

        if intent_result.intent == "reply":
            return {
                "intent": intent_result.intent,
                "message": intent_result.message,
                "data": None,
            }

        return {
            "intent": intent_result.intent,
            "message": intent_result.message,
            "data": {
                "skip_reference": intent_result.skip_reference,
                "regenerate": intent_result.regenerate,
                "continue_step": intent_result.continue_step,
            },
        }

    # ========== 对话模式主入口 ==========

    @classmethod
    async def handle_dialogue(
        cls,
        message: str,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        对话模式主入口。

        接收用户消息 + 当前状态 → 调用统一意图识别 → 返回结构化结果。

        返回结构：
        {
            "action": "clarify" | "confirm" | "regenerate" | "skip" | "replan" | "dispatch" | "done",
            "reply": "返回给用户的消息",
            "target_step": "generate_reference" | ... | None,
            "feedback": "重新生成时的调整反馈" | None,
            "skip_step": "被跳过的步骤名" | None,
            "resume": True | False,
            "clarification_question": "追问的问题" | None,
            "slot": "product_type" | "reference_source" | "image_usage" | None,
        }

        路由层根据 action 决定：
        - clarify  → SSE推送 reply，前端显示追问，流程暂停
        - confirm  → resume workflow
        - regenerate → 重跑 target_step
        - skip     → 跳过 skip_step，进入 target_step
        - replan  → 重新规划
        - dispatch → 启动/继续 workflow
        - done    → 结束流程
        """
        logger.info(f"[MainAgent.handle_dialogue] 消息: {message[:50]}...")

        intent = await cls.analyze_intent_with_context(message, state)

        return {
            "action": intent.action,
            "reply": intent.reply,
            "target_step": intent.target_step,
            "feedback": intent.feedback,
            "skip_step": intent.skip_step,
            "resume": intent.resume,
            "clarification_question": intent.clarification_question,
            "slot": intent.slot,
            "extracted_product_type": intent.extracted_product_type,
            "reasoning": intent.reasoning,
        }

    # ========== LangGraph Supervisor 决策（核心：每步 agent 完成后调用）==========

    @classmethod
    async def supervisor_decide(
        cls,
        state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Supervisor 决策：每个子智能体节点跑完后，回到 supervisor 重新决策下一步派发。

        这就是 LangGraph Multi-agent Supervisor 模式的核心：
        - 取代原来"按 state 字段查表"的方式
        - 让 LLM 看到 state + 用户最新消息 + 历史对话
        - 动态决定：派哪个 agent / 调参数 / 调顺序 / 结束

        Args:
            state: 当前 WorkflowState，必须包含 chat_history 字段

        Returns:
            {
                "next_action_type": "non_design" | "clarify" | "design" | "continue",
                "reply_to_user": "直接回复用户的话（replyable=true 时必填）",
                "next_agent": "refined_image_agent" | "..." | "__end__",
                "replyable": true | false,
                "reasoning": "为什么这样派/这样回",
                "feedback_to_agent": "传给子智能体的反馈",
                "skip_to": None | "..."
            }
        """
        # 提取 state 信息
        has_sketch = state.get("sketch_asset_id") is not None
        has_refined_image = bool(state.get("refined_image_asset_id"))
        has_3d_model = bool(state.get("model_3d_asset_id"))
        has_display_board = bool(state.get("display_board_asset_ids"))
        has_product_image = bool(state.get("product_image_asset_ids"))
        has_ppt = bool(state.get("ppt_asset_id"))
        target = state.get("target", "")
        last_completed_step = state.get("current_step") or "None"
        awaiting_confirmation = state.get("awaiting_confirmation") or "None"
        refine_iteration_count = state.get("refine_iteration_count", 0)

        # 提取用户最新消息
        chat_history = state.get("chat_history") or []
        latest_user_msg = ""
        for msg in reversed(chat_history):
            if msg.get("role") == "user":
                latest_user_msg = msg.get("content", "")
                break

        # 拼接历史摘要
        history_lines = []
        for msg in chat_history[-10:]:  # 最近 10 条
            role = msg.get("role", "")
            content = (msg.get("content") or "")[:100]
            if role and content:
                history_lines.append(f"[{role}] {content}")
        history = "\n".join(history_lines) if history_lines else "(无对话历史)"

        # 计算 awaiting 的下一步（用于第 1.1 步"用户确认满意 → 推进下一步"决策）
        next_step_after_awaiting = ""
        if awaiting_confirmation and awaiting_confirmation != "None":
            for i, step_name in enumerate(FULL_STEP_SEQUENCE):
                if step_name == awaiting_confirmation:
                    if i + 1 < len(FULL_STEP_SEQUENCE):
                        nxt = FULL_STEP_SEQUENCE[i + 1]
                        next_step_after_awaiting = (
                            f"{awaiting_confirmation} 的下一步是 {nxt}，"
                            f"对应 agent 应为 {STEP_TO_AGENT.get(nxt, '?')}"
                        )
                    else:
                        next_step_after_awaiting = f"{awaiting_confirmation} 是最后一步，确认后应选 __end__"
                    break

        prompt = SUPERVISOR_DECISION_PROMPT.format(
            has_sketch=has_sketch,
            has_refined_image=has_refined_image,
            has_3d_model=has_3d_model,
            has_display_board=has_display_board,
            has_product_image=has_product_image,
            has_ppt=has_ppt,
            last_completed_step=last_completed_step,
            awaiting_confirmation=awaiting_confirmation,
            refine_iteration_count=refine_iteration_count,
            next_step_after_awaiting=next_step_after_awaiting or "(无 awaiting 挂起)",
            message=latest_user_msg or "(无新消息)",
            history=history,
        )

        try:
            llm = get_llm_client()
            response = await llm.generate(prompt=prompt)
            content = (response.get("content", "") or "").strip()
            logger.info(f"[supervisor_decide] LLM 返回: {content[:200]}")

            # 解析 JSON（三层回退，处理 LLM 在 reasoning 里写未转义换行/字符的场景）
            def _parse_loose(raw: str) -> dict | None:
                """宽松 JSON 提取：定位首个 { 到最后一个配平 } 之间的子串。
                修复策略：若直接 parse 失败（reasoning 含真实换行），逐字符扫描只把 string
                内部的 \n/\r/\t 替换为转义形式，保留 JSON 结构换行不变。"""
                if not raw:
                    return None
                start = raw.find("{")
                if start < 0:
                    return None
                depth = 0
                in_str = False
                escape = False
                for i in range(start, len(raw)):
                    ch = raw[i]
                    if in_str:
                        if escape:
                            escape = False
                        elif ch == "\\":
                            escape = True
                        elif ch == '"':
                            in_str = False
                    else:
                        if ch == '"':
                            in_str = True
                        elif ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                candidate = raw[start:i + 1]
                                try:
                                    return json.loads(candidate)
                                except json.JSONDecodeError:
                                    # 逐字符重建，只在 string 内部替换控制字符
                                    rebuilt = []
                                    in_s2, esc2 = False, False
                                    for c in candidate:
                                        if in_s2:
                                            if esc2:
                                                rebuilt.append(c)
                                                esc2 = False
                                            elif c == "\\":
                                                rebuilt.append(c)
                                                esc2 = True
                                            elif c == '"':
                                                rebuilt.append(c)
                                                in_s2 = False
                                            elif c == "\n":
                                                rebuilt.append("\\n")
                                            elif c == "\r":
                                                rebuilt.append("\\r")
                                            elif c == "\t":
                                                rebuilt.append("\\t")
                                            else:
                                                rebuilt.append(c)
                                        else:
                                            if c == '"':
                                                rebuilt.append(c)
                                                in_s2 = True
                                            else:
                                                rebuilt.append(c)
                                    fixed = "".join(rebuilt)
                                    try:
                                        return json.loads(fixed)
                                    except Exception:
                                        return None
                return None

            json_match = re.search(r"```json\s*([\s\S]*?)\s*```", content)
            if json_match:
                try:
                    data = json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    data = _parse_loose(json_match.group(1))
                    if data is None:
                        raise ValueError(f"```json``` 块内 JSON 解析失败: {json_match.group(1)[:200]}")
            else:
                data = _parse_loose(content)
                if data is None:
                    raise ValueError(f"LLM 返回无有效 JSON: {content[:200]}")

            next_agent = data.get("next_agent", "__end__")
            reasoning = data.get("reasoning", "")
            feedback = data.get("feedback_to_agent", "") or ""
            skip_to = data.get("skip_to")

            # ===== 五类出口扩展字段 =====
            next_action_type = data.get("next_action_type", "design")
            reply_to_user = (data.get("reply_to_user") or "").strip()
            replyable = bool(data.get("replyable", False))

            # 校验 next_action_type
            valid_action_types = {"non_design", "clarify", "design", "continue"}
            if next_action_type not in valid_action_types:
                logger.warning(
                    f"[supervisor_decide] 非法 next_action_type={next_action_type}, "
                    f"按 design 兜底"
                )
                next_action_type = "design"

            # non_design/clarify 时强制走回复路径，不派任何 agent
            if next_action_type in {"non_design", "clarify"}:
                if not replyable or not reply_to_user:
                    logger.warning(
                        f"[supervisor_decide] {next_action_type} 但 replyable={replyable} "
                        f"或 reply_to_user 为空，按 fallback 处理"
                    )
                    return cls._supervisor_fallback(state)
                logger.info(
                    f"[supervisor_decide] 决策(直答): type={next_action_type}, "
                    f"reply='{reply_to_user[:80]}', reasoning='{reasoning[:50]}'"
                )
                return {
                    "next_action_type": next_action_type,
                    "reply_to_user": reply_to_user,
                    "replyable": True,
                    "next_agent": "__end__",
                    "reasoning": reasoning,
                    "feedback_to_agent": "",
                    "skip_to": None,
                    "_decision_source": "llm",
                }

            # 校验 next_agent 是否合法（design/continue 才需要）
            valid_agents = {
                "reference_agent", "refined_image_agent", "model_3d_agent",
                "display_board_agent", "product_image_agent", "ppt_agent",
                "__end__",
            }
            if next_agent not in valid_agents:
                logger.warning(f"[supervisor_decide] 非法 next_agent={next_agent}, 降级为查表")
                return cls._supervisor_fallback(state)

            # 迭代上限保护
            if (
                next_agent == "refined_image_agent"
                and refine_iteration_count >= REFINE_MAX_ITERATIONS
            ):
                logger.warning(
                    f"[supervisor_decide] 精细图已迭代 {refine_iteration_count} 次，强制推进到下一节点"
                )
                next_agent = "model_3d_agent" if has_refined_image else "__end__"

            logger.info(
                f"[supervisor_decide] 决策: type={next_action_type}, next={next_agent}, "
                f"feedback='{feedback[:50]}', reasoning='{reasoning[:50]}'"
            )
            return {
                "next_action_type": next_action_type,
                "reply_to_user": reply_to_user,
                "replyable": replyable,
                "next_agent": next_agent,
                "reasoning": reasoning,
                "feedback_to_agent": feedback,
                "skip_to": skip_to,
                "_decision_source": "llm",
            }

        except LLMConfigurationError as e:
            logger.warning(f"[supervisor_decide] LLM 未配置，降级查表: {e}")
            return cls._supervisor_fallback(state)
        except Exception as e:
            logger.error(f"[supervisor_decide] LLM 决策失败，降级查表: {e}")
            return cls._supervisor_fallback(state)

    @classmethod
    def _supervisor_fallback(cls, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Supervisor 决策降级方案：原查表逻辑（LLM 不可用时使用）。

        按 plan.steps 顺序推进，不考虑用户消息。
        """
        steps = state.get("steps") or []
        current_step_index = state.get("current_step_index", -1)

        if not steps:
            return {
                "next_action_type": "design",
                "reply_to_user": "",
                "replyable": False,
                "next_agent": "__end__",
                "reasoning": "无执行计划，结束",
                "feedback_to_agent": "",
                "skip_to": None,
                "_decision_source": "fallback",
            }

        # 取下一个未完成的步骤
        next_idx = current_step_index + 1
        if next_idx >= len(steps):
            return {
                "next_action_type": "design",
                "reply_to_user": "",
                "replyable": False,
                "next_agent": "__end__",
                "reasoning": "所有步骤已完成",
                "feedback_to_agent": "",
                "skip_to": None,
                "_decision_source": "fallback",
            }

        next_step = steps[next_idx]
        # 用模块级 STEP_NODE_MAP（agent_loop_node 用的同一个映射）
        next_agent = {
            "generate_refined_image": "refined_image_agent",
            "generate_3d_model": "model_3d_agent",
            "generate_display_board": "display_board_agent",
            "generate_product_image": "product_image_agent",
            "generate_ppt_outline": "ppt_agent",
            "generate_ppt": "ppt_agent",
        }.get(next_step)

        if not next_agent:
            return {
                "next_action_type": "design",
                "reply_to_user": "",
                "replyable": False,
                "next_agent": "__end__",
                "reasoning": f"未知步骤: {next_step}",
                "feedback_to_agent": "",
                "skip_to": None,
                "_decision_source": "fallback",
            }

        return {
            "next_action_type": "design",
            "reply_to_user": "",
            "replyable": False,
            "next_agent": next_agent,
            "reasoning": f"按计划推进: {next_step}",
            "feedback_to_agent": "",
            "skip_to": None,
            "_decision_source": "fallback",
        }


# ==================== 标准 LangGraph Supervisor Node ====================
# 2026-07-07：统一 Supervisor 模式，合并 supervisor_entry + agent_loop 为单一节点。
# 一个 LLM 调用点收敛所有决策 + 追问话术。interrupt 仅用于草图上传、3D截图上传。


def _extract_urls_for_step(state: Dict[str, Any], step: str) -> List[str]:
    """从 state 提取指定 step 的资产 URL（供追问话术使用）。"""
    from app.services import AssetService
    from app.core.database import SessionLocal

    urls: List[str] = []
    try:
        with SessionLocal() as db:
            if step == "generate_refined_image":
                url = state.get("refined_image_url") or ""
                if url:
                    urls.append(url)
            elif step == "generate_3d_model":
                asset_id = state.get("model_3d_asset_id")
                if asset_id:
                    asset = AssetService.get_asset(db, asset_id)
                    if asset and asset.file_url:
                        urls.append(asset.file_url)
            elif step == "generate_display_board":
                ids = state.get("display_board_asset_ids") or []
                for aid in ids:
                    asset = AssetService.get_asset(db, aid)
                    if asset and asset.file_url:
                        urls.append(asset.file_url)
            elif step == "generate_product_image":
                ids = state.get("product_image_asset_ids") or []
                for aid in ids:
                    asset = AssetService.get_asset(db, aid)
                    if asset and asset.file_url:
                        urls.append(asset.file_url)
            elif step == "generate_ppt_outline":
                aid = state.get("ppt_outline_asset_id")
                if aid:
                    asset = AssetService.get_asset(db, aid)
                    if asset and asset.file_url:
                        urls.append(asset.file_url)
    except Exception:
        pass
    return urls


async def supervisor_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    标准 LangGraph Supervisor 模式核心节点（2026-07-07 重构）。

    一个 LLM 调用点收敛所有逻辑：
    1. 分诊：闲聊/追问/派活（来自 supervisor_decide）
    2. 决策：派哪个 agent
    3. 话术：调用 generate_follow_up_reply 生成追问
    4. 回复写入 chat_history（前端通过响应返回）

    interrupt 仅用于两个真正阻塞的操作：
      - 草图缺失 → 等上传
      - 3D截图缺失 → 等上传（由 route_after_agent 检测，在那里 interrupt）

    每个 agent 节点执行完后通过条件边回到本节点，由本节点重新决策。
    """
    from app.agents.main_agent import MainAgent

    # ===== 调用 LLM Supervisor 决策 =====
    # 2026-07-07 修复：先分诊（non_design/clarify 走直答），再判断"是否要草图"。
    # 原顺序错误：入口就拦草图 → 闲聊"你好"也被迫上传草图。
    try:
        decision = await MainAgent.supervisor_decide(state)
    except Exception as e:
        logger.error(f"[supervisor] supervisor_decide 异常，降级查表: {e}")
        decision = MainAgent._supervisor_fallback(state)

    if not decision:
        decision = MainAgent._supervisor_fallback(state)

    next_agent = decision.get("next_agent", "__end__")
    next_action_type = decision.get("next_action_type", "design")

    # ===== 草图缺失：interrupt 等上传 — 仅在即将进入设计类工作时触发 =====
    # 闲聊/追问（non_design/clarify）不需要草图；
    # 设计类（design/continue）才拦草图。
    if (
        not state.get("sketch_asset_id")
        and next_action_type in {"design", "continue"}
        and next_agent not in {"__end__", None}
    ):
        logger.info("[supervisor] 缺少草图且即将进入设计类工作，interrupt 等上传")
        from langgraph.types import interrupt
        confirmed: Dict[str, Any] = interrupt(
            value={"step": "upload_sketch", "action": "sketch_upload"}
        )
        sketch_asset_id = confirmed.get("sketch_asset_id") if isinstance(confirmed, dict) else None
        if sketch_asset_id:
            state["sketch_asset_id"] = sketch_asset_id
            logger.info(f"[supervisor] 收到草图 asset_id={sketch_asset_id}")
        else:
            # 用户没在 resume 里带图，再次 interrupt 直到拿到草图
            interrupt(value={"step": "upload_sketch", "action": "sketch_upload"})
        return state

    feedback = decision.get("feedback_to_agent", "") or ""
    reasoning = decision.get("reasoning", "") or ""

    # 2026-07-07 修复：awaiting_confirmation 是"强挂起"信号。
    # 当 awaiting_confirmation 有值时，supervisor 必须等用户给"继续/重做/新需求"等
    # 明确信号才能推进。LLM 此时若选 continue/design（来自"无新消息 → 派 plan 下一未完成"
    # 规则）会越权——必须拦截为 __end__。
    # awaiting_confirmation 是"等用户确认"的强信号。
    # 业务上：精细图/PPT 大纲等步骤完成后必须等用户说"满意/继续/下一步"才能推进。
    # 拦截目标：不许再 route 回 awaiting 节点（重复），也不许越权推进到下一节点
    # （精细图满意前不能动 3D）。只有用户明确"确认/满意/继续"才放行。
    awaiting = state.get("awaiting_confirmation")
    if awaiting and next_action_type in {"continue", "design"}:
        if next_agent == "__end__":
            pass  # LLM 自己已经决定结束，放行
        else:
            _user_msgs = [m for m in (state.get("chat_history") or []) if m.get("role") == "user"]
            _latest_user_msg = (_user_msgs[-1].get("content") or "").strip() if _user_msgs else ""
            _confirm_kw = ("满意", "继续", "下一步", "OK", "ok", "Ok", "好", "可以", "确认", "通过", "看下", "看看")
            _confirmed = any(kw in _latest_user_msg for kw in _confirm_kw)

            if not _confirmed:
                logger.info(
                    f"[supervisor] awaiting_confirmation={awaiting} 但用户未明确确认，"
                    f"用 interrupt() 挂起等用户回复（不越权推进到下一节点）"
                )
                # 2026-07-08 修复：必须用 interrupt() 真正挂起 LangGraph，
                # 不能用 __end__ 结束（结束意味着图终止，后续 ainvoke(Command(resume)) 没法从 __end__ 续跑）。
                # interrupt() 在节点内抛 GraphInterrupt，状态持久化到 checkpoint，
                # 下次 Command(resume=...) 进入时本节点会重跑，supervisor 看到新 message 再决策。
                from langgraph.types import interrupt
                interrupt({
                    "step": str(awaiting),
                    "action": "awaiting_user_confirmation",
                    "reasoning": f"等用户确认 {awaiting}",
                })

    # ===== non_design/clarify：直答用户，流程暂停 =====
    if next_action_type in {"non_design", "clarify"}:
        reply_to_user = decision.get("reply_to_user", "")
        if reply_to_user:
            state.setdefault("chat_history", []).append({
                "role": "assistant",
                "content": reply_to_user,
                "action_type": next_action_type,
                "source": "supervisor_direct_reply",
            })
        state["supervisor_decision"] = decision
        return state

    # ===== 流程结束 =====
    if next_agent == "__end__":
        # 2026-07-08 修复：awaiting_confirmation 有值时也要生成追问话术。
        # 否则精细图生成完用户看不到反馈，只看到 response 不明所以。
        # 下面统一走追问话术路径（target_step 会用 awaiting 同步）。
        awaiting = state.get("awaiting_confirmation")
        if awaiting:
            state["current_step"] = awaiting
            logger.info(
                f"[supervisor] 流程挂起等待确认: awaiting_confirmation={awaiting}, "
                f"将生成追问话术给用户"
            )
        state["supervisor_decision"] = decision

        # 否则：按设计步骤完成处理，生成追问话术
        current_step = state.get("current_step", "")
        if current_step and current_step != "generate_ppt":
            urls = _extract_urls_for_step(state, current_step)
            reply = await MainAgent.generate_follow_up_reply(
                target_step=current_step,
                urls=urls,
                state=state,
            )
            if reply:
                state.setdefault("chat_history", []).append({
                    "role": "assistant",
                    "content": reply,
                    "source": "supervisor_follow_up",
                })
        state["supervisor_decision"] = decision
        return state

    # ===== 派发 agent =====
    # agent 名 → step 名 映射
    _AGENT_TO_STEP: Dict[str, str] = {
        "refined_image_agent": "generate_refined_image",
        "model_3d_agent": "generate_3d_model",
        "display_board_agent": "generate_display_board",
        "product_image_agent": "generate_product_image",
        "ppt_agent": "generate_ppt_outline",
    }

    next_step = _AGENT_TO_STEP.get(next_agent)
    if next_step:
        state["current_step"] = next_step
        if feedback and next_agent == "refined_image_agent":
            state["refine_feedback"] = feedback

    # 2026-07-08 修复：派发时才清掉 awaiting_confirmation。
    # 若 next_agent == "__end__"（包括我们刚加的"挂起等用户"拦截），
    # awaiting 仍要保留，等待用户回复。
    if state.get("awaiting_confirmation") and next_agent not in {"__end__", None}:
        logger.info(
            f"[supervisor] 消费 awaiting_confirmation="
            f"{state.get('awaiting_confirmation')}, 派发 next_agent={next_agent}"
        )
        state["awaiting_confirmation"] = None

    # 持久化决策历史
    history = state.get("supervisor_decision_history") or []
    history.append({
        "source": "supervisor_node",
        "next_action_type": next_action_type,
        "next_agent": next_agent,
        "next_step": next_step,
        "feedback": feedback,
        "reasoning": reasoning,
    })
    state["supervisor_decision_history"] = history[-20:]
    # 2026-07-08 修复：拦截后我们改了 local 变量 next_agent / next_action_type / reasoning，
    # _route_supervisor 路由判断是读 state["supervisor_decision"]["next_agent"]，
    # 必须同步写回 decision 字典，否则路由会被绕过。
    decision["next_agent"] = next_agent
    decision["next_action_type"] = next_action_type
    decision["reasoning"] = reasoning

    state["supervisor_decision"] = decision

    return state

