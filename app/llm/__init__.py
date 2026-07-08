"""LLM 模块 - 统一的大语言模型访问层"""
from app.llm.client import (
    LLMClient,
    LLMClientError,
    LLMConfigurationError,
    get_llm_client,
    init_llm_client,
    MockLLMClient,
)
from app.llm.prompts import (
    MAIN_AGENT_INTENT_PROMPT,
    MAIN_AGENT_UNIFIED_PROMPT,
    SKETCH_TO_IMAGE_PROMPT,
    PPT_GENERATE_PROMPT,
    FOLLOW_UP_PROMPT_TEMPLATE,
    FOLLOW_UP_OUTPUT_FORMAT_LAST,
    FOLLOW_UP_OUTPUT_FORMAT_NON_LAST,
    FOLLOW_UP_FIXED_QUESTIONS,
    FOLLOW_UP_LAST_STEP_RULE,
    FOLLOW_UP_NON_LAST_STEP_RULE,
    SUPERVISOR_DECISION_PROMPT,
)
from app.llm.schemas import (
    DesignBriefSchema,
    TargetIntentSchema,
    ExecutionPlanSchema,
    ReferenceSearchStrategy,
    CompleteAnalysisSchema,
)

__all__ = [
    # Client
    "LLMClient",
    "LLMClientError",
    "LLMConfigurationError",
    "get_llm_client",
    "init_llm_client",
    "MockLLMClient",
    # Prompts
    "MAIN_AGENT_INTENT_PROMPT",
    "MAIN_AGENT_UNIFIED_PROMPT",
    "SKETCH_TO_IMAGE_PROMPT",
    "PPT_GENERATE_PROMPT",
    "FOLLOW_UP_PROMPT_TEMPLATE",
    "FOLLOW_UP_OUTPUT_FORMAT_LAST",
    "FOLLOW_UP_OUTPUT_FORMAT_NON_LAST",
    "FOLLOW_UP_FIXED_QUESTIONS",
    "FOLLOW_UP_LAST_STEP_RULE",
    "FOLLOW_UP_NON_LAST_STEP_RULE",
    "SUPERVISOR_DECISION_PROMPT",
    # Schemas
    "DesignBriefSchema",
    "TargetIntentSchema",
    "ExecutionPlanSchema",
    "ReferenceSearchStrategy",
    "CompleteAnalysisSchema",
]
