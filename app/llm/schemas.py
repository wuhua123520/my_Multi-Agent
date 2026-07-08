"""LLM Schemas - LLM 返回结构化数据的 Pydantic 模型"""
from typing import List, Optional
from pydantic import BaseModel, Field


class DesignBriefSchema(BaseModel):
    """设计需求摘要 Schema"""
    product_type: Optional[str] = Field(None, description="产品类型，如落地灯、书桌、椅子等")
    style: Optional[str] = Field(None, description="设计风格，如北欧、现代、简约、古典等")
    scenario: Optional[str] = Field(None, description="使用场景，如客厅、卧室、书房、办公室等")
    materials: List[str] = Field(default_factory=list, description="材质要求")
    keywords: List[str] = Field(default_factory=list, description="关键词列表，用于检索和匹配")
    color_preference: Optional[str] = Field(None, description="颜色偏好")
    design_notes: Optional[str] = Field(None, description="设计备注")


class TargetIntentSchema(BaseModel):
    """目标意图识别 Schema"""
    target: str = Field(..., description="目标类型: to_3d, to_product_image, to_ppt, unknown")
    confidence: float = Field(..., ge=0.0, le=1.0, description="识别置信度")
    reasoning: str = Field(..., description="识别理由")
    needs_clarification: bool = Field(False, description="是否需要澄清")
    clarification_question: Optional[str] = Field(None, description="如果需要澄清，提出的问题")


class ExecutionPlanSchema(BaseModel):
    """执行计划 Schema"""
    target: str = Field(..., description="目标类型")
    steps: List[str] = Field(..., description="执行步骤列表")
    step_details: List[dict] = Field(default_factory=list, description="步骤详情")
    estimated_duration: Optional[str] = Field(None, description="预估耗时")


class ReferenceSearchStrategy(BaseModel):
    """参考图搜索策略 Schema"""
    search_keywords: List[str] = Field(..., description="搜索关键词")
    style_keywords: List[str] = Field(default_factory=list, description="风格关键词")
    image_styles: List[str] = Field(default_factory=list, description="期望的图像风格")
    color_scheme: Optional[str] = Field(None, description="色彩方案")
    search_strategy: str = Field(..., description="搜索策略: search_only, generate_only, hybrid")


class ImagePromptSchema(BaseModel):
    """图生图提示词 Schema"""
    positive_prompt: str = Field(..., description="正向提示词")
    negative_prompt: str = Field(..., description="负向提示词（要避免的元素）")
    style_modifiers: List[str] = Field(default_factory=list, description="风格修饰词")
    technical_params: dict = Field(default_factory=dict, description="技术参数如分辨率、构图等")
    reference_notes: Optional[str] = Field(None, description="参考备注")


class PPTOutlineSchema(BaseModel):
    """PPT 大纲 Schema"""
    title: str = Field(..., description="PPT 标题")
    subtitle: Optional[str] = Field(None, description="副标题")
    sections: List[dict] = Field(..., description="章节列表")
    total_slides: int = Field(..., description="总页数")
    color_theme: Optional[str] = Field(None, description="配色主题")


class PPTSlideContentSchema(BaseModel):
    """PPT 单页内容 Schema"""
    slide_number: int = Field(..., description="页码")
    title: str = Field(..., description="页面标题")
    content: str = Field(..., description="页面内容")
    bullet_points: List[str] = Field(default_factory=list, description="要点列表")
    selling_points: List[str] = Field(default_factory=list, description="卖点列表")
    image_suggestions: List[str] = Field(default_factory=list, description="建议配图类型")
    speaker_notes: Optional[str] = Field(None, description="演讲备注")


class CompleteAnalysisSchema(BaseModel):
    """
    完整分析结果 Schema - 一次 LLM 调用完成所有分析

    用于：
    - 用户输入需求时，一次调用返回 design_brief + target + plan
    - 减少 LLM 调用次数，提升响应速度
    """
    # ========== 设计需求分析 ==========
    product_type: Optional[str] = Field(None, description="产品类型，如落地灯、书桌、椅子等")
    style: Optional[str] = Field(None, description="设计风格，如北欧、现代、简约、古典等")
    scenario: Optional[str] = Field(None, description="使用场景，如客厅、卧室、书房、办公室等")
    materials: List[str] = Field(default_factory=list, description="材质要求")
    keywords: List[str] = Field(default_factory=list, description="关键词列表，用于检索和匹配")
    color_preference: Optional[str] = Field(None, description="颜色偏好")
    design_notes: Optional[str] = Field(None, description="设计备注")

    # ========== 目标识别 ==========
    target: str = Field("unknown", description="目标类型: to_3d, to_product_image, to_ppt, unknown")
    target_confidence: float = Field(0.0, ge=0.0, le=1.0, description="目标识别置信度")
    target_reasoning: Optional[str] = Field(None, description="目标识别理由")

    # ========== 执行计划 ==========
    steps: List[str] = Field(default_factory=list, description="执行步骤列表，如 [generate_refined_image, generate_3d_model]")
    step_descriptions: List[str] = Field(default_factory=list, description="步骤描述")
    estimated_duration: Optional[str] = Field(None, description="预估耗时")

    # ========== 步骤进度 ==========
    next_step_description: Optional[str] = Field(None, description="下一步骤描述（用于询问用户）")
    current_step_description: Optional[str] = Field(None, description="当前已完成步骤描述（用于总结）")

    # ========== 澄清字段 ==========
    needs_clarification: bool = Field(False, description="是否需要澄清")
    clarification_question: Optional[str] = Field(None, description="澄清问题")

    # ========== 重新生成指令 ==========
    regenerate_current_step: bool = Field(False, description="是否重新生成当前步骤（如用户要求修改/调整当前已生成的图片）")

    # ========== 下一步执行指令 ==========
    target_step: Optional[str] = Field(None, description="下一步要执行的步骤名，如 generate_refined_image, generate_3d_model")
    target_step_reasoning: Optional[str] = Field(None, description="为什么选择这个步骤")

    def to_design_brief(self) -> dict:
        """转换为 design_brief 字典"""
        return {
            "product_type": self.product_type,
            "style": self.style,
            "scenario": self.scenario,
            "materials": self.materials,
            "keywords": self.keywords,
            "color_preference": self.color_preference,
            "design_notes": self.design_notes,
        }

    def to_target_intent(self) -> TargetIntentSchema:
        """转换为 TargetIntentSchema"""
        return TargetIntentSchema(
            target=self.target,
            confidence=self.target_confidence,
            reasoning=self.target_reasoning or "",
            needs_clarification=self.needs_clarification,
            clarification_question=self.clarification_question,
        )

    def to_execution_plan(self) -> ExecutionPlanSchema:
        """转换为 ExecutionPlanSchema"""
        return ExecutionPlanSchema(
            target=self.target,
            steps=self.steps,
            estimated_duration=self.estimated_duration,
        )
