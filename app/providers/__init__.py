"""Providers 模块"""
from app.providers.model_3d_provider import (
    BaseModel3DProvider,
    TripoModel3DProvider,
    MockModel3DProvider,
    model_3d_provider,
    get_model_3d_provider,
    init_model_3d_provider,
)
from app.providers.display_board_provider import (
    BaseDisplayBoardProvider,
    DisplayBoardProvider,
    MockDisplayBoardProvider,
    display_board_provider,
    get_display_board_provider,
    init_display_board_provider,
)
from app.providers.product_image_provider import (
    BaseProductImageProvider,
    ProductImageProvider,
    MockProductImageProvider,
    product_image_provider,
    get_product_image_provider,
    init_product_image_provider,
)
from app.providers.ppt_html_provider import (
    PPTHtmlProvider,
    get_ppt_html_provider,
    init_ppt_html_provider,
)
from app.providers.ppt_pptx_provider import (
    PPTPptxProvider,
    get_ppt_pptx_provider,
    init_ppt_pptx_provider,
)
from app.providers.text2image_provider import (
    BaseText2ImageProvider,
    MockText2ImageProvider,
    WanxText2ImageProvider,
    text2image_provider,
    get_text2image_provider,
    init_text2image_provider,
)
from app.providers.tavily_provider import (
    BaseSearchProvider,
    TavilySearchProvider,
    MockSearchProvider,
    get_search_provider,
    init_search_provider,
)
from app.providers.wan27_provider import (
    BaseWan27Provider,
    Wan27Provider,
    MockWan27Provider,
    wan27_provider,
    get_wan27_provider,
    init_wan27_provider,
)

__all__ = [
    # Model3D
    "BaseModel3DProvider",
    "TripoModel3DProvider",
    "MockModel3DProvider",
    "model_3d_provider",
    "get_model_3d_provider",
    "init_model_3d_provider",
    # DisplayBoard
    "BaseDisplayBoardProvider",
    "DisplayBoardProvider",
    "MockDisplayBoardProvider",
    "display_board_provider",
    "get_display_board_provider",
    "init_display_board_provider",
    # ProductImage
    "BaseProductImageProvider",
    "ProductImageProvider",
    "MockProductImageProvider",
    "product_image_provider",
    "get_product_image_provider",
    "init_product_image_provider",
    # PPT
    "PPTHtmlProvider",
    "get_ppt_html_provider",
    "init_ppt_html_provider",
    "PPTPptxProvider",
    "get_ppt_pptx_provider",
    "init_ppt_pptx_provider",
    # Text2Image
    "BaseText2ImageProvider",
    "MockText2ImageProvider",
    "WanxText2ImageProvider",
    "text2image_provider",
    "get_text2image_provider",
    "init_text2image_provider",
    # Search (used by text2image_server MCP)
    "BaseSearchProvider",
    "TavilySearchProvider",
    "MockSearchProvider",
    "get_search_provider",
    "init_search_provider",
    # Wan27
    "BaseWan27Provider",
    "Wan27Provider",
    "MockWan27Provider",
    "wan27_provider",
    "get_wan27_provider",
    "init_wan27_provider",
]
