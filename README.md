# 造物间 · 手绘驱动 3D 建模 AI 设计工作台

> A Multi-Agent AI Design Workbench — from hand-drawn sketch to 3D model, product image & PPT, powered by LangGraph & MCP.

## Overview

造物间 是一个基于 **LangGraph** 的多智能体协作平台，用户只需上传手绘草图，系统即可自动完成：

1. 草图 → 精细效果图
2. 效果图 → 3D 模型
3. 3D 模型 → 展板图 / 产品白底图
4. 所有资产 → 产品介绍 PPT

整个流程由一个 **Supervisor** 智能体统一调度，6 个子智能体（参考图、草图→图、3D建模、展板、产品图、PPT）各司其职，通过 **MCP (Model Context Protocol)** 协议连接阿里云 AI 服务。

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                         前端 (Web / App)                         │
└──────────────────────────────┬───────────────────────────────────┘
                               │ HTTP / WebSocket
                               ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Application (app/main.py)              │
├────────────────┬──────────────────┬───────────────────────────────┤
│   API Routes   │    Services      │         Models               │
│  (routes_*)    │ (project, asset) │    (SQLAlchemy + Pydantic)   │
├────────────────┴──────────────────┴───────────────────────────────┤
│                    LangGraph Workflow (Supervisor)                 │
│  supervisor ──▶ [agent] ──▶ route_after_agent ──▶ END            │
│       │                                                                 │
│       └──── 6 步节点: refined_image → 3d_model → display          │
│                    → product_image → ppt_outline → ppt            │
├──────────────────────────────────────────────────────────────────┤
│                         Agents Layer                              │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐│
│  │Reference │ │ Refined  │ │ Model3D  │ │ Product  │ │  PPT  ││
│  │ Agent    │ │ Image    │ │ Agent    │ │ Image    │ │ Agent ││
│  └────┬─────┘ └────┬─────┘ └────┬─────┘ └────┬─────┘ └───┬───┘│
│       │            │            │            │            │      │
│       └────────────┴────────────┴────────────┴────────────┘      │
│                    MCP Tools (LangChain Function Calling)          │
└─────────────────────────────────┬──────────────────────────────────┘
                                  │ HTTP / MCP Protocol
                                  ▼
┌──────────────────────────────────────────────────────────────────┐
│                       MCP Servers (独立进程)                       │
├──────────────────────────────────────────────────────────────────┤
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌───────┐ │
│  │Sketch    │ │Text2Img  │ │ Wan2.7   │ │ Model3D  │ │  PPT  │ │
│  │ (8002)   │ │ (8003)   │ │ (8004)   │ │ (8005)   │ │(8007) │ │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └───────┘ │
├──────────────────────────────────────────────────────────────────┤
│                      AI Service Providers                         │
│  ┌────────────────┐ ┌────────────────┐ ┌────────────────────────┐  │
│  │ Wan2.2-t2i     │ │ Wan2.7-image   │ │ DashScope LLM         │  │
│  │ (阿里云通义万相)│ │ (阿里云通义万相)│ │ (通义千问 qwen)        │  │
│  └────────────────┘ └────────────────┘ └────────────────────────┘  │
└──────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
d:\DZY\
├── app/                                    # 主应用目录
│   ├── main.py                             # FastAPI 应用入口
│   │
│   ├── agents/                             # 🤖 智能体模块
│   │   ├── main_agent.py                   # 主智能体（意图识别、调度中心）
│   │   ├── reference_agent.py              # 参考图生成智能体
│   │   ├── refined_image_agent.py           # 草图 → 精细效果图智能体
│   │   ├── model_3d_agent.py               # 3D 模型生成智能体
│   │   ├── display_board_agent.py           # 展板图生成智能体
│   │   ├── product_image_agent.py           # 产品图生成智能体
│   │   └── ppt_agent.py                    # PPT 生成智能体
│   │
│   ├── graph/                              # 🔀 LangGraph 工作流
│   │   ├── state.py                        # WorkflowState 定义
│   │   ├── workflow.py                     # 旧版工作流（已废弃）
│   │   └── langgraph_workflow.py           # 主工作流（Supervisor 模式）
│   │
│   ├── api/                                # 🌐 API 路由层
│   │   ├── routes_projects.py              # 项目管理 API（核心）
│   │   ├── routes_upload.py                # 文件上传 API
│   │   └── routes_text2image.py            # 文生图 API
│   │
│   ├── services/                           # 🛠️ 业务服务层
│   │   ├── project_service.py              # 项目管理服务
│   │   ├── asset_service.py                # 资产管理服务
│   │   ├── event_service.py                # 事件服务
│   │   ├── agent_run_service.py            # 智能体执行记录服务
│   │   └── supervisor_decision_service.py   # 监督者决策服务
│   │
│   ├── providers/                          # ☁️ AI 服务 Provider
│   │   ├── text2image_provider.py          # 通义万相 Wan2.2 文生图
│   │   ├── wan27_provider.py               # Wan2.7 产品图 Provider
│   │   ├── sketch_to_image_provider.py     # 草图转图 Provider
│   │   ├── product_image_provider.py       # 产品图 Provider
│   │   ├── ppt_pptx_provider.py            # PPT (PPTX) 生成
│   │   ├── ppt_html_provider.py            # PPT (HTML) 生成
│   │   ├── model_3d_provider.py             # 3D 模型 Provider
│   │   ├── display_board_provider.py       # 展板图 Provider
│   │   └── tavily_provider.py              # 联网搜索 Provider
│   │
│   ├── mcp_server/                         # 🔌 MCP Server (独立进程)
│   │   ├── sketch_to_image_server.py       # 草图 → 效果图  (端口 8002)
│   │   ├── text2image_server.py            # 文生图           (端口 8003)
│   │   ├── wan27_server.py                 # 产品图/海报图    (端口 8004)
│   │   ├── model_3d_server.py              # 3D 模型生成      (端口 8005)
│   │   ├── display_board_server.py         # 展板图生成       (端口 8006)
│   │   └── ppt_generate_server.py          # PPT 生成         (端口 8007)
│   │
│   ├── llm/                                # 🧠 LLM 集成层
│   │   ├── client.py                       # 统一 LLM 客户端
│   │   ├── prompts.py                      # 所有提示词模板 (940 行)
│   │   ├── schemas.py                     # LLM 输出 Schema
│   │   └── mcp_tools.py                   # MCP 工具适配层
│   │
│   ├── models/                             # 💾 数据模型
│   │   ├── db.py                          # SQLAlchemy 数据库模型
│   │   └── schemas.py                     # Pydantic 数据模式
│   │
│   ├── core/                               # ⚙️ 核心配置
│   │   ├── config.py                      # 应用配置 (Settings)
│   │   ├── database.py                    # SQLite 数据库初始化
│   │   └── storage.py                     # 存储服务
│   │
│   └── tests/                              # 🧪 测试模块
│       ├── test_workflow.py
│       ├── test_api_projects.py
│       ├── test_planner.py
│       └── test_llm.py
│
├── data/                                    # 数据存储目录
├── logs/                                    # 日志目录
├── docs/                                    # 文档目录
├── .env                                     # 环境变量配置
├── requirements.txt                        # Python 依赖
└── PRD_*.md                                # 产品需求文档
```

---

## Execution Flow (6 Steps)

```
Step 1. generate_refined_image   ── 草图 → 精细效果图
Step 2. generate_3d_model        ── 效果图 → 3D 模型
Step 3. generate_display_board    ── 3D 模型 → 展板图
Step 4. generate_product_image   ── 3D 模型 → 产品白底图
Step 5. generate_ppt_outline      ── 所有资产 → PPT 大纲
Step 6. generate_ppt             ── 确认大纲 → 最终 PPT
```

---

## Setup

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

创建 `.env` 文件：

```env
# 阿里云 API Key
DASHSCOPE_API_KEY=your_dashscope_api_key_here

# LLM 配置
LLM_MODEL=qwen3.5-flash
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Tavily 搜索 (可选)
TAVILY_API_KEY=your_tavily_api_key_here

# 存储配置
STORAGE_LOCAL_PATH=./data/uploads
```

### 3. 启动 MCP Servers（独立进程）

每个 MCP Server 需要单独启动：

```bash
# 草图 → 效果图 (端口 8002)
python -m app.mcp_server.sketch_to_image_server

# 文生图 (端口 8003)
python -m app.mcp_server.text2image_server

# Wan2.7 产品图 (端口 8004)
python -m app.mcp_server.wan27_server

# 3D 模型生成 (端口 8005)
python -m app.mcp_server.model_3d_server

# 展板图生成 (端口 8006)
python -m app.mcp_server.display_board_server

# PPT 生成 (端口 8007)
python -m app.mcp_server.ppt_generate_server
```

### 4. 启动 FastAPI 应用

```bash
cd d:\DZY
uvicorn app.main:app --reload --port 8000
```

### 5. API 文档

启动后访问：
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

---

## Core Files

| 文件 | 说明 |
|------|------|
| `app/agents/main_agent.py` | **核心调度器**：意图识别、目标判断、计划生成、dispatch 到子 Agent |
| `app/graph/langgraph_workflow.py` | **主工作流**：基于 LangGraph Supervisor 模式编排 6 步流程 |
| `app/graph/state.py` | `WorkflowState` 定义，包含资产追踪 `artifact_log`、迭代控制 |
| `app/api/routes_projects.py` | 项目管理 API：创建项目、查询状态、触发工作流 |
| `app/llm/prompts.py` | 所有 Agent 提示词模板 (940 行) |
| `app/llm/client.py` | 统一 LLM 客户端，支持 OpenAI / Anthropic / DashScope |

---

## Tech Stack

| 层级 | 技术 |
|------|------|
| Web 框架 | FastAPI |
| 多智能体编排 | LangGraph 1.x |
| LLM | 阿里云通义千问 (DashScope) |
| 协议 | MCP (Model Context Protocol) |
| 数据库 | SQLite + SQLAlchemy ORM |
| 图像生成 | 阿里云通义万相 (Wan2.2, Wan2.7) |
| 联网搜索 | Tavily |
| 数据验证 | Pydantic |
| 运行时 | Python 3.10+ |

---

## License

MIT License
