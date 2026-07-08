"""API 测试"""
import os
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base
from sqlalchemy.pool import StaticPool

# 设置环境变量使用 Mock LLM
os.environ["LLM_PROVIDER"] = "mock"
os.environ["LLM_API_KEY"] = "mock_key"

# 创建独立的测试 Base 和 engine
TestBase = declarative_base()

SQLALCHEMY_DATABASE_URL = "sqlite:///:memory:"

test_engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


# 在导入模型之前，重写 app.core.database 的 Base 和 engine
import app.core.database as db_module
db_module.Base = TestBase
db_module.engine = test_engine


@pytest.fixture(scope="function")
def setup_test_db():
    """每个测试前重建数据库"""
    # 导入模型，让它们使用新的 Base
    from app.models.db import Project, Asset, AgentRun, ProjectEvent

    # 删除所有表并重新创建
    TestBase.metadata.drop_all(bind=test_engine)
    TestBase.metadata.create_all(bind=test_engine)
    yield
    TestBase.metadata.drop_all(bind=test_engine)


@pytest.fixture
def test_db(setup_test_db):
    """提供测试数据库会话"""
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def client(test_db):
    """提供测试客户端"""
    from app.main import app
    from app.core.database import get_db

    def override_get_db():
        try:
            yield test_db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    """健康检查端点测试"""

    def test_health_check(self, client):
        """测试健康检查"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "timestamp" in data


class TestLLMStatus:
    """LLM 状态端点测试"""

    def test_llm_status(self, client):
        """测试 LLM 状态接口"""
        response = client.get("/llm/status")
        assert response.status_code == 200
        data = response.json()
        assert "provider" in data
        assert "status" in data


class TestProjectEndpoints:
    """项目端点测试"""

    def test_create_project(self, client):
        """测试创建项目"""
        response = client.post(
            "/api/projects",
            json={"name": "Test Project"}
        )
        assert response.status_code == 201
        data = response.json()
        assert data["name"] == "Test Project"
        assert data["current_state"] == "init"
        assert "id" in data

    def test_create_project_without_name(self, client):
        """测试不提供名称创建项目"""
        response = client.post("/api/projects", json={})
        assert response.status_code == 201
        data = response.json()
        assert data["name"] is not None

    def test_get_project(self, client):
        """测试获取项目"""
        # 先创建
        create_response = client.post(
            "/api/projects",
            json={"name": "Get Test"}
        )
        project_id = create_response.json()["id"]

        # 再获取
        response = client.get(f"/api/projects/{project_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == project_id
        assert data["name"] == "Get Test"

    def test_get_nonexistent_project(self, client):
        """测试获取不存在的项目"""
        response = client.get("/api/projects/nonexistent-id")
        assert response.status_code == 404

    def test_get_project_events(self, client):
        """测试获取项目事件"""
        # 先创建
        create_response = client.post(
            "/api/projects",
            json={"name": "Event Test"}
        )
        project_id = create_response.json()["id"]

        # 获取事件
        response = client.get(f"/api/projects/{project_id}/events")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)

    def test_delete_project(self, client):
        """测试删除项目"""
        # 先创建
        create_response = client.post(
            "/api/projects",
            json={"name": "Delete Test"}
        )
        project_id = create_response.json()["id"]

        # 删除
        response = client.delete(f"/api/projects/{project_id}")
        assert response.status_code == 204

        # 验证已删除
        get_response = client.get(f"/api/projects/{project_id}")
        assert get_response.status_code == 404


class TestReferenceEndpoint:
    """参考图生成端点测试"""

    def test_generate_reference(self, client):
        """测试生成参考图"""
        # 先创建项目
        create_response = client.post(
            "/api/projects",
            json={"name": "Reference Test"}
        )
        project_id = create_response.json()["id"]

        # 生成参考图
        response = client.post(
            f"/api/projects/{project_id}/reference",
            json={"requirement": "A Nordic style floor lamp"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["id"] == project_id


class TestSketchUploadEndpoint:
    """草图上传端点测试"""

    def test_upload_sketch_without_file(self, client):
        """测试不提供文件上传"""
        create_response = client.post(
            "/api/projects",
            json={"name": "Sketch Test"}
        )
        project_id = create_response.json()["id"]

        response = client.post(f"/api/projects/{project_id}/sketch/upload")
        assert response.status_code == 422  # Validation error

    def test_upload_sketch_unsupported_type(self, client):
        """测试上传不支持的文件类型"""
        create_response = client.post(
            "/api/projects",
            json={"name": "Sketch Test"}
        )
        project_id = create_response.json()["id"]

        response = client.post(
            f"/api/projects/{project_id}/sketch/upload",
            files={"file": ("test.txt", b"hello", "text/plain")}
        )
        assert response.status_code == 400


class TestWorkflowEndpoint:
    """工作流端点测试"""

    def test_run_without_sketch(self, client):
        """测试没有草图时运行工作流"""
        # 先创建项目
        create_response = client.post(
            "/api/projects",
            json={"name": "Workflow Test"}
        )
        project_id = create_response.json()["id"]

        # 尝试运行（没有上传草图）
        response = client.post(
            f"/api/projects/{project_id}/run",
            json={"mode": "auto", "target": "generate 3D"}
        )
        assert response.status_code == 400


class TestRootEndpoint:
    """根端点测试"""

    def test_root(self, client):
        """测试根路径"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] is not None
        assert data["version"] is not None
        assert data["docs"] == "/docs"
