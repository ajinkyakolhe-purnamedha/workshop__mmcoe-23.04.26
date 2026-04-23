"""Advanced: FastAPI backend — instantiate app and schemas (don't start server)."""
import pytest


def test_fastapi_app_defines_routes():
    from fastapi import FastAPI
    from pydantic import BaseModel

    app = FastAPI(title="Qwen Chat API")

    class ChatRequest(BaseModel):
        message: str
        max_new_tokens: int = 80

    class ChatResponse(BaseModel):
        reply: str
        tokens_generated: int

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        return ChatResponse(reply="stub", tokens_generated=0)

    paths = [r.path for r in app.routes]
    assert "/health" in paths
    assert "/chat" in paths


def test_pydantic_request_validates():
    from pydantic import BaseModel, ValidationError

    class ChatRequest(BaseModel):
        message: str
        max_new_tokens: int = 80

    ok = ChatRequest(message="hi")
    assert ok.max_new_tokens == 80

    with pytest.raises(ValidationError):
        ChatRequest()   # missing required 'message'


def test_fastapi_http_roundtrip_with_testclient():
    """Exercises the full request/response cycle without actually starting a server."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import BaseModel

    app = FastAPI()

    class Req(BaseModel):
        message: str

    @app.post("/echo")
    def echo(r: Req):
        return {"you_said": r.message}

    client = TestClient(app)
    r = client.post("/echo", json={"message": "hello"})
    assert r.status_code == 200
    assert r.json() == {"you_said": "hello"}
