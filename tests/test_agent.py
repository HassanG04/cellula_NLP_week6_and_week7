import json

import pytest

from agent.agent_runner import SimpleContextAgent, Tool
from app import create_app


class FakeLLM:
    def invoke(self, prompt):
        return "Supported answer"

    def ready(self):
        return True


def agent(split, search=lambda query: "Wikipedia source"):
    return SimpleContextAgent(
        FakeLLM(),
        [
            Tool("ContextSplitter", lambda text: split),
            Tool("ContextPresenceJudge", lambda text: True),
            Tool("ContextRelevanceChecker", lambda context, question: True),
            Tool("WebSearchTool", search),
        ],
    )


def test_user_context_bypasses_search_and_returns_trace():
    result = agent(json.dumps({"context": "Python source", "question": "What is Python?"})).invoke(
        {"input": "context"}
    )
    assert result["source"] == "user_context"
    assert all(item["tool"] != "WebSearchTool" for item in result["trace"])


def test_invalid_split_falls_back_to_search_and_empty_search_abstains():
    result = agent("not json", lambda query: "").invoke({"input": "question"})
    assert result["source"] == "none"
    assert "No relevant context" in result["output"]


def test_failed_tool_is_recorded():
    def failure(query):
        raise RuntimeError("offline")

    result = agent(None, failure).invoke({"input": "question"})
    assert any(
        item["tool"] == "WebSearchTool" and item["status"] == "failed" for item in result["trace"]
    )


def test_api_input_health_readiness_and_success():
    client = create_app(agent(None)).test_client()
    assert client.get("/health").status_code == 200
    assert client.get("/ready").json["model_ready"]
    assert client.post("/api/chat", data="bad").status_code == 415
    assert client.post("/api/chat", json={"input": 1}).status_code == 400
    assert client.post("/api/chat", json={"input": "question"}).json["source"] == "wikipedia"


def test_invalid_input_rejected():
    with pytest.raises(ValueError):
        agent(None).invoke({"input": " "})
