import logging
import os

from flask import Flask, jsonify, render_template, request

from agent.agent_runner import build_agent
from agent.ollama_client import OllamaClient
from tools.context_presence_judge import build_context_presence_tool
from tools.context_relevance_checker import build_context_relevance_tool
from tools.context_splitter import build_context_splitter_tool
from tools.web_search_tool import build_web_search_tool


def make_agent():
    llm = OllamaClient()
    return build_agent(
        llm,
        [
            build_context_splitter_tool(llm),
            build_context_presence_tool(llm),
            build_context_relevance_tool(llm),
            build_web_search_tool(),
        ],
    )


def create_app(agent=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    current_agent = agent or make_agent()

    @app.get("/")
    def home():
        return render_template("chat.html")

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/ready")
    def ready():
        try:
            available = current_agent.llm.ready()
        except Exception:
            app.logger.exception("Ollama readiness check failed")
            available = False
        return jsonify({"model_ready": available}), 200 if available else 503

    @app.post("/api/chat")
    def api_chat():
        if not request.is_json:
            return jsonify({"error": "JSON content type is required"}), 415
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "A JSON object is required"}), 400
        try:
            return jsonify(current_agent.invoke(payload))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        except Exception:
            app.logger.exception("Agent execution failed")
            return jsonify({"error": "Model service is unavailable"}), 503

    @app.route("/chat", methods=["GET", "POST"])
    def chat_form():
        text, answer = "", ""
        if request.method == "POST":
            text = request.form.get("user_input", "")
            try:
                answer = current_agent.run(text)
            except ValueError as exc:
                answer = str(exc)
            except Exception:
                app.logger.exception("Form execution failed")
                answer = "Model service is unavailable"
        return render_template("chat.html", last_user_input=text, last_answer=answer)

    return app


app = create_app()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=False)
