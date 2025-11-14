# app.py
import sys
import os

from flask import Flask, render_template, request, jsonify
from langchain_community.llms import Ollama

from tools.context_presence_judge import build_context_presence_tool
from tools.web_search_tool import build_web_search_tool
from tools.context_relevance_checker import build_context_relevance_tool
from tools.context_splitter import build_context_splitter_tool
from agent.agent_runner import build_agent


print("Running with:", sys.executable)
print("PYTHON PATH:", sys.path)

# -----------------------
# Flask setup
# -----------------------
app = Flask(__name__)

# -----------------------
# Build the LLM + tools + agent (once at startup)
# -----------------------
MODEL_NAME = "qwen3:4b"   # or whatever you actually use in Ollama

llm = Ollama(model=MODEL_NAME)

tools = [
    build_context_presence_tool(llm),
    build_web_search_tool(),
    build_context_relevance_tool(llm),
    build_context_splitter_tool(llm),
]

agent = build_agent(llm, tools)   # returned from initialize_agent(...)


# -----------------------
# Routes
# -----------------------

@app.route("/", methods=["GET"])
def home():
    """Simple page with a textarea and a button."""
    # Make sure templates/chat.html exists
    return render_template("chat.html")


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """
    JSON API endpoint:
    body: { "input": "<user message>" }
    returns: { "output": "<assistant reply>" }
    """
    data = request.get_json(force=True)
    user_input = data.get("input", "").strip()

    if not user_input:
        return jsonify({"error": "input is required"}), 400

    try:
        # initialize_agent agents typically expose .run(text) and may or may not have .invoke
        answer = agent.run(user_input)
        return jsonify({"output": answer})
    except Exception as e:
        print("Agent error:", e, file=sys.stderr)
        return jsonify({"error": str(e)}), 500


@app.route("/chat", methods=["GET", "POST"])
def chat_form():
    """
    HTML form handler. Reads textarea 'user_input', shows response on the same page.
    """
    user_input = ""
    answer = ""

    if request.method == "POST":
        user_input = request.form.get("user_input", "").strip()
        if user_input:
            try:
                answer = agent.run(user_input)
            except Exception as e:
                answer = f"Error: {e}"

    # Re-render the chat template with the last message & answer
    return render_template(
        "chat.html",
        last_user_input=user_input,
        last_answer=answer,
    )


if __name__ == "__main__":
    # Debug server for local testing
    app.run(host="127.0.0.1", port=5000, debug=True)
