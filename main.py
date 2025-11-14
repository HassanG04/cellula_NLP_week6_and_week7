from langchain_community.llms import Ollama

from tools.context_presence_judge import build_context_presence_tool
from tools.web_search_tool import build_web_search_tool
from tools.context_relevance_checker import build_context_relevance_tool
from tools.context_splitter import build_context_splitter_tool
from agent.agent_runner import build_agent
import sys
print("Running with:", sys.executable)
import sys
print("RUNNING WITH PYTHON:", sys.executable)

def main():
    model_name = "qwen3:4b"
    llm = Ollama(model=model_name)

    tools = [
        build_context_presence_tool(llm),
        build_web_search_tool(),
        build_context_relevance_tool(llm),
        build_context_splitter_tool(llm),
    ]

    agent = build_agent(llm, tools)

    print("Type 'exit' to quit")
    while True:
        query = input("\nUser: ")
        if query.lower() == "exit":
            break
        response = agent.invoke({"input": query})
        print("Assistant:", response["output"])

if __name__ == "__main__":
    main()
