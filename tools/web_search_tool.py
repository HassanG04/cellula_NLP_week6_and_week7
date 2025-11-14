from langchain_core.tools import Tool
import wikipedia

def simulated_web_search(query: str):
    try:
        return wikipedia.summary(query, sentences=3)
    except:
        return "No results found."

def build_web_search_tool():
    return Tool(
        name="WebSearchTool",
        func=simulated_web_search,
        description="Searches the web to retrieve missing context"
    )
