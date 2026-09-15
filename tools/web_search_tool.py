from agent.agent_runner import Tool


def build_web_search_tool():
    def search(query):
        import wikipedia

        return wikipedia.summary(query, sentences=3, auto_suggest=False)

    return Tool("WebSearchTool", search)
