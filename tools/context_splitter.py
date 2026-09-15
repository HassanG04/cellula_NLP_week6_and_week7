from agent.agent_runner import Tool


def build_context_splitter_tool(llm):
    def split(text):
        return llm.invoke(
            'Return only JSON with string keys "context" and "question". '
            "Separate background facts from the question; use empty context if absent.\nInput:\n"
            + text
        )

    return Tool("ContextSplitter", split)
