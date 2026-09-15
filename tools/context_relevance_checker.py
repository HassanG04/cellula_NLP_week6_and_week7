from agent.agent_runner import Tool


def build_context_relevance_tool(llm):
    def judge(context, question):
        verdict = (
            llm.invoke(
                f"Is the context relevant to the question? Reply only relevant or irrelevant.\nContext: {context}\nQuestion: {question}"
            )
            .strip()
            .lower()
        )
        if verdict not in {"relevant", "irrelevant"}:
            raise ValueError("invalid relevance verdict")
        return verdict == "relevant"

    return Tool("ContextRelevanceChecker", judge)
