from agent.agent_runner import Tool


def build_context_presence_tool(llm):
    def judge(text):
        verdict = (
            llm.invoke(
                "Does this input contain background facts beyond a question? Reply only yes or no.\n"
                + text
            )
            .strip()
            .lower()
        )
        if verdict not in {"yes", "no"}:
            raise ValueError("invalid presence verdict")
        return verdict == "yes"

    return Tool("ContextPresenceJudge", judge)
