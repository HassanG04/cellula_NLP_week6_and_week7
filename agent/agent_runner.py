# agent/agent_runner.py

import json
from typing import Sequence

from langchain_core.language_models import BaseLanguageModel
from langchain_core.tools import BaseTool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


class SimpleContextAgent:
    """
    A very simple "agent" that wires together your tools manually:

    1. Uses ContextSplitter to break input into context + question.
    2. Uses ContextPresenceJudge to see if there is useful context.
    3. Uses WebSearchTool to fetch extra context when needed.
    4. Optionally uses ContextRelevanceChecker to drop irrelevant context.
    5. Calls the LLM with {context, question} to produce the final answer.

    It exposes:
        - .invoke({"input": "<user text>"}) -> {"output": "<answer>"}
        - .run("<user text>") -> "<answer>"

    So your existing Flask code with agent.invoke(...) still works.
    """

    def __init__(self, llm: BaseLanguageModel, tools: Sequence[BaseTool]):
        self.llm = llm
        self.tools = {t.name: t for t in tools}

        # Grab tools by name (based on your build_* functions)
        self.splitter = self.tools.get("ContextSplitter")
        self.presence = self.tools.get("ContextPresenceJudge")
        self.relevance = self.tools.get("ContextRelevanceChecker")
        self.web = self.tools.get("WebSearchTool")

        # Build a simple answering chain
        prompt = ChatPromptTemplate.from_template(
            "You are a helpful assistant.\n"
            "You may be given some background context and a question.\n"
            "Use the context if it looks helpful, but do not mention the tools.\n\n"
            "Background context:\n{context}\n\n"
            "User question:\n{question}\n\n"
            "Answer clearly in natural language."
        )
        self.answer_chain = prompt | self.llm | StrOutputParser()

    # ---------- internal helpers ----------

    def _split_input(self, user_input: str):
        """Use ContextSplitter to get (context, question)."""
        if not self.splitter:
            return "", user_input

        try:
            # In your tool, func = chain.invoke, which expects {"input": ...}
            raw = self.splitter.func({"input": user_input})
            data = json.loads(raw)
            context = data.get("context", "") or ""
            question = data.get("question", "") or user_input
            return context, question
        except Exception:
            return "", user_input

    def _ensure_context(self, context: str, question: str) -> str:
        """Optionally use relevance + web search to improve context."""
        # If we have some context, optionally filter by relevance
        if context.strip() and self.relevance:
            try:
                verdict = self.relevance.func(context=context, question=question)
                if isinstance(verdict, str) and "irrelevant" in verdict.lower():
                    context = ""
            except Exception:
                pass

        # If still no context, try web search
        if not context.strip() and self.web:
            try:
                # WebSearchTool.func expects a simple string
                context = self.web.func(question)
            except Exception:
                pass

        return context

    # ---------- public API ----------

    def invoke(self, inputs: dict):
        """
        Agent-style interface:
            inputs: {"input": "<user text>"}
            returns: {"output": "<answer>"}
        """
        user_input = inputs.get("input", "")
        if not isinstance(user_input, str):
            user_input = str(user_input)

        # 1) Split into context + question
        context, question = self._split_input(user_input)

        # 2) Use ContextPresenceJudge to decide if context is actually present
        if self.presence:
            try:
                verdict = self.presence.func({"input": user_input})
                # You can tune this condition depending on your prompt wording
                if isinstance(verdict, str) and "no context" in verdict.lower():
                    context = ""
            except Exception:
                pass

        # 3) Fix / enrich context if needed
        context = self._ensure_context(context, question)

        # 4) Final answer from LLM
        answer = self.answer_chain.invoke(
            {"context": context, "question": question}
        )
        return {"output": answer}

    def run(self, user_input: str) -> str:
        """Convenience wrapper: returns just the answer string."""
        return self.invoke({"input": user_input})["output"]


def build_agent(llm: BaseLanguageModel, tools: Sequence[BaseTool]):
    """Factory used by app.py"""
    return SimpleContextAgent(llm, tools)
