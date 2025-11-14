from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import Tool

PROMPT = """
You are a relevance checker.

Given:
Context: {context}
Question: {question}

Respond with either "relevant" or "irrelevant".
"""

def build_context_relevance_tool(llm):
    prompt = PromptTemplate.from_template(PROMPT)

    chain = prompt | llm | StrOutputParser()

    def _run(context, question):
        return chain.invoke({"context": context, "question": question})

    return Tool(
        name="ContextRelevanceChecker",
        func=_run,
        description="Checks if the provided context is relevant to the question"
    )
