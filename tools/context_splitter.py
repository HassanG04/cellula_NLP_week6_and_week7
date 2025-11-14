from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import Tool

PROMPT = """
Separate the user's input into:

1. Background Context
2. Actual Question

Return JSON:
{
"context": "...",
"question": "..."
}

Input:
{input}
"""

def build_context_splitter_tool(llm):
    prompt = PromptTemplate.from_template(PROMPT)

    chain = prompt | llm | StrOutputParser()

    return Tool(
        name="ContextSplitter",
        func=chain.invoke,
        description="Splits context from question"
    )
