from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.tools import Tool

def build_context_presence_tool(llm):
    with open("prompts/context_judge_prompt.txt") as f:
        text = f.read()

    prompt = PromptTemplate.from_template(text)

    chain = prompt | llm | StrOutputParser()

    return Tool(
        name="ContextPresenceJudge",
        func=chain.invoke,
        description="Checks if context is present in user input"
    )
