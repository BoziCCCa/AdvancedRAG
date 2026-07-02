from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLM_MODEL

_llm = ChatOpenAI(model=LLM_MODEL, temperature=0.3)

_hyde_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are simulating a board game rulebook author. "
        "Write a short rulebook passage (2–4 sentences) that would directly answer the question below, "
        "in the style of an official rulebook. Do not say you are generating a hypothetical passage."
    )),
    ("user", "{question}"),
])

_hyde_chain = _hyde_prompt | _llm | StrOutputParser()


def generate_hypothetical_document(question: str) -> str:
    return _hyde_chain.invoke({"question": question})
