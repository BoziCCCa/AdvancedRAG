import os
from typing import Literal
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLM_MODEL

_llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

_grade_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a strict document relevance grader for a board game rules chatbot.\n\n"
        "Evaluate whether the retrieved documents contain a DIRECT and EXPLICIT answer to the question. "
        "Be strict — general mentions or tangentially related content do not count.\n\n"
        "Return exactly one word:\n"
        "- 'correct'   — the documents explicitly and completely answer the question with no gaps\n"
        "- 'ambiguous' — the documents are related but do not fully or directly answer the question; "
        "key details are missing, implied, or only partially covered\n"
        "- 'incorrect' — the documents do not address the question at all\n\n"
        "When in doubt between 'correct' and 'ambiguous', choose 'ambiguous'."
    )),
    ("user", "Question: {question}\n\nDocuments:\n{documents}"),
])

_refine_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a context refiner. Given retrieved documents and a question, "
        "extract only the sentences and paragraphs directly relevant to answering the question. "
        "Discard irrelevant content."
    )),
    ("user", "Question: {question}\n\nDocuments:\n{documents}\n\nRelevant content only:"),
])

_grade_chain = _grade_prompt | _llm | StrOutputParser()
_refine_chain = _refine_prompt | _llm | StrOutputParser()

_GRADE_SCORES = {"correct": 0.9, "ambiguous": 0.5, "incorrect": 0.1}


def grade_documents(
    question: str, documents: list[str]
) -> tuple[Literal["correct", "ambiguous", "incorrect"], float]:
    docs_text = "\n\n".join(documents)
    raw = _grade_chain.invoke({"question": question, "documents": docs_text}).strip().lower()
    grade: Literal["correct", "ambiguous", "incorrect"] = raw if raw in _GRADE_SCORES else "ambiguous"  # type: ignore[assignment]
    return grade, _GRADE_SCORES[grade]


def knowledge_refine(question: str, documents: list[str]) -> list[str]:
    docs_text = "\n\n".join(documents)
    refined = _refine_chain.invoke({"question": question, "documents": docs_text})
    return [refined]


def web_search(question: str, game: str | None = None) -> list[str]:
    from tavily import TavilyClient

    client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    query = f"{game} board game rules {question}" if game else f"board game rules {question}"
    response = client.search(query=query, max_results=3)
    return [r.get("content", "") for r in response.get("results", []) if r.get("content")]
