from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLM_MODEL, get_known_games

_llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

_route_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a router for a board game rules chatbot. "
        "Given a user question, return the slug of the game it is about from the list below, "
        "or return the word 'none' if the game is not in the list. "
        "Return only the slug or 'none', nothing else.\n\n"
        "Available games: {games}"
    )),
    ("user", "{question}"),
])

_route_chain = _route_prompt | _llm | StrOutputParser()


def route_game(question: str) -> str | None:
    known = get_known_games()
    if not known:
        return None
    result = _route_chain.invoke({"question": question, "games": ", ".join(known)}).strip().lower()
    return result if result in known else None
