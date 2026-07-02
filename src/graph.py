from __future__ import annotations

from typing import Optional
from typing_extensions import TypedDict, Literal
from langgraph.graph import StateGraph, START, END

from config import INDEX_FLAT, Technique


class RAGState(TypedDict):
    question: str
    technique: Technique
    use_crag: bool
    index_name: str
    game: Optional[str]
    queries: list[str]
    documents: list[str]
    grade: str
    answer: str


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

def route_game_node(state: RAGState) -> RAGState:
    from routing import route_game
    return {**state, "game": route_game(state["question"])}


def not_found_node(state: RAGState) -> RAGState:
    from config import get_known_games
    games = ", ".join(get_known_games())
    return {
        **state,
        "answer": (
            f"I'm sorry, that game isn't in the available rulebooks. "
            f"Supported games: {games}."
        ),
    }


def naive_node(state: RAGState) -> RAGState:
    from pinecone_init import initialize_pinecone
    from retrieval_and_ranking import naive_retrieve
    from rag_fusion_and_generation import matches_to_docs

    index = initialize_pinecone(state["index_name"])
    matches = naive_retrieve(index, state["question"], game=state["game"])
    return {**state, "documents": matches_to_docs(matches)}


def ragfusion_node(state: RAGState) -> RAGState:
    from pinecone_init import initialize_pinecone
    from retrieval_and_ranking import split_queries, ragfusion_retrieve
    from rag_fusion_and_generation import matches_to_docs, multi_query_chain

    index = initialize_pinecone(state["index_name"])
    queries_text = multi_query_chain.invoke({"question": state["question"]})
    queries = split_queries(queries_text) or [state["question"]]
    matches = ragfusion_retrieve(index, queries, game=state["game"])
    return {**state, "queries": queries, "documents": matches_to_docs(matches)}


def hyde_node(state: RAGState) -> RAGState:
    from pinecone_init import initialize_pinecone
    from hyde import generate_hypothetical_document
    from retrieval_and_ranking import hyde_retrieve
    from rag_fusion_and_generation import matches_to_docs

    index = initialize_pinecone(state["index_name"])
    hyde_doc = generate_hypothetical_document(state["question"])
    matches = hyde_retrieve(index, hyde_doc, game=state["game"])
    return {**state, "documents": matches_to_docs(matches)}


def grade_node(state: RAGState) -> RAGState:
    from crag import grade_documents
    grade, _ = grade_documents(state["question"], state["documents"])
    return {**state, "grade": grade}


def refine_node(state: RAGState) -> RAGState:
    from crag import knowledge_refine
    return {**state, "documents": knowledge_refine(state["question"], state["documents"])}


def websearch_node(state: RAGState) -> RAGState:
    from crag import web_search
    return {**state, "documents": web_search(state["question"], state["game"])}


def refine_plus_websearch_node(state: RAGState) -> RAGState:
    from crag import knowledge_refine, web_search
    refined = knowledge_refine(state["question"], state["documents"])
    web_docs = web_search(state["question"], state["game"])
    return {**state, "documents": refined + web_docs}


def generate_node(state: RAGState) -> RAGState:
    from rag_fusion_and_generation import map_chain, generate_chain

    docs = state["documents"]
    if not docs:
        return {
            **state,
            "answer": "I couldn't find relevant information to answer your question.",
        }
    summaries = [
        map_chain.invoke({"question": state["question"], "context": doc})
        for doc in docs[:5]
    ]
    answer = generate_chain.invoke(
        {"question": state["question"], "context": "\n\n".join(summaries)}
    )
    return {**state, "answer": answer}


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------

def _after_route(state: RAGState) -> str:
    if state.get("game") is None:
        return "not_found"
    return state["technique"]


def _after_retrieve(state: RAGState) -> str:
    return "grade" if state.get("use_crag") else "generate"


def _after_grade(state: RAGState) -> str:
    return state.get("grade", "ambiguous")


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    g = StateGraph(RAGState)

    g.add_node("route_game", route_game_node)
    g.add_node("not_found", not_found_node)
    g.add_node("naive", naive_node)
    g.add_node("ragfusion", ragfusion_node)
    g.add_node("hyde", hyde_node)
    g.add_node("grade", grade_node)
    g.add_node("refine", refine_node)
    g.add_node("websearch", websearch_node)
    g.add_node("refine_plus_websearch", refine_plus_websearch_node)
    g.add_node("generate", generate_node)

    g.add_edge(START, "route_game")

    g.add_conditional_edges(
        "route_game",
        _after_route,
        {
            "not_found": "not_found",
            "naive": "naive",
            "ragfusion": "ragfusion",
            "hyde": "hyde",
        },
    )

    for retrieval_node in ["naive", "ragfusion", "hyde"]:
        g.add_conditional_edges(
            retrieval_node,
            _after_retrieve,
            {"grade": "grade", "generate": "generate"},
        )

    g.add_conditional_edges(
        "grade",
        _after_grade,
        {
            "correct": "refine",
            "ambiguous": "refine_plus_websearch",
            "incorrect": "websearch",
        },
    )

    for crag_node in ["refine", "websearch", "refine_plus_websearch"]:
        g.add_edge(crag_node, "generate")

    g.add_edge("generate", END)
    g.add_edge("not_found", END)

    return g


_compiled = None


def _get_compiled():
    global _compiled
    if _compiled is None:
        _compiled = build_graph().compile()
    return _compiled


def run_graph(
    question: str,
    technique: Technique = "ragfusion",
    use_crag: bool = True,
    index_name: str = INDEX_FLAT,
) -> dict:
    compiled = _get_compiled()
    initial_state: RAGState = {
        "question": question,
        "technique": technique,
        "use_crag": use_crag,
        "index_name": index_name,
        "game": None,
        "queries": [],
        "documents": [],
        "grade": "",
        "answer": "",
    }
    return compiled.invoke(initial_state)


def save_graph_png(path: str = "graph.png") -> None:
    compiled = _get_compiled()
    try:
        png_bytes = compiled.get_graph().draw_mermaid_png()
        with open(path, "wb") as f:
            f.write(png_bytes)
        print(f"Graph saved to {path}")
    except Exception as e:
        print(f"Could not render PNG ({e}). Saving Mermaid source instead.")
        mermaid = compiled.get_graph().draw_mermaid()
        with open(path.replace(".png", ".mmd"), "w") as f:
            f.write(mermaid)


if __name__ == "__main__":
    save_graph_png()
