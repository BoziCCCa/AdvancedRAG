from embedding import embeddings
from config import TOP_K


def split_queries(queries_text: str) -> list[str]:
    return [q.strip() for q in queries_text.strip().splitlines() if q.strip()]

def _query_index(index, vector: list, game: str | None, top_k: int):
    kwargs: dict = {"vector": vector, "top_k": top_k, "include_metadata": True}
    if game:
        kwargs["filter"] = {"game": {"$eq": game}}
    return index.query(**kwargs).matches

def naive_retrieve(index, question: str, game: str | None = None, top_k: int = TOP_K) -> list:
    vector = embeddings.embed_query(question)
    return _query_index(index, vector, game, top_k)

def hyde_retrieve(index, hyde_doc: str, game: str | None = None, top_k: int = TOP_K) -> list:
    vector = embeddings.embed_query(hyde_doc)
    return _query_index(index, vector, game, top_k)

def ragfusion_retrieve(
    index, queries: list[str], game: str | None = None, top_k: int = TOP_K
) -> list:
    per_query = [
        _query_index(index, embeddings.embed_query(q), game, top_k) for q in queries
    ]
    return reciprocal_rank_fusion(per_query)

def reciprocal_rank_fusion(results: list[list], k: int = 60) -> list:
    scores: dict[str, dict] = {}
    for result_list in results:
        for rank, match in enumerate(result_list):
            doc_id = match.id
            if doc_id not in scores:
                scores[doc_id] = {"score": 0.0, "match": match}
            scores[doc_id]["score"] += 1.0 / (k + rank + 1)
    return [v["match"] for v in sorted(scores.values(), key=lambda x: x["score"], reverse=True)]
