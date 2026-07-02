import numpy as np
from sklearn.mixture import GaussianMixture
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from config import LLM_MODEL, INDEX_RAPTOR
from embedding import embeddings, split_documents
from pinecone_init import initialize_pinecone, add_vectors_to_database

_llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

_summarize_prompt = ChatPromptTemplate.from_messages([
    ("system", "Summarize the following board game rule passages into a coherent paragraph that captures the key rules:"),
    ("user", "{text}"),
])
_summarize_chain = _summarize_prompt | _llm | StrOutputParser()


def _reduce_and_cluster(embed_matrix: np.ndarray, n_clusters: int) -> np.ndarray:
    import umap

    n_samples = len(embed_matrix)
    n_components = min(10, n_samples - 2)
    if n_components < 2:
        return np.zeros(n_samples, dtype=int)

    reduced = umap.UMAP(
        n_components=n_components, random_state=42, n_jobs=1
    ).fit_transform(embed_matrix)

    gm = GaussianMixture(n_components=n_clusters, random_state=42, n_init=3)
    return gm.fit_predict(reduced) # type: ignore[assignment]


def build_raptor_index(documents: list, max_levels: int = 3):
    index = initialize_pinecone(INDEX_RAPTOR)

    chunks = split_documents(documents, chunk_size=100, chunk_overlap=20)
    texts = [c.page_content for c in chunks]
    games = [c.metadata.get("game", "unknown") for c in chunks]

    print(f"RAPTOR: embedding {len(texts)} leaf chunks …")
    leaf_embeddings = embeddings.embed_documents(texts)

    leaf_vectors = [
        {
            "id": f"leaf_{i}",
            "values": embed,
            "metadata": {
                "page_content": text,
                "game": game,
                "level": 0,
            },
        }
        for i, (text, game, embed) in enumerate(zip(texts, games, leaf_embeddings))
    ]
    add_vectors_to_database(index, leaf_vectors)
    print(f"RAPTOR level 0: {len(leaf_vectors)} leaf nodes upserted.")

    current_texts = texts
    current_games = games
    current_embeds = np.array(leaf_embeddings)

    for level in range(1, max_levels + 1):
        n = len(current_texts)
        if n < 4:
            print(f"RAPTOR: stopping at level {level} — only {n} nodes remain.")
            break

        n_clusters = max(2, n // 4)
        labels = _reduce_and_cluster(current_embeds, n_clusters)

        next_texts: list[str] = []
        next_games: list[str] = []
        summary_vectors: list[dict] = []

        for cid in range(n_clusters):
            idxs = np.where(labels == cid)[0]
            if len(idxs) == 0:
                continue
            cluster_texts = [current_texts[i] for i in idxs]
            cluster_game = current_games[int(idxs[0])]

            combined = "\n\n".join(cluster_texts)[:4000]
            summary = _summarize_chain.invoke({"text": combined})

            embed = embeddings.embed_query(summary)
            summary_vectors.append(
                {
                    "id": f"level{level}_cluster{cid}",
                    "values": embed,
                    "metadata": {
                        "page_content": summary,
                        "game": cluster_game,
                        "level": level,
                    },
                }
            )
            next_texts.append(summary)
            next_games.append(cluster_game)

        if not summary_vectors:
            break

        add_vectors_to_database(index, summary_vectors)
        print(f"RAPTOR level {level}: {len(summary_vectors)} summary nodes upserted.")

        current_embeds = np.array(embeddings.embed_documents(next_texts))
        current_texts = next_texts
        current_games = next_games

    print(f"RAPTOR index '{INDEX_RAPTOR}' build complete.")
    return index
