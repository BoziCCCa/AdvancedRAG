import os
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import EMBEDDING_MODEL

# Standardized env var (fixes old OPANAI_API_KEY typo)
os.environ.setdefault("OPENAI_API_KEY", os.environ.get("OPENAI_API_KEY", ""))

embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)


def split_documents(documents: list, chunk_size: int = 300, chunk_overlap: int = 100) -> list:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(documents)


def calculate_chunk_ids(chunks: list) -> list:
    for i, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 0)
        chunk.metadata["id"] = f"{source}:{page}:{i}"
    return chunks


def embed_and_index_documents(
    index, documents: list, chunk_size: int = 300, chunk_overlap: int = 100
) -> None:
    from pinecone_init import add_vectors_to_database

    chunks = split_documents(documents, chunk_size, chunk_overlap)
    chunks = calculate_chunk_ids(chunks)

    texts = [c.page_content for c in chunks]
    embeds = embeddings.embed_documents(texts)

    vectors = [
        {
            "id": chunk.metadata["id"],
            "values": embed,
            "metadata": {
                "page_content": chunk.page_content,
                "game": chunk.metadata.get("game", "unknown"),
                "source": chunk.metadata.get("source", ""),
                "page": chunk.metadata.get("page", 0),
            },
        }
        for chunk, embed in zip(chunks, embeds)
    ]

    add_vectors_to_database(index, vectors)
    print(f"Indexed {len(vectors)} chunks.")
