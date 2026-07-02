import os
import time
from pinecone import Pinecone, ServerlessSpec
from config import EMBEDDING_DIM, INDEX_FLAT


def initialize_pinecone(index_name: str = INDEX_FLAT):
    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    existing = {idx.name for idx in pc.list_indexes()}
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=EMBEDDING_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(index_name).status["ready"]:
            time.sleep(1)
    return pc.Index(index_name)


def add_vectors_to_database(index, vectors: list[dict]) -> None:
    batch_size = 100
    for i in range(0, len(vectors), batch_size):
        index.upsert(vectors=vectors[i : i + batch_size])
