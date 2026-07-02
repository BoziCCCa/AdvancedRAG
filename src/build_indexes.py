"""
One-off CLI for building Pinecone indexes.

Usage:
    python build_indexes.py --flat          # build flat index only
    python build_indexes.py --raptor        # build RAPTOR index only
    python build_indexes.py --all           # build both
"""
import sys
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from doc_loading import load_documents
from embedding import embed_and_index_documents
from pinecone_init import initialize_pinecone
from config import INDEX_FLAT


def build_flat_index(data_dir: str = "data") -> None:
    documents = load_documents(data_dir)
    print(f"Loaded {len(documents)} pages from {data_dir}/")
    index = initialize_pinecone(INDEX_FLAT)
    embed_and_index_documents(index, documents)
    print(f"Flat index '{INDEX_FLAT}' ready.")


def build_raptor_index_cmd(data_dir: str = "data") -> None:
    from raptor import build_raptor_index

    documents = load_documents(data_dir)
    print(f"Loaded {len(documents)} pages from {data_dir}/")
    build_raptor_index(documents)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Pinecone indexes for AdvancedRAG.")
    parser.add_argument("--flat", action="store_true", help="Build flat dense index")
    parser.add_argument("--raptor", action="store_true", help="Build RAPTOR hierarchical index")
    parser.add_argument("--all", action="store_true", help="Build both indexes")
    parser.add_argument("--data-dir", default="data", help="Directory containing PDF rulebooks")
    args = parser.parse_args()

    if not (args.flat or args.raptor or args.all):
        parser.print_help()
        return

    if args.all or args.flat:
        build_flat_index(args.data_dir)

    if args.all or args.raptor:
        build_raptor_index_cmd(args.data_dir)


if __name__ == "__main__":
    main()
