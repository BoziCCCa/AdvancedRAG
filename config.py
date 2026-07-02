from typing import Literal
from pathlib import Path

LLM_MODEL = "gpt-4o-mini-2024-07-18"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536

INDEX_FLAT = "quickstart-index"
INDEX_RAPTOR = "raptor-index"

TOP_K = 5

DATA_DIR = Path(__file__).parent / "data"

Technique = Literal["naive", "ragfusion", "hyde"]


def get_known_games() -> list[str]:
    return sorted(p.stem.lower().replace(" ", "_") for p in DATA_DIR.glob("*.pdf"))
