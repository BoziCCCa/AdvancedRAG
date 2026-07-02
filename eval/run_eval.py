"""
RAGAS evaluation harness.

Usage:
    python eval/run_eval.py
    python eval/run_eval.py --techniques naive ragfusion hyde
    python eval/run_eval.py --no-crag
    python eval/run_eval.py --index flat raptor
"""
from __future__ import annotations

import sys
import csv
import argparse
import itertools
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
# Import old-style metrics directly — they subclass Metric and are accepted by evaluate().
# The new collections metrics subclass SimpleBaseMetric (different hierarchy) and are rejected.
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
# Import from base modules directly to bypass the DeprecationHelper wrappers in ragas.llms/embeddings.
from ragas.llms.base import LangchainLLMWrapper
from ragas.embeddings.base import LangchainEmbeddingsWrapper

from graph import run_graph
from config import INDEX_FLAT, INDEX_RAPTOR, LLM_MODEL, EMBEDDING_MODEL

_ragas_llm = LangchainLLMWrapper(ChatOpenAI(model=LLM_MODEL, temperature=0))
_ragas_emb = LangchainEmbeddingsWrapper(OpenAIEmbeddings(model=EMBEDDING_MODEL))


def _fresh_metrics() -> list:
    return [
        Faithfulness(llm=_ragas_llm),
        AnswerRelevancy(llm=_ragas_llm, embeddings=_ragas_emb),
        ContextPrecision(llm=_ragas_llm),
        ContextRecall(llm=_ragas_llm),
    ]


def load_questions(csv_path: str) -> list[dict]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_configuration(
    questions: list[dict],
    technique: str,
    use_crag: bool,
    index_name: str,
) -> dict:
    q_texts, answers, contexts, references = [], [], [], []

    for row in questions:
        question = row["question"]
        reference = row["reference"]

        print(f"    Q: {question[:70]}…")
        result = run_graph(question, technique=technique, use_crag=use_crag, index_name=index_name)

        answer = result.get("answer", "")
        docs = result.get("documents", [])

        # Skip routing rejections — not meaningful to score
        if answer.startswith("I'm sorry, that game isn't"):
            print(f"      → skipped (unknown game)")
            continue

        q_texts.append(question)
        answers.append(answer)
        contexts.append(docs if docs else [answer])
        references.append(reference)

    return {"questions": q_texts, "answers": answers, "contexts": contexts, "references": references}


def score_configuration(data: dict) -> dict:
    if not data["questions"]:
        return {}

    samples = [
        SingleTurnSample(
            user_input=q,
            response=a,
            retrieved_contexts=c,
            reference=r,
        )
        for q, a, c, r in zip(
            data["questions"], data["answers"], data["contexts"], data["references"]
        )
    ]

    dataset = EvaluationDataset(samples=samples)
    result = evaluate(dataset=dataset, metrics=_fresh_metrics(), show_progress=False)
    return dict(result._repr_dict)


def main():
    parser = argparse.ArgumentParser(description="Run RAGAS evaluation over AdvancedRAG configurations.")
    parser.add_argument("--techniques", nargs="+", default=["naive", "ragfusion", "hyde"],
                        choices=["naive", "ragfusion", "hyde"])
    parser.add_argument("--index", nargs="+", default=["flat"], choices=["flat", "raptor"])
    parser.add_argument("--no-crag", action="store_true", help="Evaluate without CRAG only")
    parser.add_argument("--questions", default=str(Path(__file__).parent / "questions.csv"))
    parser.add_argument("--output", default=str(Path(__file__).parent / "results.csv"))
    args = parser.parse_args()

    questions = load_questions(args.questions)
    index_map = {"flat": INDEX_FLAT, "raptor": INDEX_RAPTOR}
    crag_options = [False] if args.no_crag else [True, False]

    rows = []

    for technique, use_crag, idx_key in itertools.product(args.techniques, crag_options, args.index):
        label = f"{technique} | crag={use_crag} | index={idx_key}"
        print(f"\n=== {label} ===")

        data = run_configuration(questions, technique, use_crag, index_map[idx_key])
        if not data["questions"]:
            print("  No scoreable samples, skipping.")
            continue

        print(f"  Scoring {len(data['questions'])} samples with RAGAS…")
        scores = score_configuration(data)

        row = {"technique": technique, "crag": use_crag, "index": idx_key,
               "n_samples": len(data["questions"])}
        for k, v in scores.items():
            row[k] = round(float(v), 4) if v is not None else None
        rows.append(row)
        print(f"  → {row}")

    if not rows:
        print("\nNo results collected.")
        return

    df = pd.DataFrame(rows)
    print("\n\n=== Results ===")
    print(df.to_string(index=False))
    df.to_csv(args.output, index=False)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
