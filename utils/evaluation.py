"""Real ROUGE-1, ROUGE-2, and ROUGE-L evaluation on the held-out 5-record test split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from models.summarizer import load_active_bundle, summarize_with_bundle

SPLITS_CSV_PATH = Path("data") / "dataset_splits.csv"
EVALUATION_RESULTS_PATH = Path("data") / "evaluation_results.csv"


@dataclass(frozen=True)
class RougeScores:
    """ROUGE-1, ROUGE-2, and ROUGE-L F1 scores (0.0–1.0) for a summary pair."""

    rouge1: float
    rouge2: float
    rougeL: float


@dataclass(frozen=True)
class TestEvaluationReport:
    """Summary of evaluating the held-out 5-record testing split."""

    total_records: int
    evaluated_count: int
    failed_records: list[dict[str, str]]
    is_complete: bool
    model_label: str
    is_finetuned: bool
    avg_rouge1: float | None
    avg_rouge2: float | None
    avg_rougeL: float | None
    results_df: pd.DataFrame


def compute_rouge_pair(prediction: str, reference: str) -> RougeScores:
    """Compute stemmed ROUGE-1, ROUGE-2, and ROUGE-L F1 scores between prediction and reference."""
    pred = (prediction or "").strip()
    ref = (reference or "").strip()
    if not pred:
        raise ValueError("AI-generated summary is empty.")
    if not ref:
        raise ValueError("Human reference summary is empty.")

    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(ref, pred)
    return RougeScores(
        rouge1=float(scores["rouge1"].fmeasure),
        rouge2=float(scores["rouge2"].fmeasure),
        rougeL=float(scores["rougeL"].fmeasure),
    )


def evaluate_test_split(
    splits_path: Path | str = SPLITS_CSV_PATH,
    output_csv: Path | str = EVALUATION_RESULTS_PATH,
    param_overrides: dict[str, Any] | None = None,
) -> TestEvaluationReport:
    """Evaluate all 5 testing records and save individual results to data/evaluation_results.csv."""
    splits_file = Path(splits_path)
    if not splits_file.exists():
        raise FileNotFoundError(f"Split file not found at {splits_file}. Run models/train.py first.")

    df = pd.read_csv(splits_file)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    total = len(test_df)
    if total != 5:
        raise ValueError(f"Expected exactly 5 testing records, found {total} in {splits_file}.")

    info, bundle = load_active_bundle()

    rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    for _, record in test_df.iterrows():
        article_id = str(record["id"])
        article_text = str(record["article"])
        human_ref = str(record["highlights"])

        try:
            gen = summarize_with_bundle(
                text=article_text,
                info=info,
                bundle=bundle,
                param_overrides=param_overrides,
            )
            rouge = compute_rouge_pair(prediction=gen.summary, reference=human_ref)
            rows.append(
                {
                    "Article ID": article_id,
                    "AI-generated summary": gen.summary,
                    "Human reference summary": human_ref,
                    "ROUGE-1": round(rouge.rouge1, 4),
                    "ROUGE-2": round(rouge.rouge2, 4),
                    "ROUGE-L": round(rouge.rougeL, 4),
                    "Model": info.model_label,
                }
            )
        except Exception as exc:
            failed.append({"Article ID": article_id, "Error": str(exc)})

    results_df = pd.DataFrame(rows)
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not results_df.empty:
        results_df.to_csv(out_path, index=False)

    is_complete = len(rows) == total and len(failed) == 0
    avg_r1 = round(float(results_df["ROUGE-1"].mean()), 4) if is_complete else None
    avg_r2 = round(float(results_df["ROUGE-2"].mean()), 4) if is_complete else None
    avg_rl = round(float(results_df["ROUGE-L"].mean()), 4) if is_complete else None

    return TestEvaluationReport(
        total_records=total,
        evaluated_count=len(rows),
        failed_records=failed,
        is_complete=is_complete,
        model_label=info.model_label,
        is_finetuned=info.is_finetuned,
        avg_rouge1=avg_r1,
        avg_rouge2=avg_r2,
        avg_rougeL=avg_rl,
        results_df=results_df,
    )


if __name__ == "__main__":
    report = evaluate_test_split()
    print(f"Model Used : {report.model_label} (fine-tuned={report.is_finetuned})")
    print(f"Evaluated  : {report.evaluated_count} / {report.total_records}")
    if report.is_complete:
        print(f"Avg ROUGE-1: {report.avg_rouge1:.4f} ({report.avg_rouge1 * 100:.2f}%)")
        print(f"Avg ROUGE-2: {report.avg_rouge2:.4f} ({report.avg_rouge2 * 100:.2f}%)")
        print(f"Avg ROUGE-L: {report.avg_rougeL:.4f} ({report.avg_rougeL * 100:.2f}%)")
        print("Note: ROUGE measures lexical text overlap, not factual accuracy.")
    else:
        print("INCOMPLETE EVALUATION — failed records:", report.failed_records)
        raise SystemExit(1)
