"""Dataset collection, 40/5/5 splitting, BART fine-tuning pipeline, and validation tuning."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

import pandas as pd

from models.summarizer import (
    FINETUNED_MODEL_DIR,
    PRETRAINED_MODEL_ID,
    TUNED_PARAMS_PATH,
    load_active_bundle,
    summarize_with_bundle,
)
from utils.evaluation import compute_rouge_pair

RANDOM_SEED = 42
SAMPLE_DATASET_PATH = Path("data") / "sample_dataset.csv"
SPLITS_CSV_PATH = Path("data") / "dataset_splits.csv"
TRAINING_REPORT_PATH = Path("data") / "training_report.json"
VALIDATION_TUNING_PATH = Path("data") / "validation_tuning.json"


def _is_valid_sample_csv(path: Path) -> bool:
    """Return True if sample_dataset.csv exists and contains 50 valid unique records."""
    if not path.exists():
        return False
    try:
        df = pd.read_csv(path)
        required = {"id", "article", "highlights"}
        if not required.issubset(df.columns):
            return False
        if len(df) != 50:
            return False
        if df["id"].nunique() != 50:
            return False
        if df["article"].isna().any() or df["highlights"].isna().any():
            return False
        return True
    except Exception:
        return False


def collect_dataset(output_path: Path | str = SAMPLE_DATASET_PATH, force: bool = False) -> pd.DataFrame:
    """Collect exactly 50 genuine CNN/DailyMail records and save to data/sample_dataset.csv."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    if not force and _is_valid_sample_csv(out_file):
        return pd.read_csv(out_file)

    rows: list[dict[str, str]] = []
    seen_ids: set[str] = set()

    # Load from Hugging Face Hub Parquet directly to avoid Windows symlink/cache issues,
    # with datasets.load_dataset as secondary option.
    source_df: pd.DataFrame | None = None
    try:
        from huggingface_hub import hf_hub_download

        cache_dir = Path("data") / "cnn_dailymail_parquet"
        cache_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = hf_hub_download(
            repo_id="abisee/cnn_dailymail",
            filename="3.0.0/test-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=str(cache_dir),
        )
        source_df = pd.read_parquet(parquet_path)
    except Exception as primary_exc:
        try:
            from datasets import load_dataset

            ds = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test[:100]")
            source_df = ds.to_pandas()
        except Exception as fallback_exc:
            raise RuntimeError(
                f"Failed to download CNN/DailyMail dataset: {primary_exc} | {fallback_exc}"
            ) from fallback_exc

    for _, item in source_df.iterrows():
        rec_id = str(item.get("id", "")).strip()
        article = str(item.get("article", "")).strip()
        highlights = str(item.get("highlights", "")).strip()
        if not rec_id or not article or not highlights or rec_id in seen_ids:
            continue
        seen_ids.add(rec_id)
        rows.append({"id": rec_id, "article": article, "highlights": highlights})
        if len(rows) == 50:
            break

    if len(rows) != 50:
        raise RuntimeError(f"Expected 50 valid records from CNN/DailyMail, collected only {len(rows)}.")

    df = pd.DataFrame(rows, columns=["id", "article", "highlights"])
    df.to_csv(out_file, index=False)
    return df


def split_dataset(
    dataset_path: Path | str = SAMPLE_DATASET_PATH,
    splits_path: Path | str = SPLITS_CSV_PATH,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Reproducibly split the 50 records into 40 train (80%), 5 validation (10%), 5 test (10%)."""
    src = Path(dataset_path)
    if not _is_valid_sample_csv(src):
        raise ValueError(f"Valid 50-record dataset not found at {src}.")

    df = pd.read_csv(src)
    shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    splits = (["train"] * 40) + (["validation"] * 5) + (["test"] * 5)
    shuffled["split"] = splits

    # Verify strict disjointness and exact counts.
    assert len(shuffled) == 50
    assert shuffled["id"].nunique() == 50
    counts = shuffled["split"].value_counts().to_dict()
    assert counts == {"train": 40, "validation": 5, "test": 5}, f"Unexpected split counts: {counts}"

    out_df = shuffled[["id", "split", "article", "highlights"]]
    out_file = Path(splits_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_file, index=False)
    return out_df


def train_bart_model(splits_path: Path | str = SPLITS_CSV_PATH) -> dict[str, Any]:
    """Attempt fine-tuning facebook/bart-large-cnn on the 40 training + 5 validation records.

    Records actual success or actual PyTorch/hardware failure in data/training_report.json.
    Never fabricates training metrics.
    """
    splits_df = pd.read_csv(splits_path)
    train_df = splits_df[splits_df["split"] == "train"].reset_index(drop=True)
    val_df = splits_df[splits_df["split"] == "validation"].reset_index(drop=True)
    assert len(train_df) == 40 and len(val_df) == 5

    report: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "base_model": PRETRAINED_MODEL_ID,
        "train_records": len(train_df),
        "validation_records": len(val_df),
        "seed": RANDOM_SEED,
        "status": "not_started",
        "selected_for_inference": False,
        "error": "",
    }

    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
        )
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"PyTorch/Transformers initialization failed on this host: {exc}"
        TRAINING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    try:
        tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_ID)
        model = AutoModelForSeq2SeqLM.from_pretrained(PRETRAINED_MODEL_ID)

        def preprocess_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
            model_inputs = tokenizer(
                batch["article"],
                max_length=1024,
                truncation=True,
                padding="max_length",
            )
            labels = tokenizer(
                text_target=batch["highlights"],
                max_length=142,
                truncation=True,
                padding="max_length",
            )
            label_ids = [
                [(tok if tok != tokenizer.pad_token_id else -100) for tok in seq]
                for seq in labels["input_ids"]
            ]
            model_inputs["labels"] = label_ids
            return model_inputs

        train_ds = Dataset.from_pandas(train_df[["article", "highlights"]]).map(
            preprocess_batch, batched=True, remove_columns=["article", "highlights"]
        )
        val_ds = Dataset.from_pandas(val_df[["article", "highlights"]]).map(
            preprocess_batch, batched=True, remove_columns=["article", "highlights"]
        )

        checkpoint_dir = Path("models") / "checkpoints"
        args = Seq2SeqTrainingArguments(
            output_dir=str(checkpoint_dir),
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=2e-5,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            weight_decay=0.01,
            save_total_limit=1,
            num_train_epochs=2,
            predict_with_generate=True,
            logging_steps=5,
            seed=RANDOM_SEED,
            fp16=torch.cuda.is_available(),
            report_to="none",
        )

        trainer = Seq2SeqTrainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=val_ds,
            processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        )

        train_output = trainer.train()
        eval_metrics = trainer.evaluate()

        FINETUNED_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(FINETUNED_MODEL_DIR))
        tokenizer.save_pretrained(str(FINETUNED_MODEL_DIR))

        report["status"] = "completed"
        report["train_loss"] = float(train_output.training_loss)
        report["eval_metrics"] = {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))}
        report["log_history"] = trainer.state.log_history
        # Mark fine-tuned model selectable; validation comparison still governs final selection.
        report["selected_for_inference"] = True
        TRAINING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["selected_for_inference"] = False
        report["error"] = f"Fine-tuning failed during execution: {exc}"
        TRAINING_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report


def tune_generation_parameters_on_validation(splits_path: Path | str = SPLITS_CSV_PATH) -> dict[str, Any]:
    """Tune summarization generation parameters strictly on the 5 validation records."""
    splits_df = pd.read_csv(splits_path)
    val_df = splits_df[splits_df["split"] == "validation"].reset_index(drop=True)
    assert len(val_df) == 5

    info, bundle = load_active_bundle()

    candidate_configs = [
        {"name": "concise_beam4", "min_length": 40, "max_length": 115, "num_beams": 4, "length_penalty": 2.0, "no_repeat_ngram_size": 3},
        {"name": "balanced_beam4", "min_length": 50, "max_length": 135, "num_beams": 4, "length_penalty": 2.0, "no_repeat_ngram_size": 3},
        {"name": "detailed_beam4", "min_length": 56, "max_length": 142, "num_beams": 4, "length_penalty": 1.8, "no_repeat_ngram_size": 3},
    ]

    tuning_results: list[dict[str, Any]] = []
    for cfg in candidate_configs:
        r1_list, r2_list, rl_list = [], [], []
        samples: list[dict[str, Any]] = []
        for _, row in val_df.iterrows():
            res = summarize_with_bundle(
                text=str(row["article"]),
                info=info,
                bundle=bundle,
                param_overrides=cfg,
            )
            scores = compute_rouge_pair(prediction=res.summary, reference=str(row["highlights"]))
            r1_list.append(scores.rouge1)
            r2_list.append(scores.rouge2)
            rl_list.append(scores.rougeL)
            samples.append(
                {
                    "id": str(row["id"]),
                    "summary": res.summary,
                    "reference": str(row["highlights"]),
                    "rouge1": round(scores.rouge1, 4),
                    "rouge2": round(scores.rouge2, 4),
                    "rougeL": round(scores.rougeL, 4),
                }
            )
        avg_r1 = round(sum(r1_list) / len(r1_list), 4)
        avg_r2 = round(sum(r2_list) / len(r2_list), 4)
        avg_rl = round(sum(rl_list) / len(rl_list), 4)
        mean_rouge = round((avg_r1 + avg_r2 + avg_rl) / 3.0, 4)
        tuning_results.append(
            {
                "config": cfg,
                "avg_rouge1": avg_r1,
                "avg_rouge2": avg_r2,
                "avg_rougeL": avg_rl,
                "mean_rouge": mean_rouge,
                "validation_samples": samples,
            }
        )

    best_entry = max(tuning_results, key=lambda item: item["mean_rouge"])
    best_cfg = best_entry["config"]

    TUNED_PARAMS_PATH.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")
    summary_report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_used": info.model_label,
        "validation_records_evaluated": len(val_df),
        "best_config": best_cfg,
        "best_validation_scores": {
            "avg_rouge1": best_entry["avg_rouge1"],
            "avg_rouge2": best_entry["avg_rouge2"],
            "avg_rougeL": best_entry["avg_rougeL"],
        },
        "candidates": tuning_results,
    }
    VALIDATION_TUNING_PATH.write_text(json.dumps(summary_report, indent=2), encoding="utf-8")
    return summary_report


if __name__ == "__main__":
    print("Step 1: Collecting 50 genuine CNN/DailyMail records...")
    dataset_df = collect_dataset()
    print(f"Collected {len(dataset_df)} records -> {SAMPLE_DATASET_PATH}")

    print("Step 2: Splitting reproducibly (40 train / 5 validation / 5 test, seed=42)...")
    splits_df = split_dataset()
    print(splits_df["split"].value_counts().to_dict())

    print("Step 3: Attempting BART fine-tuning on 40 train + 5 validation records...")
    train_report = train_bart_model()
    print(f"Training status: {train_report['status']}")
    if train_report["error"]:
        print(f"Training error : {train_report['error']}")

    print("Step 4: Tuning generation parameters on 5 validation records...")
    tuning_report = tune_generation_parameters_on_validation()
    print("Best validation config:", tuning_report["best_config"])
    print("Best validation ROUGE :", tuning_report["best_validation_scores"])
