"""BART Text Summarization engine (`facebook/bart-large-cnn`) with Windows ONNX fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from utils.preprocessing import (
    chunk_text_by_tokens,
    clean_summary_text,
    load_bart_tokenizer,
    validate_input_text,
)

PRETRAINED_MODEL_ID = "facebook/bart-large-cnn"
ONNX_BART_REPO_ID = "Xenova/bart-large-cnn"
FINETUNED_MODEL_DIR = Path("models") / "finetuned_bart"
TUNED_PARAMS_PATH = Path("data") / "tuned_params.json"
ONNX_CACHE_DIR = Path("data") / "onnx_models" / "Xenova--bart-large-cnn"

DEFAULT_GEN_PARAMS: dict[str, Any] = {
    "min_length": 45,
    "max_length": 135,
    "num_beams": 4,
    "length_penalty": 2.0,
    "no_repeat_ngram_size": 3,
    "max_input_tokens": 900,
}


@dataclass(frozen=True)
class ModelRuntimeInfo:
    """Describes the active summarization model and execution runtime."""

    model_label: str
    model_id: str
    is_finetuned: bool
    runtime_mode: str  # "pytorch_finetuned", "pytorch_pretrained", "onnx_pretrained", or "unavailable"
    is_available: bool
    status_note: str = ""


@dataclass(frozen=True)
class SummarizationResult:
    """Output and metadata from running BART summarization."""

    summary: str
    model_label: str
    is_finetuned: bool
    runtime_mode: str
    chunks_processed: int
    consolidation_applied: bool
    elapsed_seconds: float
    cleaned_input: str


class SummarizerError(RuntimeError):
    """Friendly domain exception raised when validation, loading, or inference fails."""

    def __init__(self, message: str, category: str = "inference") -> None:
        super().__init__(message)
        self.category = category


def get_generation_params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return generation parameters, loading validation-tuned values when present."""
    params = dict(DEFAULT_GEN_PARAMS)
    if TUNED_PARAMS_PATH.exists():
        try:
            saved = json.loads(TUNED_PARAMS_PATH.read_text(encoding="utf-8"))
            for key in ("min_length", "max_length", "num_beams", "length_penalty", "no_repeat_ngram_size"):
                if key in saved:
                    params[key] = saved[key]
        except Exception:
            pass
    if overrides:
        params.update(overrides)
    return params


def _is_onnx_available() -> bool:
    """Verify ONNX Runtime and Tokenizers packages can be imported cleanly."""
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401

        return True
    except Exception:
        return False


def _probe_pytorch_available() -> tuple[bool, str]:
    """Check whether PyTorch and Transformers can be initialized on this system."""
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: F401

        return True, ""
    except (ImportError, OSError, RuntimeError) as exc:
        err = str(exc)
        if "4551" in err or "Application Control" in err or "DLL load failed" in err or "only be initialized once" in err:
            return (
                False,
                "Local PyTorch native DLLs are blocked by Windows Application Control policy.",
            )
        return False, "Local PyTorch runtime is unavailable."


def _finetuned_model_is_selected() -> bool:
    """Return True only when a fine-tuned checkpoint exists and passed selection checks."""
    if not (FINETUNED_MODEL_DIR / "config.json").exists():
        return False
    report_path = Path("data") / "training_report.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            return bool(report.get("selected_for_inference", False))
        except Exception:
            return False
    return True


def inspect_active_model(prefer_pytorch: bool = False) -> ModelRuntimeInfo:
    """Determine which BART model and runtime will be used without crashing on DLL blocks.

    On Windows systems where ONNX Runtime is ready and PyTorch DLLs are blocked,
    avoid probing PyTorch unnecessarily unless `prefer_pytorch=True` or a fine-tuned
    PyTorch checkpoint exists.
    """
    has_finetuned = _finetuned_model_is_selected()
    onnx_cached = (
        (ONNX_CACHE_DIR / "onnx" / "encoder_model.onnx").exists()
        and (ONNX_CACHE_DIR / "onnx" / "decoder_model.onnx").exists()
        and (ONNX_CACHE_DIR / "tokenizer.json").exists()
    )

    if prefer_pytorch or has_finetuned:
        pt_ok, pt_reason = _probe_pytorch_available()
        if pt_ok:
            if has_finetuned:
                return ModelRuntimeInfo(
                    model_label="Fine-tuned BART (facebook/bart-large-cnn)",
                    model_id=str(FINETUNED_MODEL_DIR),
                    is_finetuned=True,
                    runtime_mode="pytorch_finetuned",
                    is_available=True,
                    status_note="Using fine-tuned BART checkpoint.",
                )
            return ModelRuntimeInfo(
                model_label="Pretrained BART (facebook/bart-large-cnn)",
                model_id=PRETRAINED_MODEL_ID,
                is_finetuned=False,
                runtime_mode="pytorch_pretrained",
                is_available=True,
                status_note="Using pretrained facebook/bart-large-cnn via PyTorch.",
            )
        if _is_onnx_available():
            return ModelRuntimeInfo(
                model_label="Pretrained BART (facebook/bart-large-cnn — ONNX Runtime)",
                model_id=ONNX_BART_REPO_ID,
                is_finetuned=False,
                runtime_mode="onnx_pretrained",
                is_available=True,
                status_note=f"{pt_reason} Running pretrained BART via ONNX Runtime.",
            )
        return ModelRuntimeInfo(
            model_label="Unavailable",
            model_id=PRETRAINED_MODEL_ID,
            is_finetuned=False,
            runtime_mode="unavailable",
            is_available=False,
            status_note=pt_reason,
        )

    # Fast startup path: if ONNX Runtime + quantized BART weights are available, use them cleanly.
    if _is_onnx_available() and onnx_cached:
        return ModelRuntimeInfo(
            model_label="Pretrained BART (facebook/bart-large-cnn — ONNX Runtime)",
            model_id=ONNX_BART_REPO_ID,
            is_finetuned=False,
            runtime_mode="onnx_pretrained",
            is_available=True,
            status_note="Using pretrained facebook/bart-large-cnn (ONNX Runtime).",
        )

    pt_ok, pt_reason = _probe_pytorch_available()
    if pt_ok:
        return ModelRuntimeInfo(
            model_label="Pretrained BART (facebook/bart-large-cnn)",
            model_id=PRETRAINED_MODEL_ID,
            is_finetuned=False,
            runtime_mode="pytorch_pretrained",
            is_available=True,
            status_note="Using pretrained facebook/bart-large-cnn via PyTorch.",
        )

    if _is_onnx_available():
        return ModelRuntimeInfo(
            model_label="Pretrained BART (facebook/bart-large-cnn — ONNX Runtime)",
            model_id=ONNX_BART_REPO_ID,
            is_finetuned=False,
            runtime_mode="onnx_pretrained",
            is_available=True,
            status_note=f"{pt_reason} Using pretrained BART via ONNX Runtime.",
        )

    return ModelRuntimeInfo(
        model_label="Unavailable",
        model_id=PRETRAINED_MODEL_ID,
        is_finetuned=False,
        runtime_mode="unavailable",
        is_available=False,
        status_note="Neither PyTorch nor ONNX Runtime could be initialized.",
    )


def load_pytorch_bundle(model_path_or_id: str) -> dict[str, Any]:
    """Load PyTorch BART model and tokenizer."""
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path_or_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device)
        model.eval()
        return {
            "mode": "pytorch",
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
        }
    except MemoryError as exc:
        raise SummarizerError("Insufficient memory to load the BART model.", category="memory") from exc
    except Exception as exc:
        lower = str(exc).lower()
        if any(tok in lower for tok in ("connection", "timeout", "offline", "dns")):
            raise SummarizerError(
                "Could not download facebook/bart-large-cnn. Check your internet connection.",
                category="network",
            ) from exc
        raise SummarizerError("Failed to initialize the PyTorch BART model.", category="model_load") from exc


def load_onnx_bundle() -> dict[str, Any]:
    """Load full-precision (FP32) ONNX Runtime BART encoder/decoder sessions."""
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        ONNX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for rel_file in (
            "config.json",
            "tokenizer.json",
            "onnx/encoder_model.onnx",
            "onnx/decoder_model.onnx",
        ):
            target = ONNX_CACHE_DIR / rel_file
            if not target.exists():
                hf_hub_download(
                    repo_id=ONNX_BART_REPO_ID,
                    filename=rel_file,
                    local_dir=str(ONNX_CACHE_DIR),
                )

        cfg = json.loads((ONNX_CACHE_DIR / "config.json").read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(ONNX_CACHE_DIR / "tokenizer.json"))
        encoder = ort.InferenceSession(
            str(ONNX_CACHE_DIR / "onnx" / "encoder_model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        decoder = ort.InferenceSession(
            str(ONNX_CACHE_DIR / "onnx" / "decoder_model.onnx"),
            providers=["CPUExecutionProvider"],
        )
        past_path = ONNX_CACHE_DIR / "onnx" / "decoder_with_past_model.onnx"
        decoder_with_past = (
            ort.InferenceSession(str(past_path), providers=["CPUExecutionProvider"])
            if past_path.exists()
            else None
        )
        return {
            "mode": "onnx",
            "config": cfg,
            "tokenizer": tokenizer,
            "encoder": encoder,
            "decoder": decoder,
            "decoder_with_past": decoder_with_past,
        }
    except MemoryError as exc:
        raise SummarizerError("Insufficient memory to load the ONNX BART model.", category="memory") from exc
    except Exception as exc:
        lower = str(exc).lower()
        if any(tok in lower for tok in ("connection", "timeout", "offline", "dns", "max retries")):
            raise SummarizerError(
                "Could not download the BART ONNX weights from Hugging Face Hub. Check your internet connection.",
                category="network",
            ) from exc
        raise SummarizerError("Failed to initialize the local BART ONNX model.", category="model_load") from exc


def load_active_bundle(prefer_pytorch: bool = False) -> tuple[ModelRuntimeInfo, dict[str, Any]]:
    """Load and return `(runtime_info, model_bundle)` for the active BART backend."""
    info = inspect_active_model(prefer_pytorch=prefer_pytorch)
    if not info.is_available:
        raise SummarizerError(info.status_note, category="runtime")

    if info.runtime_mode in ("pytorch_finetuned", "pytorch_pretrained"):
        return info, load_pytorch_bundle(info.model_id)
    return info, load_onnx_bundle()


def _adaptive_lengths(input_tokens: int, params: dict[str, Any]) -> tuple[int, int]:
    """Clamp min/max target tokens proportionally for short inputs without forcing padding."""
    max_len = int(params["max_length"])
    min_len = int(params["min_length"])
    eff_max = min(max_len, max(30, int(input_tokens * 0.85)))
    eff_min = min(min_len, max(10, int(input_tokens * 0.35)))
    if eff_min >= eff_max:
        eff_min = max(8, eff_max - 8)
    return eff_min, eff_max


def _generate_chunk_pytorch(chunk_text: str, bundle: dict[str, Any], params: dict[str, Any]) -> str:
    """Summarize one chunk with PyTorch BART beam search."""
    import torch

    tokenizer = bundle["tokenizer"]
    model = bundle["model"]
    device = bundle["device"]

    encoded = tokenizer(
        chunk_text,
        return_tensors="pt",
        truncation=True,
        max_length=1024,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    eff_min, eff_max = _adaptive_lengths(int(input_ids.shape[-1]), params)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            min_new_tokens=eff_min,
            max_new_tokens=eff_max,
            num_beams=int(params["num_beams"]),
            length_penalty=float(params["length_penalty"]),
            no_repeat_ngram_size=int(params["no_repeat_ngram_size"]),
            early_stopping=True,
        )
    decoded = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return clean_summary_text(decoded)


def _generate_chunk_onnx(chunk_text: str, bundle: dict[str, Any], params: dict[str, Any]) -> str:
    """Summarize one chunk with ONNX Runtime BART beam search (KV-cached when available)."""
    tokenizer = bundle["tokenizer"]
    encoder = bundle["encoder"]
    decoder = bundle["decoder"]
    decoder_past = bundle.get("decoder_with_past")
    cfg = bundle["config"]

    enc = tokenizer.encode(chunk_text)
    ids = enc.ids[:1024]
    mask = enc.attention_mask[:1024]
    if not ids:
        return ""

    input_ids = np.array([ids], dtype=np.int64)
    attn_mask = np.array([mask], dtype=np.int64)
    enc_out = encoder.run(None, {"input_ids": input_ids, "attention_mask": attn_mask})[0]

    eff_min, eff_max = _adaptive_lengths(len(ids), params)
    num_beams = int(params["num_beams"])
    length_penalty = float(params["length_penalty"])
    ngram_size = int(params["no_repeat_ngram_size"])

    dec_start = int(cfg.get("decoder_start_token_id", 2))
    forced_bos = int(cfg.get("forced_bos_token_id", 0))
    eos_id = int(cfg.get("eos_token_id", 2))
    num_layers = int(cfg.get("decoder_layers", 12))

    # Each beam entry: (seq, score, per-beam decoder kv tuple or None)
    beams: list[tuple[list[int], float, list[tuple[np.ndarray, np.ndarray]] | None]] = [
        ([dec_start, forced_bos], 0.0, None)
    ]
    completed: list[tuple[list[int], float]] = []
    enc_kv_cache: list[tuple[np.ndarray, np.ndarray]] | None = None

    for step in range(eff_max):
        active = []
        for seq, score, kv in beams:
            if seq[-1] == eos_id and len(seq) > 2:
                completed.append((seq, score))
            else:
                active.append((seq, score, kv))
        if not active or len(completed) >= num_beams:
            break

        batch_mask = np.repeat(attn_mask, len(active), axis=0)
        if decoder_past is not None and step > 0 and enc_kv_cache is not None:
            step_ids = np.array([[seq[-1]] for seq, _, _ in active], dtype=np.int64)
            feed: dict[str, Any] = {
                "encoder_attention_mask": batch_mask,
                "input_ids": step_ids,
            }
            for layer_idx in range(num_layers):
                d_keys = np.concatenate([kv[layer_idx][0] for _, _, kv in active], axis=0)
                d_vals = np.concatenate([kv[layer_idx][1] for _, _, kv in active], axis=0)
                e_key, e_val = enc_kv_cache[layer_idx]
                feed[f"past_key_values.{layer_idx}.decoder.key"] = d_keys
                feed[f"past_key_values.{layer_idx}.decoder.value"] = d_vals
                feed[f"past_key_values.{layer_idx}.encoder.key"] = np.repeat(e_key, len(active), axis=0)
                feed[f"past_key_values.{layer_idx}.encoder.value"] = np.repeat(e_val, len(active), axis=0)
            outputs = decoder_past.run(None, feed)
            all_logits = outputs[0][:, -1, :]
            next_kv_per_beam = [
                [
                    (outputs[1 + layer_idx * 2][b : b + 1], outputs[2 + layer_idx * 2][b : b + 1])
                    for layer_idx in range(num_layers)
                ]
                for b in range(len(active))
            ]
        else:
            batch_ids = np.array([seq for seq, _, _ in active], dtype=np.int64)
            batch_enc = np.repeat(enc_out, len(active), axis=0)
            outputs = decoder.run(
                None,
                {
                    "input_ids": batch_ids,
                    "encoder_attention_mask": batch_mask,
                    "encoder_hidden_states": batch_enc,
                },
            )
            all_logits = outputs[0][:, -1, :]
            if decoder_past is not None and len(outputs) >= 1 + num_layers * 4:
                if enc_kv_cache is None:
                    enc_kv_cache = [
                        (outputs[3 + layer_idx * 4][0:1], outputs[4 + layer_idx * 4][0:1])
                        for layer_idx in range(num_layers)
                    ]
                next_kv_per_beam = [
                    [
                        (outputs[1 + layer_idx * 4][b : b + 1], outputs[2 + layer_idx * 4][b : b + 1])
                        for layer_idx in range(num_layers)
                    ]
                    for b in range(len(active))
                ]
            else:
                next_kv_per_beam = [None] * len(active)

        candidates: list[tuple[list[int], float, list[tuple[np.ndarray, np.ndarray]] | None]] = []
        for idx, (seq, score, _) in enumerate(active):
            logits = all_logits[idx].copy()
            if step < eff_min:
                logits[eos_id] = -1e9

            if ngram_size >= 2 and len(seq) >= ngram_size:
                prefix_len = ngram_size - 1
                ngrams: dict[tuple[int, ...], set[int]] = {}
                for i in range(len(seq) - prefix_len):
                    key = tuple(seq[i : i + prefix_len])
                    ngrams.setdefault(key, set()).add(seq[i + prefix_len])
                for banned in ngrams.get(tuple(seq[-prefix_len:]), ()):
                    logits[banned] = -1e9

            logits = logits - np.max(logits)
            log_probs = logits - np.log(np.sum(np.exp(logits)))
            top_ids = np.argpartition(log_probs, -num_beams)[-num_beams:]
            beam_kv = next_kv_per_beam[idx]
            for tid in top_ids:
                candidates.append((seq + [int(tid)], score + float(log_probs[tid]), beam_kv))

        candidates.sort(
            key=lambda item: item[1] / ((len(item[0]) - 2) ** length_penalty if len(item[0]) > 2 else 1.0),
            reverse=True,
        )
        beams = candidates[:num_beams]

    pool = completed if completed else [(s, sc) for s, sc, _ in beams]
    best_seq = max(
        pool,
        key=lambda item: item[1] / ((len(item[0]) - 2) ** length_penalty if len(item[0]) > 2 else 1.0),
    )[0]
    decoded = tokenizer.decode(best_seq, skip_special_tokens=True)
    return clean_summary_text(decoded)


def summarize_with_bundle(
    text: str,
    info: ModelRuntimeInfo,
    bundle: dict[str, Any],
    param_overrides: dict[str, Any] | None = None,
) -> SummarizationResult:
    """Validate text, apply tokenizer-aware chunking, and summarize with a loaded bundle."""
    validation = validate_input_text(text)
    if not validation.is_valid:
        raise SummarizerError(validation.error_message, category="validation")

    params = get_generation_params(param_overrides)
    tokenizer = bundle.get("tokenizer") or load_bart_tokenizer()
    max_input_tokens = int(params["max_input_tokens"])

    start = time.perf_counter()
    try:
        chunks = chunk_text_by_tokens(
            validation.cleaned_text,
            tokenizer=tokenizer,
            max_tokens=max_input_tokens,
        )
        if not chunks:
            raise SummarizerError("No processable text remained after preprocessing.", category="validation")

        chunk_fn = _generate_chunk_pytorch if bundle["mode"] == "pytorch" else _generate_chunk_onnx
        chunk_summaries: list[str] = []
        for chunk in chunks:
            piece = chunk_fn(chunk, bundle, params)
            if piece:
                chunk_summaries.append(piece)

        combined = clean_summary_text(" ".join(chunk_summaries))
        consolidation_applied = False

        # Consolidate multi-chunk outputs when they exceed target length without truncating.
        if len(chunk_summaries) > 1:
            combined_chunks = chunk_text_by_tokens(combined, tokenizer=tokenizer, max_tokens=max_input_tokens)
            if len(combined_chunks) == 1 and len(combined.split()) > int(params["max_length"]):
                consolidated = chunk_fn(combined, bundle, params)
                if consolidated:
                    combined = consolidated
                    consolidation_applied = True

        if not combined:
            raise SummarizerError("The model produced an empty summary.", category="inference")

        elapsed = round(time.perf_counter() - start, 2)
        return SummarizationResult(
            summary=combined,
            model_label=info.model_label,
            is_finetuned=info.is_finetuned,
            runtime_mode=info.runtime_mode,
            chunks_processed=len(chunks),
            consolidation_applied=consolidation_applied,
            elapsed_seconds=elapsed,
            cleaned_input=validation.cleaned_text,
        )
    except SummarizerError:
        raise
    except MemoryError as exc:
        raise SummarizerError("Insufficient memory while generating the summary.", category="memory") from exc
    except Exception as exc:
        raise SummarizerError("Summary generation failed. Please verify the input and retry.", category="inference") from exc


def summarize_text(
    text: str,
    param_overrides: dict[str, Any] | None = None,
    prefer_pytorch: bool = False,
) -> SummarizationResult:
    """Convenience entrypoint that loads the active BART model and summarizes text."""
    info, bundle = load_active_bundle(prefer_pytorch=prefer_pytorch)
    return summarize_with_bundle(text=text, info=info, bundle=bundle, param_overrides=param_overrides)
