"""Text validation, cleaning, tokenization, word counting, and tokenizer-aware chunking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

MIN_INPUT_WORDS = 5
MAX_INPUT_CHARS = 150_000


@dataclass(frozen=True)
class ValidationResult:
    """Result of validating user-submitted text."""

    is_valid: bool
    cleaned_text: str
    word_count: int
    char_count: int
    error_message: str = ""


def count_words(text: str) -> int:
    """Count words in text."""
    if not text:
        return 0
    return len(re.findall(r"\b\w+(?:['’-]\w+)*\b", text))


def count_characters(text: str) -> int:
    """Count characters in text."""
    return len(text) if text else 0


def calculate_compression_pct(original_words: int, summary_words: int) -> float:
    """Calculate percentage reduction from original word count to summary word count."""
    if original_words <= 0:
        return 0.0
    reduction = max(0.0, (1.0 - (summary_words / original_words)) * 100.0)
    return round(reduction, 1)


def clean_text(text: str) -> str:
    """Normalize whitespace and control characters while preserving facts, names, dates, and punctuation."""
    if not text:
        return ""
    normalized = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[^\S\n]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def clean_summary_text(text: str) -> str:
    """Clean minor BPE spacing artifacts in decoded summaries without altering content."""
    cleaned = clean_text(text)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\(\s+", "(", cleaned)
    cleaned = re.sub(r"\s+\)", ")", cleaned)
    cleaned = re.sub(r"\s+'s\b", "'s", cleaned)
    return cleaned.strip()


def validate_input_text(
    text: str,
    min_words: int = MIN_INPUT_WORDS,
    max_chars: int = MAX_INPUT_CHARS,
) -> ValidationResult:
    """Validate user input for emptiness, minimum length, and safe character limit."""
    cleaned = clean_text(text or "")
    words = count_words(cleaned)
    chars = count_characters(cleaned)

    if not cleaned:
        return ValidationResult(
            is_valid=False,
            cleaned_text="",
            word_count=0,
            char_count=0,
            error_message="Please enter an article, paragraph, or document before summarizing.",
        )

    if words < min_words:
        return ValidationResult(
            is_valid=False,
            cleaned_text=cleaned,
            word_count=words,
            char_count=chars,
            error_message=(
                f"Input text is too short ({words} words). Please provide at least "
                f"{min_words} words for meaningful summarization."
            ),
        )

    if chars > max_chars:
        return ValidationResult(
            is_valid=False,
            cleaned_text=cleaned,
            word_count=words,
            char_count=chars,
            error_message=(
                f"Input text exceeds the {max_chars:,}-character safety limit "
                f"({chars:,} characters). Please shorten or split the document."
            ),
        )

    return ValidationResult(
        is_valid=True,
        cleaned_text=cleaned,
        word_count=words,
        char_count=chars,
    )


def load_bart_tokenizer() -> Any | None:
    """Load the BART BPE tokenizer without requiring PyTorch."""
    local_tok = Path("data") / "onnx_models" / "Xenova--bart-large-cnn" / "tokenizer.json"
    if local_tok.exists():
        try:
            from tokenizers import Tokenizer

            return Tokenizer.from_file(str(local_tok))
        except Exception:
            pass

    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok_dir = Path("data") / "onnx_models" / "Xenova--bart-large-cnn"
        tok_dir.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            repo_id="Xenova/bart-large-cnn",
            filename="tokenizer.json",
            local_dir=str(tok_dir),
        )
        return Tokenizer.from_file(path)
    except Exception:
        return None


def split_into_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences while preserving paragraph boundaries."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    sentences: list[str] = []
    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    for para in paragraphs:
        para_flat = re.sub(r"\s*\n\s*", " ", para).strip()
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘(])", para_flat)
        for part in parts:
            stripped = part.strip()
            if stripped:
                sentences.append(stripped)
    return sentences


def count_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Count tokens using a Rust/HF tokenizer, or fall back to a conservative word estimate."""
    if not text:
        return 0
    if tokenizer is not None:
        try:
            encoded = tokenizer.encode(text)
            if hasattr(encoded, "ids"):
                return len(encoded.ids)
            return len(encoded)
        except TypeError:
            return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))
    return int(len(text.split()) * 1.35) + 4


def _split_oversized_sentence(sentence: str, tokenizer: Any | None, max_tokens: int) -> list[str]:
    """Split a single sentence exceeding max_tokens at word boundaries so nothing is truncated."""
    words = sentence.split()
    if not words:
        return []

    pieces: list[str] = []
    current_words: list[str] = []
    for word in words:
        candidate = " ".join(current_words + [word])
        if current_words and count_tokens(candidate, tokenizer) > max_tokens:
            pieces.append(" ".join(current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        pieces.append(" ".join(current_words))
    return pieces


def chunk_text_by_tokens(
    text: str,
    tokenizer: Any | None = None,
    max_tokens: int = 900,
) -> list[str]:
    """Split long documents into tokenizer-aware sentence chunks without silent truncation."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    if count_tokens(cleaned, tokenizer) <= max_tokens:
        return [cleaned]

    raw_sentences = split_into_sentences(cleaned)
    sentences: list[str] = []
    for sent in raw_sentences:
        if count_tokens(sent, tokenizer) > max_tokens:
            sentences.extend(_split_oversized_sentence(sent, tokenizer, max_tokens))
        else:
            sentences.append(sent)

    chunks: list[str] = []
    current_sentences: list[str] = []
    for sent in sentences:
        candidate = " ".join(current_sentences + [sent])
        if current_sentences and count_tokens(candidate, tokenizer) > max_tokens:
            chunks.append(" ".join(current_sentences))
            current_sentences = [sent]
        else:
            current_sentences.append(sent)

    if current_sentences:
        chunks.append(" ".join(current_sentences))

    return chunks
