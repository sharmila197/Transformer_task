# SummarAI — Transformer-Based Intelligent Text Summarization

## 1. Project Introduction
**SummarAI** is an academic Natural Language Processing (NLP) and Deep Learning web application that demonstrates real abstractive text summarization using pretrained Transformer models, side-by-side comparison against human-written summaries, and quantitative evaluation using ROUGE metrics.

It is engineered for reliable Windows 11 execution with zero PyTorch DLL dependencies: using the **Hugging Face Inference API** (`facebook/bart-large-cnn`) as the primary engine and **Local ONNX Runtime** (`Xenova/distilbart-cnn-6-6` / `Xenova/bart-large-cnn`) as an optional local offline-capable engine.

---

## 2. Objectives
- Demonstrate abstractive text summarization using pretrained BART Transformer models.
- Support both remote inference via Hugging Face Inference API (`facebook/bart-large-cnn`) and optional local CPU inference via ONNX Runtime without requiring local PyTorch DLLs or a GPU.
- Handle long documents safely via sentence-aligned, tokenizer-aware chunking without silent truncation.
- Compare AI-generated summaries against human-written reference summaries side-by-side (highlighting shared terms, wording differences, keyword coverage, and potentially omitted points).
- Evaluate summary quality quantitatively using **ROUGE-1**, **ROUGE-2**, and **ROUGE-L** (Precision, Recall, and F1-Score) without fabricating scores.
- Provide an interactive dataset explorer over real news articles and human highlights from `abisee/cnn_dailymail`.

---

## 3. Technologies Used
- **Frontend:** Streamlit, Custom CSS (`assets/style.css`), HTML components
- **Inference Engines:** Hugging Face Inference API (`huggingface_hub.InferenceClient`), ONNX Runtime (`onnxruntime`), Rust `tokenizers`
- **Dataset & Evaluation:** `abisee/cnn_dailymail` (Parquet / Hugging Face Datasets), Hugging Face Evaluate, `rouge-score`
- **Analytics & Data Processing:** Pandas, PyArrow, Plotly, NumPy

---

## 4. Transformer Architecture Overview
SummarAI uses encoder-decoder BART Transformer architectures fine-tuned on news summarization:
- **Primary API Engine (`facebook/bart-large-cnn`, `sshleifer/distilbart-cnn-12-6`):** Bidirectional encoder + autoregressive decoder executed over authenticated HTTPS via Hugging Face Inference API.
- **Optional Local ONNX Engine (`Xenova/distilbart-cnn-6-6`, `Xenova/bart-large-cnn`):** Quantized ONNX encoder/decoder graphs running natively on CPU via ONNX Runtime with no-repeat-3gram decoding.

### Long-Document Pipeline
```text
Article Input → Text Preprocessing → Tokenizer-Aware Chunking → BART Inference (API / ONNX) → AI Summary → Human Comparison → ROUGE Evaluation
```

---

## 5. Project Structure
```text
bert_task/
├── app.py                  # Main Streamlit web application & multi-page navigation
├── main.py                 # Application launcher & optional CLI runner
├── requirements.txt        # Python package dependencies
├── README.md               # Project documentation
├── models/
│   ├── __init__.py
│   └── summarizer.py       # HF Inference API + Local ONNX Runtime inference engine
├── utils/
│   ├── __init__.py
│   ├── preprocessing.py    # Validation, cleaning, word/char counting & token chunking
│   ├── evaluation.py       # Real ROUGE-1, ROUGE-2, ROUGE-L evaluation
│   └── helpers.py          # Compression ratio, comparison analysis, exports & dataset loader
├── assets/
│   └── style.css           # Enterprise SaaS design system stylesheet
├── data/                   # Local cache for CNN/DailyMail Parquet & ONNX models
└── outputs/                # Saved TXT / CSV exports
```

---

## 6. Installation Instructions for Windows

### Virtual Environment Setup (PowerShell)
```powershell
cd C:\path\to\bert_task
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Configuring Hugging Face API Credentials (Primary Inference)
Never hardcode API tokens in source files. Configure your token using one of:

1. **PowerShell environment variable:**
   ```powershell
   $env:HF_TOKEN="hf_your_token_here"
   ```
2. **Streamlit secrets (`.streamlit/secrets.toml`):**
   ```toml
   HF_TOKEN = "hf_your_token_here"
   ```
3. **In-app session input:** Paste your token in the password-masked **API Credentials Setup** panel inside SummarAI (kept in session memory only), or switch to **Local ONNX Runtime** in the sidebar for token-free local CPU inference.

---

## 7. How to Run the Streamlit Application
```powershell
.\venv\Scripts\python.exe -m streamlit run app.py
```

Or via `main.py`:
```powershell
.\venv\Scripts\python.exe main.py
```

### Optional CLI Mode
```powershell
# Using Hugging Face Inference API (with HF_TOKEN set)
.\venv\Scripts\python.exe main.py --cli --backend api --example --length Medium

# Using Local ONNX Runtime (no token required)
.\venv\Scripts\python.exe main.py --cli --backend onnx --example --length Medium
```

---

## 8. Dataset Details
- **Dataset:** `abisee/cnn_dailymail` (version `3.0.0`, `test` split) via Hugging Face.
- **Fields Used:** `article` (full news article) and `highlights` (human-written reference summary).
- **Sampling:** Configurable small sample (`5–30`, default `10`) to keep memory usage low.

---

## 9. Evaluation Methodology
SummarAI computes real **ROUGE-1**, **ROUGE-2**, and **ROUGE-L** scores (`use_stemmer=True`):
- **ROUGE-1:** Unigram overlap measuring core topic and keyword coverage.
- **ROUGE-2:** Bigram overlap measuring multi-word phrasing alignment.
- **ROUGE-L:** Longest Common Subsequence overlap capturing sentence-level structural alignment.

**Limitation:** ROUGE measures *lexical overlap* rather than factual accuracy or semantic equivalence.

---

## 10. Example Screenshots
After launching `http://localhost:8501`, capture screenshots across the six views:
1. **Dashboard:** KPI cards, summarization workflow, project overview, and Plotly analytics.
2. **Text Summarization:** Sample input (`Load Example`), `.txt` upload, length presets, and generated BART summary with TXT export.
3. **Compare Summaries:** Side-by-side Human vs AI summary highlighting, keyword coverage table, and CSV export.
4. **Evaluation Metrics:** ROUGE-1/2/L Precision, Recall, and F1 chart and CSV report.
5. **Dataset Explorer:** CNN/DailyMail article browser with inline summarization and ROUGE evaluation.
6. **About Project:** Architecture and methodology overview.

---

## 11. Conclusion
SummarAI delivers an enterprise-grade, Windows 11-reliable Transformer summarization workbench combining Hugging Face Inference API (`facebook/bart-large-cnn`), local ONNX Runtime fallback (`Xenova/distilbart-cnn-6-6`), human-vs-AI comparison, and quantitative ROUGE evaluation.
