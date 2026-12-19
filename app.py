"""Single-page Streamlit application for BART Text Summarization."""

from __future__ import annotations

from datetime import datetime
import html
import json
from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from models.summarizer import (
    ModelRuntimeInfo,
    SummarizerError,
    inspect_active_model,
    load_active_bundle,
    summarize_with_bundle,
)
from utils.preprocessing import (
    MAX_INPUT_CHARS,
    calculate_compression_pct,
    count_words,
    validate_input_text,
)

APP_CSS = """
<style>
:root {
    --bg-main: #F8FAFC;
    --bg-panel: #FFFFFF;
    --btn-primary: #2563EB;
    --text-heading: #000000;
    --text-body: #000000;
    --border-color: #EAECF0;
    --success: #12B76A;
    --warning: #F79009;
}

html, body, [class*="css"], .stApp, .stApp * {
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #000000 !important;
}

.stApp {
    background-color: var(--bg-main);
}

/* Single-page focus: hide sidebar and default Streamlit chrome */
#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}
section[data-testid="stSidebar"],
div[data-testid="collapsedControl"] {
    display: none !important;
}

.block-container {
    max-width: 920px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header Panel */
.app-header {
    background-color: var(--bg-panel);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
}

.app-title {
    margin: 0;
    font-size: 1.65rem;
    font-weight: 700;
    color: var(--text-heading);
    letter-spacing: -0.02em;
    line-height: 1.2;
}

.app-subtitle {
    margin: 0.35rem 0 0 0;
    font-size: 0.94rem;
    color: var(--text-body);
}

.model-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.4rem 0.85rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    border: 1px solid var(--border-color);
    background-color: var(--bg-main);
    color: var(--text-heading);
}

.badge-dot-ok {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: var(--success);
    display: inline-block;
}

.badge-dot-warn {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background-color: var(--warning);
    display: inline-block;
}

/* Content Panels */
.panel-card {
    background-color: var(--bg-panel);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 1px 3px rgba(16, 24, 40, 0.05);
}

.panel-heading {
    margin: 0 0 0.25rem 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-heading);
}

.panel-subtext {
    margin: 0 0 0.9rem 0;
    font-size: 0.86rem;
    color: var(--text-body);
}

.word-pill {
    display: inline-block;
    padding: 0.25rem 0.7rem;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    background-color: var(--bg-main);
    border: 1px solid var(--border-color);
    color: var(--text-heading);
    margin-top: 0.25rem;
}

.summary-box {
    background-color: var(--bg-main);
    border: 1px solid var(--border-color);
    border-left: 4px solid var(--btn-primary);
    border-radius: 10px;
    padding: 1.15rem 1.25rem;
    font-size: 0.97rem;
    line-height: 1.7;
    color: var(--text-heading);
    margin: 0.65rem 0 1.1rem 0;
}

/* Inputs & Buttons */
textarea {
    background-color: var(--bg-panel) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px !important;
    color: #000000 !important;
    font-size: 0.94rem !important;
    line-height: 1.6 !important;
}

textarea::placeholder,
input::placeholder {
    color: #000000 !important;
    opacity: 1 !important;
}

textarea:focus {
    border-color: var(--btn-primary) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

div.stButton > button[kind="primary"] {
    background-color: var(--btn-primary) !important;
    border: 1px solid var(--btn-primary) !important;
    color: #000000 !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.25rem !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.06);
}

div.stButton > button[kind="primary"] *,
div.stButton > button[kind="primary"] p {
    color: #000000 !important;
}

div.stButton > button[kind="primary"]:hover {
    opacity: 0.93;
    color: #000000 !important;
}

div.stButton > button:not([kind="primary"]),
div.stDownloadButton > button {
    background-color: var(--bg-panel) !important;
    border: 1px solid var(--border-color) !important;
    color: #000000 !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    padding: 0.55rem 1.1rem !important;
}

div.stButton > button:not([kind="primary"]) *,
div.stDownloadButton > button * {
    color: #000000 !important;
}

div.stButton > button:not([kind="primary"]):hover,
div.stDownloadButton > button:hover {
    border-color: var(--btn-primary) !important;
    color: #000000 !important;
    background-color: var(--bg-main) !important;
}

div[data-testid="stMetric"] {
    background-color: var(--bg-main);
    border: 1px solid var(--border-color);
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
}

div[data-testid="stMetricLabel"] p,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] * {
    color: #000000 !important;
}

div[data-testid="stMetricLabel"] p {
    font-size: 0.78rem;
    font-weight: 600;
}

.status-banner-ok {
    background-color: rgba(18, 183, 106, 0.10);
    border: 1px solid rgba(18, 183, 106, 0.35);
    color: #000000 !important;
    border-radius: 10px;
    padding: 0.55rem 0.9rem;
    font-size: 0.84rem;
    font-weight: 600;
    margin-bottom: 0.65rem;
}

.status-banner-warn {
    background-color: rgba(247, 144, 9, 0.10);
    border: 1px solid rgba(247, 144, 9, 0.35);
    color: #000000 !important;
    border-radius: 10px;
    padding: 0.8rem 1rem;
    font-size: 0.88rem;
    margin-top: 0.5rem;
}
</style>
"""


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "article_input": "",
        "generated_summary": "",
        "orig_words": 0,
        "summary_words": 0,
        "compression_pct": 0.0,
        "chunks_processed": 0,
        "model_used": "",
        "elapsed_sec": 0.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


@st.cache_resource(show_spinner=False)
def _get_cached_model() -> tuple[ModelRuntimeInfo, dict[str, Any]]:
    """Cache the active BART model and tokenizer across interactions."""
    return load_active_bundle()


def _clear_callback() -> None:
    st.session_state["article_input"] = ""
    st.session_state["generated_summary"] = ""
    st.session_state["orig_words"] = 0
    st.session_state["summary_words"] = 0
    st.session_state["compression_pct"] = 0.0
    st.session_state["chunks_processed"] = 0
    st.session_state["model_used"] = ""
    st.session_state["elapsed_sec"] = 0.0


def _render_copy_button(summary_text: str) -> None:
    payload = json.dumps(summary_text)
    components.html(
        f"""
        <div style="display:flex;align-items:center;gap:10px;font-family:Inter,sans-serif;">
            <button id="copy_sum_btn" style="
                background:#FFFFFF;
                border:1px solid #EAECF0;
                border-radius:10px;
                padding:8px 16px;
                font-size:13px;
                font-weight:600;
                color:#000000;
                cursor:pointer;
            ">Copy Summary</button>
            <span id="copy_sum_msg" style="font-size:12px;color:#000000;font-weight:600;"></span>
        </div>
        <script>
        const btn = document.getElementById("copy_sum_btn");
        const msg = document.getElementById("copy_sum_msg");
        btn.addEventListener("click", async () => {{
            try {{
                await navigator.clipboard.writeText({payload});
                msg.style.color = "#000000";
                msg.textContent = "Copied to clipboard";
                btn.style.borderColor = "#2563EB";
                btn.style.color = "#000000";
                setTimeout(() => {{ msg.textContent = ""; }}, 2200);
            }} catch (err) {{
                msg.style.color = "#000000";
                msg.textContent = "Use the copy box below";
            }}
        }});
        </script>
        """,
        height=46,
    )


def main() -> None:
    st.set_page_config(
        page_title="Text Summarization",
        page_icon="T",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    st.markdown(APP_CSS, unsafe_allow_html=True)
    _init_state()

    runtime_info = inspect_active_model()
    dot_class = "badge-dot-ok" if runtime_info.is_available else "badge-dot-warn"
    badge_text = runtime_info.model_label if runtime_info.is_available else "Model Unavailable"

    # Header
    st.markdown(
        f"""
        <div class="app-header">
            <div>
                <h1 class="app-title">Text Summarization</h1>
                <p class="app-subtitle">
                    Generate concise, faithful summaries from articles, paragraphs, and long documents
                    using pretrained BART Transformers.
                </p>
            </div>
            <span class="model-badge">
                <span class="{dot_class}"></span>
                {html.escape(badge_text)}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not runtime_info.is_available:
        st.markdown(
            f'<div class="status-banner-warn">{html.escape(runtime_info.status_note)}</div>',
            unsafe_allow_html=True,
        )

    # Input Section
    st.markdown(
        """
        <div class="panel-card">
            <div class="panel-heading">Input Document</div>
            <div class="panel-subtext">
                Paste any article, paragraph, or long document below. Long inputs are processed
                across tokenizer-aware chunks without silent truncation.
            </div>
        """,
        unsafe_allow_html=True,
    )

    input_text = st.text_area(
        "Article or Document Text",
        value=st.session_state["article_input"],
        height=240,
        placeholder="Paste your article, news report, or paragraph here...",
        label_visibility="collapsed",
    )
    if input_text != st.session_state["article_input"]:
        st.session_state["article_input"] = input_text

    live_words = count_words(input_text)
    st.markdown(
        f'<span class="word-pill">Live Word Count: {live_words:,}</span>',
        unsafe_allow_html=True,
    )
    if len(input_text or "") > MAX_INPUT_CHARS:
        st.markdown(
            f'<div class="status-banner-warn">Input exceeds the {MAX_INPUT_CHARS:,}-character safety limit.</div>',
            unsafe_allow_html=True,
        )

    st.write("")
    btn_left, btn_right, _ = st.columns([1.2, 1.0, 2.2])
    with btn_left:
        summarize_clicked = st.button("Summarize", type="primary", width="stretch")
    with btn_right:
        st.button("Clear", on_click=_clear_callback, width="stretch")

    st.markdown("</div>", unsafe_allow_html=True)

    if summarize_clicked:
        validation = validate_input_text(input_text)
        if not validation.is_valid:
            st.markdown(
                f'<div class="status-banner-warn">{html.escape(validation.error_message)}</div>',
                unsafe_allow_html=True,
            )
        else:
            try:
                with st.spinner("Loading BART model and generating summary..."):
                    info, bundle = _get_cached_model()
                    result = summarize_with_bundle(
                        text=validation.cleaned_text,
                        info=info,
                        bundle=bundle,
                    )
                orig_wc = count_words(result.cleaned_input)
                sum_wc = count_words(result.summary)
                st.session_state["generated_summary"] = result.summary
                st.session_state["orig_words"] = orig_wc
                st.session_state["summary_words"] = sum_wc
                st.session_state["compression_pct"] = calculate_compression_pct(orig_wc, sum_wc)
                st.session_state["chunks_processed"] = result.chunks_processed
                st.session_state["model_used"] = result.model_label
                st.session_state["elapsed_sec"] = result.elapsed_seconds
            except SummarizerError as exc:
                st.markdown(
                    f'<div class="status-banner-warn">{html.escape(str(exc))}</div>',
                    unsafe_allow_html=True,
                )
            except Exception:
                st.markdown(
                    '<div class="status-banner-warn">Unable to generate a summary right now. Please check your input and retry.</div>',
                    unsafe_allow_html=True,
                )

    # Output Section
    if st.session_state["generated_summary"]:
        summary = st.session_state["generated_summary"]
        orig_wc = st.session_state["orig_words"]
        sum_wc = st.session_state["summary_words"]
        comp_pct = st.session_state["compression_pct"]
        chunks = st.session_state["chunks_processed"]

        st.markdown(
            f"""
            <div class="panel-card">
                <div class="status-banner-ok">
                    Summary generated ({chunks} chunk{"s" if chunks != 1 else ""} · {st.session_state["elapsed_sec"]:.2f}s · {html.escape(st.session_state["model_used"])})
                </div>
                <div class="panel-heading">Generated Summary</div>
                <div class="summary-box">{html.escape(summary)}</div>
            """,
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Original Word Count", f"{orig_wc:,}")
        m2.metric("Summary Word Count", f"{sum_wc:,}")
        m3.metric("Compression", f"{comp_pct:.1f}%")

        st.write("")
        act1, act2, _ = st.columns([1.2, 1.3, 1.5])
        with act1:
            _render_copy_button(summary)
        with act2:
            txt_content = (
                f"Text Summarization Output\n"
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                f"Model: {st.session_state['model_used']}\n"
                f"Original Words: {orig_wc} | Summary Words: {sum_wc} | Compression: {comp_pct:.1f}%\n\n"
                f"Summary:\n{summary}\n"
            )
            st.download_button(
                "Download Summary (.txt)",
                data=txt_content,
                file_name=f"summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                width="stretch",
            )

        with st.expander("Copyable Plain Text"):
            st.code(summary, language=None)

        st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
