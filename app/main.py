"""
MeetMind dashboard.

Professional Streamlit interface for meeting analysis workflows.
"""

import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from fpdf import FPDF

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.action_extractor import extract_action_items
from src.evaluator import evaluate_rouge
from src.sentiment import analyze_sentiment, analyze_sentiment_over_time
from src.summarizer import summarize_bart, summarize_groq, summarize_textrank
from src.topic_modeler import extract_topics
from src.transcriber import SUPPORTED_FORMATS, transcribe_audio

BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_TRANSCRIPT_PATH = BASE_DIR / "data" / "sample_meetings" / "product_strategy_call.txt"

load_dotenv(BASE_DIR / ".env")

st.set_page_config(
    page_title="MeetMind",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');

        :root {
            --bg: #f4efe7;
            --surface: rgba(255, 255, 255, 0.72);
            --surface-strong: rgba(255, 255, 255, 0.9);
            --ink: #172121;
            --muted: #5d676a;
            --line: rgba(23, 33, 33, 0.08);
            --brand: #0f766e;
            --brand-deep: #134e4a;
            --accent: #d97706;
            --glow: rgba(15, 118, 110, 0.18);
            --shadow: 0 22px 60px rgba(34, 46, 52, 0.12);
            --radius-xl: 28px;
            --radius-lg: 20px;
        }

        html, body, [class*="css"] {
            font-family: 'Manrope', sans-serif;
            color: var(--ink);
        }

        .stApp {
            background:
                radial-gradient(circle at top left, rgba(217, 119, 6, 0.14), transparent 28%),
                radial-gradient(circle at top right, rgba(15, 118, 110, 0.18), transparent 32%),
                linear-gradient(180deg, #f8f3ec 0%, #efe8dd 100%);
        }

        .block-container {
            padding-top: 1.6rem !important;
            padding-bottom: 3rem !important;
            max-width: 1380px !important;
        }

        h1, h2, h3, .display-font {
            font-family: 'Playfair Display', serif !important;
            color: var(--ink);
            letter-spacing: -0.03em;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background: var(--surface);
            border: 1px solid rgba(255, 255, 255, 0.55) !important;
            border-radius: var(--radius-xl);
            box-shadow: var(--shadow);
            backdrop-filter: blur(18px);
        }

        [data-testid="stMetric"] {
            background: var(--surface-strong);
            border: 1px solid var(--line);
            border-radius: var(--radius-lg);
            padding: 0.9rem 1rem;
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.65);
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            padding: 2rem;
            border-radius: 32px;
            border: 1px solid rgba(255,255,255,0.55);
            background:
                linear-gradient(135deg, rgba(255,255,255,0.8), rgba(255,255,255,0.55)),
                linear-gradient(120deg, rgba(15,118,110,0.08), rgba(217,119,6,0.08));
            box-shadow: var(--shadow);
            margin-bottom: 1.5rem;
        }

        .hero-shell::after {
            content: "";
            position: absolute;
            inset: auto -80px -110px auto;
            width: 280px;
            height: 280px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(15,118,110,0.18) 0%, rgba(15,118,110,0) 70%);
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            background: rgba(15,118,110,0.1);
            color: var(--brand-deep);
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
        }

        .hero-title {
            font-size: clamp(1.8rem, 3vw, 2.8rem);
            line-height: 1.15;
            max-width: 100%;
            margin: 1rem 0 0.8rem;
        }

        .hero-copy {
            max-width: 66ch;
            color: var(--muted);
            font-size: 1.02rem;
            line-height: 1.75;
            margin-bottom: 0.8rem;
        }

        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
            margin-top: 1rem;
        }

        .feature-badge,
        .status-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.5rem 0.8rem;
            border-radius: 999px;
            border: 1px solid var(--line);
            background: rgba(255,255,255,0.62);
            font-size: 0.83rem;
            color: var(--ink);
        }

        .status-pill.ok {
            border-color: rgba(15,118,110,0.18);
            color: var(--brand-deep);
            background: rgba(15,118,110,0.08);
        }

        .status-pill.warn {
            border-color: rgba(217,119,6,0.22);
            color: #9a6700;
            background: rgba(217,119,6,0.08);
        }

        .section-kicker {
            color: var(--brand);
            font-size: 0.76rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.14em;
            margin-bottom: 0.4rem;
        }

        .card-title {
            font-size: 1.8rem;
            margin-bottom: 0.35rem;
        }

        .card-copy {
            color: var(--muted);
            line-height: 1.7;
            margin-bottom: 1rem;
        }

        .kpi-card {
            padding: 1.1rem 1.2rem;
            border-radius: var(--radius-lg);
            background: linear-gradient(180deg, rgba(255,255,255,0.8), rgba(255,255,255,0.6));
            border: 1px solid var(--line);
            box-shadow: inset 0 1px 0 rgba(255,255,255,0.75);
        }

        .kpi-label {
            color: var(--muted);
            text-transform: uppercase;
            letter-spacing: 0.12em;
            font-size: 0.72rem;
            font-weight: 800;
            margin-bottom: 0.55rem;
        }

        .kpi-value {
            font-size: 2rem;
            font-weight: 800;
            color: var(--ink);
            line-height: 1;
        }

        .kpi-note {
            color: var(--muted);
            font-size: 0.84rem;
            margin-top: 0.55rem;
        }

        .insight-strip {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 0.8rem;
            margin-top: 0.4rem;
            margin-bottom: 1rem;
        }

        .summary-card,
        .mini-panel,
        .empty-card {
            border-radius: var(--radius-lg);
            border: 1px solid var(--line);
            background: rgba(255,255,255,0.7);
            padding: 1rem 1.1rem;
        }

        .summary-card {
            max-height: 360px;
            overflow-y: auto;
            border-left: 4px solid var(--brand);
            margin-bottom: 1rem;
            transition: box-shadow 0.2s ease;
        }

        .summary-card:hover {
            box-shadow: 0 8px 24px rgba(34, 46, 52, 0.1);
        }

        .summary-card.model-textrank {
            border-left-color: #0f766e;
            background: linear-gradient(135deg, rgba(15,118,110,0.04), rgba(255,255,255,0.7));
        }

        .summary-card.model-bart {
            border-left-color: #4f46e5;
            background: linear-gradient(135deg, rgba(79,70,229,0.04), rgba(255,255,255,0.7));
        }

        .summary-card.model-groq {
            border-left-color: #d97706;
            background: linear-gradient(135deg, rgba(217,119,6,0.04), rgba(255,255,255,0.7));
        }

        .summary-label {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.38rem 0.7rem;
            border-radius: 999px;
            background: rgba(15,118,110,0.1);
            color: var(--brand-deep);
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            margin-bottom: 0.8rem;
        }

        .summary-label.label-textrank { background: rgba(15,118,110,0.1); color: #134e4a; }
        .summary-label.label-bart { background: rgba(79,70,229,0.1); color: #3730a3; }
        .summary-label.label-groq { background: rgba(217,119,6,0.1); color: #92400e; }

        .summary-meta {
            color: var(--muted);
            font-size: 0.78rem;
            margin-bottom: 0.6rem;
            font-weight: 600;
        }

        .summary-text {
            color: #2b3437;
            line-height: 1.75;
            font-size: 0.95rem;
        }

        .empty-state-shell {
            padding: 2rem 1rem 0.5rem;
        }

        .empty-state-title {
            font-size: 2.1rem;
            margin-bottom: 0.4rem;
        }

        .empty-state-copy {
            color: var(--muted);
            max-width: 54ch;
            line-height: 1.75;
        }

        .workflow-list {
            margin: 0.5rem 0 0;
            padding-left: 1rem;
            color: var(--muted);
            line-height: 1.9;
        }

        .stButton > button,
        .stDownloadButton > button {
            width: 100%;
            border-radius: 999px !important;
            border: none !important;
            padding: 0.82rem 1.25rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.01em;
            transition: transform 0.2s ease, box-shadow 0.2s ease, background 0.2s ease;
        }

        .stButton > button {
            background: linear-gradient(135deg, var(--brand), var(--brand-deep)) !important;
            color: white !important;
            box-shadow: 0 16px 28px var(--glow) !important;
        }

        .stDownloadButton > button {
            background: linear-gradient(135deg, #1f2937, #111827) !important;
            color: white !important;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-1px);
        }

        .stTextArea textarea,
        .stTextInput input,
        .stSelectbox [data-baseweb="select"] > div,
        .stMultiSelect [data-baseweb="select"] > div {
            border-radius: 18px !important;
            border-color: rgba(23,33,33,0.1) !important;
            background: rgba(255,255,255,0.88) !important;
        }

        .stFileUploader > div {
            border-radius: 20px !important;
            border: 1px dashed rgba(15,118,110,0.35) !important;
            background: rgba(255,255,255,0.56) !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 0.45rem;
            margin-bottom: 0.8rem;
        }

        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            background: rgba(255,255,255,0.55);
            border: 1px solid transparent;
            padding: 0.5rem 0.95rem;
        }

        .stTabs [aria-selected="true"] {
            background: rgba(15,118,110,0.1) !important;
            border-color: rgba(15,118,110,0.18) !important;
            color: var(--brand-deep) !important;
        }

        .stDataFrame,
        .stAlert {
            border-radius: 18px !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    defaults = {
        "transcript_input": "",
        "analysis_source": "Paste transcript",
        "summaries": {},
        "actions": {},
        "sentiment_overall": {},
        "sentiment_time": [],
        "topics": [],
        "rouge": {},
        "last_input_mode": "text",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def is_error_text(text: str) -> bool:
    return isinstance(text, str) and text.strip().startswith("[")


def render_kpi(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def safe_encode(text: str) -> str:
    text = str(text)
    # Replace common unicode characters with ASCII equivalents
    replacements = {
        "\u2022": "-",  # bullet
        "\u2013": "-",  # en-dash
        "\u2014": "--", # em-dash
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2026": "...",# ellipsis
        "\u00b7": "-",  # middle dot
        "\u200b": "",   # zero-width space
        "\u00a0": " ",  # non-breaking space
        "---": "- - -",
        "___": "_ _ _",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    # Filter to latin-1 safe characters only
    cleaned = ""
    for ch in text:
        try:
            ch.encode("latin-1")
            cleaned += ch
        except UnicodeEncodeError:
            cleaned += " "
    # Break very long words to prevent FPDF horizontal overflow
    words = []
    for word in cleaned.split(" "):
        if len(word) > 50:
            words.extend(word[i:i + 50] for i in range(0, len(word), 50))
        else:
            words.append(word)
    return " ".join(words)


def generate_pdf() -> bytes:
    try:
        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        def write_text(text, font_style="", font_size=10):
            """Write text, always resetting X to left margin first."""
            pdf.set_font("Helvetica", font_style, font_size)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(w=pdf.epw, h=5, text=safe_encode(text))

        def write_heading(text, font_size=14):
            """Write a section heading."""
            pdf.set_font("Helvetica", "B", font_size)
            pdf.set_x(pdf.l_margin)
            pdf.cell(w=pdf.epw, h=10, text=text)
            pdf.ln(10)

        # Title
        pdf.set_font("Helvetica", "B", 22)
        pdf.cell(w=pdf.epw, h=12, text="MeetMind Analysis Report")
        pdf.ln(14)

        transcript = st.session_state.get("transcript_input", "").strip()
        if transcript:
            write_text(f"Transcript length: {len(transcript.split())} words")
            pdf.ln(4)

        summaries = st.session_state.get("summaries", {})
        if summaries:
            write_heading("Summaries")
            for model, summary_text in summaries.items():
                write_text(model.upper(), font_style="B", font_size=11)
                write_text(str(summary_text))
                pdf.ln(2)

        actions = st.session_state.get("actions", {})
        if actions.get("action_items"):
            write_heading("Action Items")
            for item in actions["action_items"]:
                owner = item.get("owner", "Unassigned")
                task = item.get("task", "Not specified")
                due_date = item.get("due_date", "No due date")
                write_text(f"- {owner}: {task} ({due_date})")

            pdf.ln(2)

        decisions = actions.get("decisions", [])
        if decisions:
            write_heading("Decisions")
            for item in decisions:
                write_text(f"- {item.get('decision', '')}")
            pdf.ln(2)

        deadlines = actions.get("deadlines", [])
        if deadlines:
            write_heading("Deadlines")
            for item in deadlines:
                owner = item.get("owner", "Unassigned")
                write_text(f"- {item.get('item', '')}: {item.get('date', '')} ({owner})")

        return bytes(pdf.output())
    except Exception as e:
        import traceback
        traceback.print_exc()
        fallback = FPDF()
        fallback.add_page()
        fallback.set_font("Helvetica", "B", 16)
        fallback.cell(w=0, h=12, text="MeetMind Report")
        fallback.ln(14)
        fallback.set_font("Helvetica", "", 10)
        fallback.multi_cell(w=0, h=5, text=f"Report generation error: {safe_encode(str(e))}")
        return bytes(fallback.output())



def transcribe_uploaded_file(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        return f"[Error] Unsupported format '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_FORMATS))}"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
        tmp_file.write(uploaded_file.getbuffer())
        tmp_path = tmp_file.name

    try:
        return transcribe_audio(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def run_analysis(
    transcript_text: str,
    run_textrank: bool,
    run_bart: bool,
    run_groq: bool,
    run_actions: bool,
    run_sentiment: bool,
    run_topics: bool,
    run_eval: bool,
) -> None:
    api_key = os.getenv("GROQ_API_KEY")

    st.session_state["summaries"] = {}
    st.session_state["actions"] = {}
    st.session_state["sentiment_overall"] = {}
    st.session_state["sentiment_time"] = []
    st.session_state["topics"] = []
    st.session_state["rouge"] = {}

    summaries = {}
    if run_textrank:
        summaries["textrank"] = summarize_textrank(transcript_text)
    if run_bart:
        summaries["bart"] = summarize_bart(transcript_text)
    if run_groq:
        summaries["groq"] = summarize_groq(transcript_text, api_key)
    st.session_state["summaries"] = summaries

    if run_actions:
        st.session_state["actions"] = extract_action_items(transcript_text, api_key)
    if run_sentiment:
        st.session_state["sentiment_overall"] = analyze_sentiment(transcript_text)
        st.session_state["sentiment_time"] = analyze_sentiment_over_time(transcript_text)
    if run_topics:
        st.session_state["topics"] = extract_topics(transcript_text)
    if run_eval and len(summaries) >= 2:
        st.session_state["rouge"] = evaluate_rouge(summaries)


init_state()

transcript_text = st.session_state.get("transcript_input", "")
summary_map = st.session_state.get("summaries", {})
actions_map = st.session_state.get("actions", {})
word_count = len(transcript_text.split()) if transcript_text else 0
summary_count = len([text for text in summary_map.values() if text and not is_error_text(text)])
action_count = len(actions_map.get("action_items", []))
decision_count = len(actions_map.get("decisions", []))

st.markdown(
    """
    <div class="hero-shell">
        <div class="eyebrow">Meeting Intelligence Studio</div>
        <div class="hero-title">Stylish analysis for transcripts, audio, and action plans.</div>
        <div class="hero-copy">
            MeetMind combines summarization, action extraction, sentiment tracking, topic discovery,
            and ROUGE comparison into one polished review surface.
        </div>
        <div class="badge-row">
            <div class="feature-badge">Text + audio intake</div>
            <div class="feature-badge">Multi-model summaries</div>
            <div class="feature-badge">Decision capture</div>
            <div class="feature-badge">Executive-ready export</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

main_left, main_right = st.columns([1.02, 1.48], gap="large")

with main_left:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Input Studio</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Choose your source</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-copy">Start from pasted notes, transcribe an uploaded recording, or load the bundled sample transcript for a quick product walkthrough.</div>',
            unsafe_allow_html=True,
        )

        input_mode = st.radio(
            "Input source",
            ["Paste transcript", "Upload audio", "Use sample"],
            horizontal=True,
            index=["Paste transcript", "Upload audio", "Use sample"].index(st.session_state["analysis_source"]),
        )
        st.session_state["analysis_source"] = input_mode

        if input_mode == "Paste transcript":
            st.text_area(
                "Transcript",
                key="transcript_input",
                height=280,
                placeholder="Paste your meeting transcript here. Include speaker turns if you have them for better action and sentiment extraction.",
            )
            st.session_state["last_input_mode"] = "text"

        elif input_mode == "Upload audio":
            uploaded_audio = st.file_uploader(
                "Audio file",
                type=[ext.replace(".", "") for ext in sorted(SUPPORTED_FORMATS)],
                help="Supported formats: mp3, mp4, wav, m4a",
            )
            if uploaded_audio is not None:
                if st.button("Transcribe audio"):
                    with st.spinner("Transcribing uploaded audio with Whisper..."):
                        transcript_result = transcribe_uploaded_file(uploaded_audio)
                    if is_error_text(transcript_result):
                        st.error(transcript_result)
                    else:
                        st.session_state["transcript_input"] = transcript_result
                        st.session_state["last_input_mode"] = "audio"
                        st.success("Audio transcribed successfully. Review the transcript below before analysis.")
                        st.rerun()

            st.text_area(
                "Transcribed transcript",
                key="transcript_input",
                height=240,
                placeholder="Your transcription will appear here after processing.",
            )

        else:
            sample_loaded = False
            if SAMPLE_TRANSCRIPT_PATH.exists():
                if st.button("Load sample transcript"):
                    st.session_state["transcript_input"] = SAMPLE_TRANSCRIPT_PATH.read_text(encoding="utf-8")
                    st.session_state["last_input_mode"] = "sample"
                    sample_loaded = True
                    st.rerun()
            else:
                st.warning("Sample transcript file is missing from the project.")

            if not sample_loaded:
                st.text_area(
                    "Sample transcript preview",
                    key="transcript_input",
                    height=240,
                    placeholder="Load the included sample transcript to preview the app.",
                )

    with st.container(border=True):
        st.markdown('<div class="section-kicker">Analysis Stack</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Pick the pipelines</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-copy">Blend fast local models with cloud reasoning and diagnostics. Keep evaluation enabled when comparing more than one summary model.</div>',
            unsafe_allow_html=True,
        )

        opt_col1, opt_col2 = st.columns(2, gap="medium")
        with opt_col1:
            run_textrank = st.checkbox("LexRank / TextRank summary", value=True)
            run_bart = st.checkbox("BART abstractive summary", value=True)
            run_groq = st.checkbox("GROQ cloud summary", value=True)
            run_eval = st.checkbox("ROUGE comparison", value=True)
        with opt_col2:
            run_actions = st.checkbox("Action items and decisions", value=True)
            run_sentiment = st.checkbox("Sentiment analysis", value=True)
            run_topics = st.checkbox("Topic modeling", value=True)

        source_label = {
            "text": "Manual transcript",
            "audio": "Audio transcription",
            "sample": "Bundled sample",
        }.get(st.session_state["last_input_mode"], "Manual transcript")

        badge_class = "ok" if os.getenv("GROQ_API_KEY") else "warn"
        badge_text = "GROQ connected" if os.getenv("GROQ_API_KEY") else "GROQ key missing"
        st.markdown(
            f"""
            <div class="badge-row">
                <div class="status-pill ok">Current source: {source_label}</div>
                <div class="status-pill {badge_class}">{badge_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        analyze_clicked = st.button("Analyze Meeting", type="primary")
        if analyze_clicked:
            current_transcript = st.session_state.get("transcript_input", "").strip()
            if not current_transcript:
                st.warning("Provide a transcript or transcribe an audio file before running the analysis.")
            else:
                with st.spinner("Running summarization, extraction, and visualization pipelines..."):
                    run_analysis(
                        current_transcript,
                        run_textrank,
                        run_bart,
                        run_groq,
                        run_actions,
                        run_sentiment,
                        run_topics,
                        run_eval,
                    )
                st.rerun()


with main_right:
    with st.container(border=True):
        st.markdown('<div class="section-kicker">Results Workspace</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Review and share</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-copy">Generated summaries, task extraction, sentiment, topics, and quality metrics are organized into dedicated views so the team can move from insight to action quickly.</div>',
            unsafe_allow_html=True,
        )

        if not summary_map and not actions_map and not st.session_state.get("sentiment_overall") and not st.session_state.get("topics"):
            st.markdown(
                """
                <div class="empty-state-shell">
                    <div class="empty-state-title display-font">No analysis yet</div>
                    <div class="empty-state-copy">
                        Load the sample transcript or paste a real meeting, then run the analysis stack.
                        The redesigned UI will populate this workspace with executive summaries, decision logs,
                        sentiment movement, thematic clusters, and evaluation charts.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            preview_cols = st.columns(3)
            preview_cards = [
                ("Summary Deck", "Compare extractive and abstractive outputs side by side."),
                ("Action Ledger", "Capture owners, due dates, and decisions without digging through notes."),
                ("Quality Signals", "Use topic, sentiment, and ROUGE views to validate the output."),
            ]
            for col, (title, text) in zip(preview_cols, preview_cards):
                with col:
                    st.markdown(
                        f"""
                        <div class="empty-card">
                            <strong>{title}</strong>
                            <div style="color: var(--muted); line-height: 1.7; margin-top: 0.45rem;">{text}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
        else:
            avg_summary_words = 0
            valid_summaries = [text for text in summary_map.values() if text and not is_error_text(text)]
            if valid_summaries:
                avg_summary_words = round(sum(len(text.split()) for text in valid_summaries) / len(valid_summaries))

            st.markdown(
                f"""
                <div class="insight-strip">
                    <div class="mini-panel"><strong>{len(valid_summaries)}</strong><br><span style="color: var(--muted);">summary variants ready</span></div>
                    <div class="mini-panel"><strong>{avg_summary_words}</strong><br><span style="color: var(--muted);">average summary words</span></div>
                    <div class="mini-panel"><strong>{action_count}</strong><br><span style="color: var(--muted);">tracked action items</span></div>
                    <div class="mini-panel"><strong>{len(st.session_state.get("topics", []))}</strong><br><span style="color: var(--muted);">topic clusters extracted</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            tab_summary, tab_actions, tab_sentiment, tab_topics, tab_quality = st.tabs(
                ["Summaries", "Actions", "Sentiment", "Topics", "Quality"]
            )

            with tab_summary:
                if summary_map:
                    model_descriptions = {
                        "textrank": "Extractive — LexRank algorithm",
                        "bart": "Abstractive — BART neural model",
                        "groq": "Cloud — LLaMA 3.1 via GROQ",
                    }
                    for model_name, summary_text in summary_map.items():
                        label = model_name.upper()
                        css_model = model_name.lower()
                        desc = model_descriptions.get(model_name, "")
                        word_count_summary = len(str(summary_text).split()) if summary_text else 0
                        if is_error_text(summary_text):
                            st.error(f"{label}: {summary_text}")
                        else:
                            # Convert markdown-style formatting for GROQ
                            display_text = str(summary_text).replace('\n', '<br>')
                            st.markdown(
                                f"""
                                <div class="summary-card model-{css_model}">
                                    <div class="summary-label label-{css_model}">{label}</div>
                                    <div class="summary-meta">{desc} &middot; {word_count_summary} words</div>
                                    <div class="summary-text">{display_text}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )
                else:
                    st.info("No summaries were generated in the latest run.")

            with tab_actions:
                actions = st.session_state.get("actions", {})
                if actions.get("error"):
                    st.warning(actions["error"])

                action_cols = st.columns(3)
                with action_cols[0]:
                    st.metric("Action items", len(actions.get("action_items", [])))
                with action_cols[1]:
                    st.metric("Decisions", len(actions.get("decisions", [])))
                with action_cols[2]:
                    st.metric("Deadlines", len(actions.get("deadlines", [])))

                if actions.get("action_items"):
                    st.markdown("**Action items**")
                    st.dataframe(pd.DataFrame(actions["action_items"]), width="stretch", hide_index=True)
                else:
                    st.info("No action items extracted.")

                info_cols = st.columns(2)
                with info_cols[0]:
                    st.markdown("**Decisions**")
                    decisions = actions.get("decisions", [])
                    if decisions:
                        for item in decisions:
                            st.markdown(f"- {item.get('decision', 'No decision text')}")
                    else:
                        st.caption("No decisions found.")

                with info_cols[1]:
                    st.markdown("**Deadlines**")
                    deadlines = actions.get("deadlines", [])
                    if deadlines:
                        st.dataframe(pd.DataFrame(deadlines), width="stretch", hide_index=True)
                    else:
                        st.caption("No deadlines found.")

            with tab_sentiment:
                sentiment = st.session_state.get("sentiment_overall", {})
                if sentiment and not sentiment.get("error"):
                    sentiment_cols = st.columns([0.9, 1.1])
                    with sentiment_cols[0]:
                        label = sentiment.get("label", "unknown").upper()
                        confidence = sentiment.get("score", 0.0)
                        st.metric("Overall sentiment", label, f"{confidence:.1%} confidence")
                        all_scores = sentiment.get("all_scores", {})
                        if all_scores:
                            score_df = pd.DataFrame(
                                [{"Sentiment": key.upper(), "Score": value} for key, value in all_scores.items()]
                            )
                            score_fig = px.bar(
                                score_df,
                                x="Sentiment",
                                y="Score",
                                color="Sentiment",
                                color_discrete_map={
                                    "POSITIVE": "#0f766e",
                                    "NEUTRAL": "#64748b",
                                    "NEGATIVE": "#dc2626",
                                    "LABEL_0": "#dc2626",
                                    "LABEL_1": "#64748b",
                                    "LABEL_2": "#0f766e",
                                },
                            )
                            score_fig.update_layout(
                                height=300,
                                showlegend=False,
                                plot_bgcolor="rgba(0,0,0,0)",
                                paper_bgcolor="rgba(0,0,0,0)",
                                margin=dict(l=0, r=0, t=10, b=0),
                            )
                            st.plotly_chart(score_fig, width="stretch")
                    with sentiment_cols[1]:
                        sentiment_time = st.session_state.get("sentiment_time", [])
                        if sentiment_time and not sentiment_time[0].get("error"):
                            time_df = pd.DataFrame(sentiment_time)
                            line_fig = px.line(
                                time_df,
                                x="chunk_index",
                                y="score",
                                color="label",
                                markers=True,
                                hover_data={"text_preview": True},
                                color_discrete_map={
                                    "positive": "#0f766e",
                                    "neutral": "#64748b",
                                    "negative": "#dc2626",
                                    "LABEL_0": "#dc2626",
                                    "LABEL_1": "#64748b",
                                    "LABEL_2": "#0f766e",
                                },
                            )
                            line_fig.update_layout(
                                title="Sentiment by conversation chunk",
                                height=360,
                                plot_bgcolor="rgba(0,0,0,0)",
                                paper_bgcolor="rgba(0,0,0,0)",
                                margin=dict(l=0, r=0, t=45, b=0),
                            )
                            st.plotly_chart(line_fig, width="stretch")
                        else:
                            st.info("Sentiment trend data is not available.")
                elif sentiment.get("error"):
                    st.warning(sentiment["error"])
                else:
                    st.info("Sentiment analysis was not run in the latest pass.")

            with tab_topics:
                topics = st.session_state.get("topics", [])
                if topics and not topics[0].get("error"):
                    topic_cols = st.columns(min(3, len(topics)))
                    for idx, topic in enumerate(topics):
                        keywords = topic.get("keywords", [])
                        keywords_text = ", ".join(item["word"] for item in keywords) if keywords else "No keywords found"
                        with topic_cols[idx % len(topic_cols)]:
                            st.markdown(
                                f"""
                                <div class="summary-card">
                                    <div class="summary-label">Topic {topic['topic']}</div>
                                    <div class="summary-text">{keywords_text}</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                    topic_rows = []
                    for topic in topics:
                        for keyword in topic.get("keywords", []):
                            topic_rows.append(
                                {
                                    "Topic": f"Topic {topic['topic']}",
                                    "Keyword": keyword["word"],
                                    "Weight": keyword["weight"],
                                }
                            )
                    if topic_rows:
                        topic_fig = px.bar(
                            pd.DataFrame(topic_rows),
                            x="Keyword",
                            y="Weight",
                            color="Topic",
                            barmode="group",
                            height=360,
                        )
                        topic_fig.update_layout(
                            plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)",
                            margin=dict(l=0, r=0, t=25, b=0),
                        )
                        st.plotly_chart(topic_fig, width="stretch")
                elif topics and topics[0].get("error"):
                    st.warning(topics[0]["error"])
                else:
                    st.info("Topic modeling was not run in the latest pass.")

            with tab_quality:
                rouge = st.session_state.get("rouge", {})
                if rouge and not rouge.get("error"):
                    rouge_rows = []
                    for pair_name, metrics in rouge.items():
                        for metric_name, values in metrics.items():
                            rouge_rows.append(
                                {
                                    "Pair": pair_name.replace("_vs_", " vs ").title(),
                                    "Metric": metric_name.upper(),
                                    "F1": values["f1"],
                                }
                            )
                    rouge_df = pd.DataFrame(rouge_rows)
                    rouge_fig = px.bar(
                        rouge_df,
                        x="Pair",
                        y="F1",
                        color="Metric",
                        barmode="group",
                        height=360,
                    )
                    rouge_fig.update_layout(
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        margin=dict(l=0, r=0, t=25, b=0),
                    )
                    st.plotly_chart(rouge_fig, width="stretch")
                    st.dataframe(rouge_df, width="stretch", hide_index=True)
                elif rouge.get("error"):
                    st.info(rouge["error"])
                else:
                    st.info("ROUGE comparison requires at least two valid summaries.")

                if summary_map:
                    compare_rows = []
                    for model_name, summary_text in summary_map.items():
                        compare_rows.append(
                            {
                                "Model": model_name.upper(),
                                "Status": "Error" if is_error_text(summary_text) else "Ready",
                                "Words": len(summary_text.split()) if isinstance(summary_text, str) else 0,
                            }
                        )
                    st.markdown("**Model output snapshot**")
                    st.dataframe(pd.DataFrame(compare_rows), width="stretch", hide_index=True)

    with st.container(border=True):
        st.markdown('<div class="section-kicker">Export</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Share a polished report</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-copy">Download the latest analysis as a PDF with summaries, decisions, and task follow-up details.</div>',
            unsafe_allow_html=True,
        )

        pdf_bytes = generate_pdf()
        st.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name="meetmind_analysis_report.pdf",
            mime="application/pdf",
        )
