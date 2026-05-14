# 🧠 MeetMind — NLP Meeting Analysis Toolkit

An advanced NLP-powered meeting analysis system that combines **multi-model summarization**, **action item extraction**, **sentiment analysis**, **topic modeling**, and **ROUGE evaluation** — all accessible through an interactive Streamlit dashboard.

---

## 🚀 Features

| Feature | Description | Technology |
|---------|-------------|------------|
| 🎙️ Audio Transcription | Transcribe audio files (.mp3, .mp4, .wav, .m4a) to text | OpenAI Whisper |
| 📝 Extractive Summary | TextRank-based extractive summarization | sumy (LexRank) |
| 🤗 Abstractive Summary (Local) | Transformer-based abstractive summarization | facebook/bart-large-cnn |
| ⚡ Abstractive Summary (Cloud) | LLM-powered summarization via API | GROQ (LLaMA 3.1-8b) |
| 📋 Action Items | Extract tasks, decisions, and deadlines | GROQ (structured prompts) |
| 💭 Sentiment Analysis | Overall + time-series sentiment | cardiffnlp/twitter-roberta-base-sentiment |
| 🏷️ Topic Modeling | LDA topic extraction with keyword weights | sklearn LDA + pyLDAvis |
| 📈 ROUGE Evaluation | Pairwise summary comparison (ROUGE-1/2/L) | rouge-score |
| 📥 PDF Export | Downloadable analysis report | fpdf2 |

---

## 📂 Project Structure

```
meetmind/
├── .env                            # GROQ API key
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── data/
│   └── sample_meetings/
│       └── product_strategy_call.txt
├── src/
│   ├── __init__.py
│   ├── transcriber.py              # Whisper audio transcription
│   ├── summarizer.py               # Multi-model summarization
│   ├── action_extractor.py         # GROQ action item extraction
│   ├── sentiment.py                # RoBERTa sentiment analysis
│   ├── topic_modeler.py            # LDA topic modeling
│   └── evaluator.py                # ROUGE score evaluation
├── app/
│   └── main.py                     # Streamlit dashboard
└── notebooks/
    └── model_comparison.ipynb      # Experimentation notebook
```

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- [FFmpeg](https://ffmpeg.org/) (required for Whisper audio transcription)

### Setup

```bash
# Navigate to MeetMind
cd meetmind

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/macOS

# Install dependencies
pip install -r requirements.txt

# Configure environment
# Edit .env and add your GROQ API key:
#   GROQ_API_KEY=your_key_here
```

---

## ▶️ Usage

### Run the Streamlit Dashboard

```bash
cd meetmind
streamlit run app/main.py
```

### Using the Dashboard

1. **Choose input method** — paste transcript text OR upload audio file
2. **Select models** — check which summarizers and analyses to run
3. **Click "Analyze Meeting"** — results appear in 5 tabs:
   - **Summaries** — side-by-side comparison of all 3 models
   - **Action Items** — structured tables of tasks, decisions, deadlines
   - **Sentiment** — overall sentiment card + time-series chart
   - **Topics** — LDA topic keywords with weight charts
   - **Evaluation** — ROUGE-1/2/L scores with F1 bar charts
4. **Export** — download a PDF report of all results

### Use Individual Modules

```python
from src.summarizer import summarize_all
from src.sentiment import analyze_sentiment
from src.topic_modeler import extract_topics

# Summarize a transcript with all 3 models
results = summarize_all(transcript_text, api_key="your_groq_key")

# Analyze sentiment
sentiment = analyze_sentiment(transcript_text)

# Extract topics
topics = extract_topics(transcript_text, n_topics=3)
```

---

## 🛠️ Tech Stack

- **Python 3.10+**
- **Whisper** (openai-whisper) — speech-to-text
- **Transformers** (HuggingFace) — BART, RoBERTa
- **sumy** — extractive summarization
- **scikit-learn** — LDA topic modeling
- **pyLDAvis** — topic visualization
- **rouge-score** — summary evaluation
- **GROQ** — LLaMA 3.1 API
- **Streamlit** — interactive dashboard
- **Plotly** — interactive charts
- **fpdf2** — PDF generation

---

## 📧 Environment Variables

| Variable | Description |
|----------|-------------|
| `GROQ_API_KEY` | API key for GROQ cloud summarization and action extraction |

---

## 📝 Notes

- HuggingFace models (`bart-large-cnn`, `twitter-roberta-base-sentiment`) download automatically on first run (~1.6GB total)
- Whisper `base` model is used for speed; upgrade to `small` or `medium` for better accuracy
- Each `src/` module is independent and can be imported standalone
- FFmpeg must be installed for Whisper audio transcription to work

---

## 📜 License

MIT License
