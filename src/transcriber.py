"""
transcriber.py — Audio-to-text transcription using OpenAI Whisper.

Supports: .mp3, .mp4, .wav, .m4a
Uses Whisper 'base' model for a balance of speed and accuracy.
"""

import os

SUPPORTED_FORMATS = {".mp3", ".mp4", ".wav", ".m4a"}


def transcribe_audio(file_path: str) -> str:
    """
    Transcribe an audio file to text using Whisper.

    Args:
        file_path: Path to the audio file (.mp3, .mp4, .wav, .m4a)

    Returns:
        Transcribed text string, or an error message on failure.
    """
    try:
        # Validate file exists
        if not os.path.isfile(file_path):
            return f"[Error] File not found: {file_path}"

        # Validate format
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in SUPPORTED_FORMATS:
            return f"[Error] Unsupported format '{ext}'. Supported: {', '.join(SUPPORTED_FORMATS)}"

        # Lazy import so the module is importable even without whisper installed
        import whisper

        model = whisper.load_model("base")
        result = model.transcribe(file_path)
        return result.get("text", "").strip()

    except ImportError:
        return "[Error] openai-whisper is not installed. Run: pip install openai-whisper"
    except Exception as e:
        return f"[Error] Transcription failed: {str(e)}"
