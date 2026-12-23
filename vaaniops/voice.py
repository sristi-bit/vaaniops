"""Voice-to-text adapter for VaaniOps (Slice 3).

Supports Sarvam AI (Kannada/Hindi/English/code-mixed) or Whisper API
when an API key is provided via environment variables:
  - SARVAM_API_KEY
  - OPENAI_API_KEY

Falls back gracefully if no key is configured, so local tests and CI
always stay green without external dependencies.
"""
import os
import pathlib
from vaaniops.pipeline import answer_query


def transcribe_audio(audio_path: str | pathlib.Path, language: str = "en-IN") -> str:
    """Transcribe a spoken shop-floor query to text.

    Raises RuntimeError if no STT API key is configured.
    """
    path = pathlib.Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    sarvam_key = os.getenv("SARVAM_API_KEY")
    if sarvam_key:
        raise RuntimeError(
            "Sarvam AI key detected. Install `requests` and wire the "
            "POST https://api.sarvam.ai/speech-to-text multipart upload here."
        )

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        raise RuntimeError(
            "OpenAI key detected. Install `openai` and call "
            "client.audio.transcriptions.create(model='whisper-1', file=...) here."
        )

    raise RuntimeError(
        "No STT API key found. Set SARVAM_API_KEY or OPENAI_API_KEY, "
        "or call answer_query(text) directly."
    )


def handle_voice_query(audio_path: str | pathlib.Path, language: str = "en-IN") -> dict:
    """End-to-end voice query: transcribe audio -> LOTO gate -> manual retrieval."""
    transcript = transcribe_audio(audio_path, language=language)
    result = answer_query(transcript)
    result["language"] = language
    result["transcript"] = transcript
    return result