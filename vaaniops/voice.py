"""Voice-to-text adapter for VaaniOps (Slice 3).

Supports:
  1. OpenAI Whisper API (when OPENAI_API_KEY is set and funded)
  2. Free local faster-whisper fallback (bypasses PyAV using stdlib wave + numpy/scipy)
"""
import os
import pathlib
import wave
import numpy as np
from vaaniops.pipeline import answer_query

_LOCAL_MODEL = None


def _load_wav_16k(path: pathlib.Path) -> np.ndarray:
    """Read a WAV file and resample to 16 kHz mono float32 for Whisper."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)

    target_sr = 16000
    if sr != target_sr and len(audio) > 0:
        from scipy.signal import resample
        num_samples = int(len(audio) * target_sr / sr)
        audio = resample(audio, num_samples).astype(np.float32)

    return audio


def _transcribe_local(path: pathlib.Path, language: str = "en-IN") -> str:
    global _LOCAL_MODEL
    from faster_whisper import WhisperModel

    if _LOCAL_MODEL is None:
        _LOCAL_MODEL = WhisperModel("base", device="cpu", compute_type="int8")

    audio = _load_wav_16k(path)
    iso_lang = language.split("-")[0]  # "en-IN" -> "en", "hi-IN" -> "hi", "kn-IN" -> "kn"
    segments, _ = _LOCAL_MODEL.transcribe(audio, language=iso_lang)
    return " ".join(seg.text.strip() for seg in segments).strip()


def transcribe_audio(audio_path: str | pathlib.Path, language: str = "en-IN") -> str:
    """Transcribe a spoken shop-floor query to text."""
    path = pathlib.Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=openai_key)
            iso_lang = language.split("-")[0]
            with path.open("rb") as audio_file:
                transcript = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=iso_lang,
                )
            return transcript.text.strip()
        except Exception as e:
            print(f"OpenAI Whisper failed ({e}); falling back to local faster-whisper...")

    return _transcribe_local(path, language=language)


def handle_voice_query(audio_path: str | pathlib.Path, language: str = "en-IN") -> dict:
    """End-to-end voice query: transcribe audio -> LOTO gate -> manual retrieval."""
    transcript = transcribe_audio(audio_path, language=language)
    result = answer_query(transcript)
    result["language"] = language
    result["transcript"] = transcript
    return result