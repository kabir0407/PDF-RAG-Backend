import io
import re
import wave
from typing import Tuple
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

TTS_MODELS = [
    "gemini-3.8-flash-lite-tts",
    "gemini-3.8-flash-tts",
    "gemini-2.5-flash-preview-tts",
]

ALLOWED_VOICES = {"Kore", "Puck", "Aoede", "Charon", "Fenrir", "Leda", "Orus", "Zephyr"}
MAX_TTS_CHARS = 2500


def clean_text_for_speech(raw_text: str) -> str:
    """Strip markdown and citation brackets so neural TTS reads naturally."""
    cleaned = re.sub(r"\[Page\s+(\d+)\]", r"Page \1", raw_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"[*#`_~|>]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > MAX_TTS_CHARS:
        cutoff = cleaned.rfind(".", 0, MAX_TTS_CHARS)
        if cutoff > MAX_TTS_CHARS // 2:
            cleaned = cleaned[: cutoff + 1]
        else:
            cleaned = cleaned[:MAX_TTS_CHARS].rsplit(" ", 1)[0]
    return cleaned


def _pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def synthesize_speech_wav(raw_text: str, voice_name: str = "Kore") -> Tuple[bytes, str]:
    """Generate natural human-like speech audio (WAV) using Gemini TTS models."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not configured in backend/.env")

    text = clean_text_for_speech(raw_text)
    if not text:
        raise ValueError("No readable text to synthesize.")

    selected_voice = voice_name if voice_name in ALLOWED_VOICES else "Kore"
    client = genai.Client(api_key=GEMINI_API_KEY)
    last_error: Exception | None = None

    for model_name in TTS_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=text,
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=selected_voice
                            )
                        )
                    ),
                ),
            )
            candidates = response.candidates or []
            if not candidates or not candidates[0].content or not candidates[0].content.parts:
                continue
            inline = candidates[0].content.parts[0].inline_data
            if not inline or not inline.data:
                continue

            audio_bytes = inline.data
            mime = (inline.mime_type or "audio/wav").lower()
            if "l16" in mime or "pcm" in mime:
                audio_bytes = _pcm_to_wav(audio_bytes, sample_rate=24000)
                mime = "audio/wav"

            return audio_bytes, mime
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Voice synthesis unavailable: {last_error}")
