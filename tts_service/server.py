"""
Kokoro-82M FastAPI TTS service.

POST /synthesize
    Body (JSON):
        text      : str   — text to synthesise (required)
        filename  : str   — returned Content-Disposition name  (default: output.wav)
        voice     : str   — voice ID                           (default: af_heart)
        speed     : float — speech speed multiplier            (default: 1.0)
        lang_code : str   — language code                      (default: a)
    Response: audio/wav binary

GET /health  →  {"status": "ok"}

Config via environment variables (all optional):
    TTS_DEFAULT_VOICE   — default: af_heart
    TTS_DEFAULT_LANG    — default: a
"""

import io
import logging
import os
import time
import wave
from contextlib import asynccontextmanager

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from kokoro import KPipeline
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

SAMPLE_RATE = 24_000
CHANNELS = 1
_INT16_MAX = 32_767

DEFAULT_VOICE = os.getenv("TTS_DEFAULT_VOICE", "af_heart")
DEFAULT_LANG = os.getenv("TTS_DEFAULT_LANG", "a")


# ---------------------------------------------------------------------------
# PCM helpers
# ---------------------------------------------------------------------------

def _to_pcm16(audio: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (arr * _INT16_MAX).astype(np.int16)


def _build_wav(pcm_chunks: list[np.ndarray]) -> bytes:
    """Concatenate PCM chunks and wrap in a valid WAV container."""
    raw = np.concatenate(pcm_chunks).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(raw)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Pipeline pool
# ---------------------------------------------------------------------------

class PipelinePool:
    """Creates and caches one KPipeline per language code."""

    def __init__(self) -> None:
        self._pipelines: dict[str, KPipeline] = {}

    def get(self, lang_code: str) -> KPipeline:
        if lang_code not in self._pipelines:
            log.info("Creating KPipeline for lang_code='%s'", lang_code)
            self._pipelines[lang_code] = KPipeline(lang_code=lang_code)
        return self._pipelines[lang_code]

    def synthesize(
        self,
        text: str,
        voice: str,
        speed: float,
        lang_code: str,
    ) -> list[np.ndarray]:
        chunks: list[np.ndarray] = []
        for _, _, audio in self.get(lang_code)(text, voice=voice, speed=speed):
            if audio is not None:
                chunks.append(_to_pcm16(np.asarray(audio)))
        return chunks


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

pool: PipelinePool


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pool
    pool = PipelinePool()

    log.info("Warming up pipeline (lang='%s', voice='%s') …", DEFAULT_LANG, DEFAULT_VOICE)
    try:
        pool.synthesize("Hello.", DEFAULT_VOICE, 1.0, DEFAULT_LANG)
        log.info("Warm-up complete.")
    except Exception as exc:
        log.warning("Warm-up skipped: %s", exc)

    yield


app = FastAPI(title="Kokoro TTS", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Request schema
# ---------------------------------------------------------------------------

class SynthesizeRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Text to convert to speech")
    filename: str = Field("output.wav", description="Filename for the returned WAV file")
    voice: str = Field(DEFAULT_VOICE, description="Voice ID (e.g. af_heart, am_adam)")
    speed: float = Field(1.0, ge=0.5, le=2.0, description="Speech speed multiplier")
    lang_code: str = Field(DEFAULT_LANG, description="Language code: a=American English, b=British, …")


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    log.info(
        "Synthesize | voice=%s  lang=%s  speed=%.2f  chars=%d  file=%s",
        req.voice, req.lang_code, req.speed, len(req.text), req.filename,
    )
    t0 = time.perf_counter()

    try:
        chunks = pool.synthesize(req.text, req.voice, req.speed, req.lang_code)
    except Exception as exc:
        log.exception("Synthesis failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))

    if not chunks:
        raise HTTPException(status_code=500, detail="Pipeline produced no audio.")

    wav_bytes = _build_wav(chunks)

    elapsed = time.perf_counter() - t0
    total_samples = sum(len(c) for c in chunks)
    duration_s = total_samples / SAMPLE_RATE
    rtf = elapsed / duration_s if duration_s > 0 else 0.0
    log.info(
        "Done | audio=%.2fs  wall=%.2fs  RTF=%.3f  (%.1fx real-time)  wav=%d bytes",
        duration_s, elapsed, rtf, 1.0 / rtf if rtf > 0 else 0, len(wav_bytes),
    )

    filename = req.filename if req.filename.endswith(".wav") else req.filename + ".wav"
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, log_level="info")
