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

POST /generate-script
    Body (JSON): project metadata + ai_config (provider/model/api_key) + narrative_goals
    Response: structured JSON narration script with segments and assembly instructions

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
from typing import Literal, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from kokoro import KPipeline
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Narration-script Pydantic schemas
# ---------------------------------------------------------------------------

class AiConfig(BaseModel):
    provider: Literal["claude", "openai", "gemini", "mistral"]
    model: str = Field(..., description="Model identifier, e.g. gpt-4o, claude-3-5-sonnet-20241022")
    api_key: str = Field(..., description="Provider API key")


class NarrativeGoal(BaseModel):
    timestamp: Optional[str] = Field(
        None,
        description="Optional HH:MM:SS anchor for this segment, e.g. '00:00:05'",
    )
    gist: str = Field(..., description="What should be narrated at this point")
    keywords: list[str] = Field(default_factory=list, description="Technical terms to weave in")
    max_duration: Optional[float] = Field(
        None, ge=1.0, description="Maximum duration for this segment in seconds"
    )


class GenerateScriptRequest(BaseModel):
    project_name: str
    video_url: Optional[str] = None
    global_context: str = Field(..., description="Overall tone, audience, style instructions")
    ai_config: AiConfig
    narrative_goals: list[NarrativeGoal] = Field(..., min_length=1)


class TtsConfig(BaseModel):
    voice: str = Field(..., description="Kokoro voice ID, e.g. af_heart")
    speed: float = Field(..., ge=0.5, le=2.0)
    emotion: str = Field(..., description="Delivery style, e.g. calm, enthusiastic, dramatic")


class Segment(BaseModel):
    id: str
    start_time_seconds: float
    end_time_seconds: float
    target_duration: float
    script: str
    tts_config: TtsConfig


class AssemblyInstructions(BaseModel):
    background_music_ducking: bool
    output_format: str
    resolution: str
    notes: Optional[str] = None


class NarrationScript(BaseModel):
    project_id: str
    generated_at: str
    segments: list[Segment]
    assembly_instructions: AssemblyInstructions


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_llm(ai_config: AiConfig):
    """Return the appropriate LangChain chat model with structured output."""
    provider = ai_config.provider
    model = ai_config.model
    key = ai_config.api_key

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=model, api_key=key, temperature=0.7)
    elif provider == "claude":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=model, api_key=key, temperature=0.7)
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=0.7)
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model=model, api_key=key, temperature=0.7)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return llm.with_structured_output(NarrationScript)


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are an expert video narration scriptwriter.
Given a global context and a list of narrative goals, produce a complete narration script.

Rules:
- Each narrative goal becomes exactly one segment in the output.
- If a narrative goal has a timestamp (HH:MM:SS), use it as the segment's start_time_seconds.
  Otherwise distribute segments evenly based on max_duration hints or estimate 10 seconds each.
- end_time_seconds = start_time_seconds + target_duration (≤ max_duration when specified).
- Weave the provided keywords naturally into each segment's script.
- Choose tts_config voice/speed/emotion to match the tone of the script and global context.
  Available voices: af_heart, af_bella, af_nicole, am_adam, am_michael, bf_emma, bm_george.
- Set assembly_instructions to sensible production defaults.
- Assign a short slug-style id to each segment (e.g. "seg_01", "seg_02").
- generated_at must be an ISO-8601 UTC timestamp.
- project_id must be a UUID v4 string.
- CRITICAL: You must calculate the word count for the script based on a strict 2.5 words-per-second limit.
- Formula: target_duration * 2.5 = MAXIMUM allowed words for the segment.
- Example: If target_duration is 5.0 seconds, the script MUST be under 12 words. Do not exceed this limit under any circumstances.
"""

_HUMAN_PROMPT = """\
Project: {project_name}
Video URL: {video_url}

Global context:
{global_context}

Narrative goals ({goal_count} segments):
{goals_text}

Generate the full narration script now.
"""

_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _SYSTEM_PROMPT),
    ("human", _HUMAN_PROMPT),
])


def _format_goals(goals: list[NarrativeGoal]) -> str:
    lines: list[str] = []
    for i, g in enumerate(goals, 1):
        ts = f" at {g.timestamp}" if g.timestamp else ""
        kw = f" | keywords: {', '.join(g.keywords)}" if g.keywords else ""
        dur = f" | max_duration: {g.max_duration}s" if g.max_duration else ""
        lines.append(f"  {i}.{ts} {g.gist}{kw}{dur}")
    return "\n".join(lines)

SAMPLE_RATE = 24_000
CHANNELS = 1
_INT16_MAX = 32_767

DEFAULT_VOICE = os.getenv("TTS_DEFAULT_VOICE", "af_heart")
DEFAULT_LANG = os.getenv("TTS_DEFAULT_LANG", "a")


# ---------------------------------------------------------------------------
# PCM helper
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
        wf.setsampwidth(2)          # int16 = 2 bytes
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

    yield  # server is live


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
# Narration-script endpoint
# ---------------------------------------------------------------------------

@app.post("/generate-script", response_model=NarrationScript)
def generate_script(req: GenerateScriptRequest):
    log.info(
        "GenerateScript | project=%s  provider=%s  model=%s  goals=%d",
        req.project_name, req.ai_config.provider, req.ai_config.model,
        len(req.narrative_goals),
    )
    t0 = time.perf_counter()

    try:
        llm = _build_llm(req.ai_config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        log.exception("Failed to initialise LLM: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM init failed: {exc}")

    chain = _PROMPT | llm

    try:
        result: NarrationScript = chain.invoke({
            "project_name": req.project_name,
            "video_url": req.video_url or "N/A",
            "global_context": req.global_context,
            "goal_count": len(req.narrative_goals),
            "goals_text": _format_goals(req.narrative_goals),
        })
    except Exception as exc:
        log.exception("LLM call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    elapsed = time.perf_counter() - t0
    log.info(
        "GenerateScript done | segments=%d  wall=%.2fs",
        len(result.segments), elapsed,
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, log_level="info")
