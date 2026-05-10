"""
Narration-script generation service.

POST /generate-script
    Body (JSON): project metadata + ai_config (provider/model/api_key) + narrative_goals
    Response: structured JSON narration script with segments and assembly instructions

POST /rewrite-shorter
    Body (JSON): original_script + target_duration_seconds + ai_config + keywords[]
    Response: { rewritten_script, word_count, max_word_count }
    Rewrites an oversized script to fit under (target_duration * 2.5) words.

POST /rewrite-longer
    Body (JSON): original_script + target_duration_seconds + ai_config + keywords[]
    Response: { rewritten_script, word_count, max_word_count }
    Expands a too-short script to better fill the target slot (target_duration * 2.5 words).

POST /generate-composition
    Body (JSON): { prompt, model, api_key }
    Response: CompositionSpec — a Remotion video composition spec (scenes, timing, theme).
    Uses ChatGoogleGenerativeAI (langchain-google-genai) with structured output.

GET /health  →  {"status": "ok"}
"""

import logging
import time
from typing import Literal, Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Request / response Pydantic schemas
# ---------------------------------------------------------------------------

class AiConfig(BaseModel):
    provider: Literal["claude", "openai", "gemini", "google", "mistral"]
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


class RewriteShorterRequest(BaseModel):
    original_script: str = Field(..., description="The oversized script to rewrite")
    target_duration_seconds: float = Field(..., gt=0, description="Target duration in seconds")
    ai_config: AiConfig
    keywords: list[str] = Field(default_factory=list, description="Keywords to preserve")


class RewrittenScript(BaseModel):
    rewritten_script: str = Field(..., description="The rewritten script under the word count limit")
    word_count: int = Field(..., description="Actual word count of the rewritten script")
    max_word_count: int = Field(..., description="The word count limit that was enforced")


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
    elif provider in ("gemini", "google"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=0.7)
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model=model, api_key=key, temperature=0.7)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return llm.with_structured_output(NarrationScript)


def _build_rewrite_llm(ai_config: AiConfig):
    """Same LLM routing, but structured output targets RewrittenScript — not NarrationScript."""
    provider = ai_config.provider
    model = ai_config.model
    key = ai_config.api_key

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=model, api_key=key, temperature=0.3)
    elif provider == "claude":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=model, api_key=key, temperature=0.3)
    elif provider in ("gemini", "google"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model=model, google_api_key=key, temperature=0.3)
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model=model, api_key=key, temperature=0.3)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    return llm.with_structured_output(RewrittenScript)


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


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Narration Script Generator", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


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
# Rewrite-shorter prompt + endpoint
# ---------------------------------------------------------------------------

_REWRITE_SYSTEM_PROMPT = """\
You are a professional script editor specializing in concise corporate narration.
Your only job is to rewrite a given script so it is shorter and fits strictly under a word count limit.

Rules:
- The rewritten script MUST be strictly under the max_word_count limit. This is non-negotiable.
- Preserve the core business meaning and any listed keywords.
- Do NOT add new information. Only remove, compress, or rephrase.
- Write in the same professional tone as the original.
- Return the exact word count of your rewritten script.
"""

_REWRITE_HUMAN_PROMPT = """\
Target duration: {target_duration_seconds}s
Maximum word count: {max_word_count} words  (= {target_duration_seconds}s × 2.5 words/sec)
Keywords to preserve: {keywords}

Original script ({original_word_count} words — too long):
{original_script}

Rewrite it now, strictly under {max_word_count} words.
"""

_REWRITE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _REWRITE_SYSTEM_PROMPT),
    ("human", _REWRITE_HUMAN_PROMPT),
])


@app.post("/rewrite-shorter", response_model=RewrittenScript)
def rewrite_shorter(req: RewriteShorterRequest):
    max_word_count = int(req.target_duration_seconds * 2.5)
    original_word_count = len(req.original_script.split())

    log.info(
        "RewriteShorter | provider=%s  original_words=%d  max_words=%d  target=%.1fs",
        req.ai_config.provider, original_word_count, max_word_count, req.target_duration_seconds,
    )

    if original_word_count <= max_word_count:
        # Already fits — return as-is without calling the LLM
        log.info("RewriteShorter | script already fits, skipping LLM call.")
        return RewrittenScript(
            rewritten_script=req.original_script,
            word_count=original_word_count,
            max_word_count=max_word_count,
        )

    try:
        llm = _build_rewrite_llm(req.ai_config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        log.exception("Failed to initialise LLM: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM init failed: {exc}")

    chain = _REWRITE_PROMPT | llm

    t0 = time.perf_counter()
    try:
        result: RewrittenScript = chain.invoke({
            "target_duration_seconds": req.target_duration_seconds,
            "max_word_count": max_word_count,
            "keywords": ", ".join(req.keywords) if req.keywords else "none specified",
            "original_word_count": original_word_count,
            "original_script": req.original_script,
        })
    except Exception as exc:
        log.exception("LLM rewrite call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    elapsed = time.perf_counter() - t0
    log.info(
        "RewriteShorter done | words: %d → %d (limit %d)  wall=%.2fs",
        original_word_count, result.word_count, max_word_count, elapsed,
    )
    return result


# ---------------------------------------------------------------------------
# Rewrite-longer prompt + endpoint
# ---------------------------------------------------------------------------

_REWRITE_LONGER_SYSTEM_PROMPT = """\
You are a professional script writer specializing in corporate video narration.
Your job is to expand a given script so it better fills a target time slot.

Rules:
- The rewritten script MUST be close to but not exceed the max_word_count limit.
- Expand naturally: add relevant detail, context, or transitions — do not repeat phrases.
- Preserve all listed keywords and the core business meaning.
- Maintain the same professional tone as the original.
- Return the exact word count of your rewritten script.
"""

_REWRITE_LONGER_HUMAN_PROMPT = """\
Target duration: {target_duration_seconds}s
Target word count: ~{target_word_count} words  (= {target_duration_seconds}s × 2.5 words/sec)
Keywords to preserve: {keywords}

Original script ({original_word_count} words — too short):
{original_script}

Expand it now to approximately {target_word_count} words.
"""

_REWRITE_LONGER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _REWRITE_LONGER_SYSTEM_PROMPT),
    ("human", _REWRITE_LONGER_HUMAN_PROMPT),
])


class RewriteLongerRequest(BaseModel):
    original_script: str = Field(..., description="The too-short script to expand")
    target_duration_seconds: float = Field(..., gt=0, description="Target duration in seconds")
    ai_config: AiConfig
    keywords: list[str] = Field(default_factory=list, description="Keywords to preserve")


@app.post("/rewrite-longer", response_model=RewrittenScript)
def rewrite_longer(req: RewriteLongerRequest):
    target_word_count = int(req.target_duration_seconds * 2.5)
    original_word_count = len(req.original_script.split())

    log.info(
        "RewriteLonger | provider=%s  original_words=%d  target_words=%d  target=%.1fs",
        req.ai_config.provider, original_word_count, target_word_count, req.target_duration_seconds,
    )

    if original_word_count >= target_word_count:
        log.info("RewriteLonger | script already at or above target, skipping LLM call.")
        return RewrittenScript(
            rewritten_script=req.original_script,
            word_count=original_word_count,
            max_word_count=target_word_count,
        )

    try:
        llm = _build_rewrite_llm(req.ai_config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        log.exception("Failed to initialise LLM: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM init failed: {exc}")

    chain = _REWRITE_LONGER_PROMPT | llm

    t0 = time.perf_counter()
    try:
        result: RewrittenScript = chain.invoke({
            "target_duration_seconds": req.target_duration_seconds,
            "target_word_count": target_word_count,
            "keywords": ", ".join(req.keywords) if req.keywords else "none specified",
            "original_word_count": original_word_count,
            "original_script": req.original_script,
        })
    except Exception as exc:
        log.exception("LLM rewrite-longer call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    elapsed = time.perf_counter() - t0
    log.info(
        "RewriteLonger done | words: %d → %d (target %d)  wall=%.2fs",
        original_word_count, result.word_count, target_word_count, elapsed,
    )
    return result


# ---------------------------------------------------------------------------
# Remotion composition generation — POST /generate-composition
#
# Uses ChatGoogleGenerativeAI (langchain-google-genai) with structured output
# to produce a CompositionSpec that the Remotion SlidesComposition can render.
# ---------------------------------------------------------------------------

class StatItem(BaseModel):
    label: str
    value: str
    trend: Optional[Literal["up", "down", "neutral"]] = "neutral"


class CompositionScene(BaseModel):
    """Single scene in a Remotion video composition.

    All type-specific fields are Optional so the structured-output schema
    stays flat and compatible with all LangChain providers.
    """
    id: str = Field(..., description="Unique snake_case scene identifier, e.g. 'intro_title'")
    type: Literal["title", "content", "bullets", "stat", "quote", "outro"]
    duration_seconds: float = Field(
        ..., ge=2, le=10,
        description="Scene duration in seconds (2–10)",
    )
    transition: Literal["fade", "slide", "zoom"] = Field(
        "fade",
        description="Entry transition for this scene",
    )

    # ── title / content / bullets / outro ───────────────────────────────────
    heading: Optional[str] = Field(None, description="Main heading text")
    # title only
    subheading: Optional[str] = Field(None, description="Subtitle (title scenes only)")
    accent: Optional[str] = Field(None, description="Hex accent colour (title scenes only, e.g. '#a78bfa')")
    # content only
    body: Optional[str] = Field(None, description="Body paragraph (content scenes only, 1-3 sentences)")
    # bullets only
    bullets: Optional[list[str]] = Field(None, description="Bullet points (3-5 items, ≤10 words each)")
    # stat only
    stats: Optional[list[StatItem]] = Field(None, description="2-4 stat cards")
    # quote only
    quote: Optional[str] = Field(None, description="Pull-quote text")
    attribution: Optional[str] = Field(None, description="Quote attribution")
    # outro only
    cta: Optional[str] = Field(None, description="Call-to-action button label")


class CompositionSpec(BaseModel):
    title: str = Field(..., description="Short video title (≤60 chars)")
    description: str = Field(..., description="One-sentence video description")
    theme: Literal["dark", "light"] = Field("dark", description="Colour theme — always 'dark'")
    fps: int = Field(30, description="Frame rate — always 30")
    width: int = Field(1920, description="Video width — always 1920")
    height: int = Field(1080, description="Video height — always 1080")
    scenes: list[CompositionScene] = Field(
        ..., min_length=4, max_length=7,
        description="4–7 scenes; first must be 'title', last must be 'outro'",
    )


class GenerateCompositionRequest(BaseModel):
    prompt: str = Field(..., description="Topic / description for the video")
    model: str = Field("gemini-2.0-flash", description="Google model ID, e.g. 'gemini-1.5-pro'")
    api_key: str = Field(..., description="Google API key (GEMINI_API_KEY)")


_COMPOSITION_SYSTEM_PROMPT = """\
You are a professional video content creator who designs engaging, polished presentation videos.

Given a topic prompt, produce a complete Remotion video composition spec with 4–7 scenes.

Rules:
- The FIRST scene MUST be type "title" (with heading and subheading).
- The LAST scene MUST be type "outro" (with heading and cta).
- Middle scenes (2 to N-1) should be a compelling narrative mix of: content, bullets, stat, quote.
- Each scene needs: id (unique snake_case), type, duration_seconds (2–7), transition (fade/slide/zoom).
- Bullet points: 3–5 items, each ≤ 10 words.
- Stat scenes: 2–4 stats with label, value, and trend (up/down/neutral).
- Keep text concise — slides are read in seconds, not minutes.
- Set fps=30, width=1920, height=1080, theme="dark".
"""

_COMPOSITION_HUMAN_PROMPT = """\
Topic: {prompt}

Generate a professional, engaging video composition spec for this topic.
"""

_COMPOSITION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _COMPOSITION_SYSTEM_PROMPT),
    ("human", _COMPOSITION_HUMAN_PROMPT),
])


@app.post("/generate-composition", response_model=CompositionSpec)
def generate_composition(req: GenerateCompositionRequest):
    log.info(
        "GenerateComposition | model=%s  prompt_len=%d",
        req.model, len(req.prompt),
    )
    t0 = time.perf_counter()

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
        base_llm = ChatGoogleGenerativeAI(
            model=req.model,
            google_api_key=req.api_key,
            temperature=0.7,
        )
        llm = base_llm.with_structured_output(CompositionSpec)
    except Exception as exc:
        log.exception("Failed to initialise ChatGoogleGenerativeAI: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM init failed: {exc}")

    chain = _COMPOSITION_PROMPT | llm

    try:
        result: CompositionSpec = chain.invoke({"prompt": req.prompt})
    except Exception as exc:
        log.exception("Composition generation failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    # Enforce fixed values regardless of what the model returned
    result.fps    = 30
    result.width  = 1920
    result.height = 1080
    result.theme  = "dark"

    elapsed = time.perf_counter() - t0
    log.info(
        "GenerateComposition done | scenes=%d  wall=%.2fs",
        len(result.scenes), elapsed,
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8001, log_level="info")
