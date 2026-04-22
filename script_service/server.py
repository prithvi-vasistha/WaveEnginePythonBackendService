"""
Narration-script generation service.

POST /generate-script
    Body (JSON): project metadata + ai_config (provider/model/api_key) + narrative_goals
    Response: structured JSON narration script with segments and assembly instructions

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
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8001, log_level="info")
