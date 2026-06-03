"""
Narration-script generation service.

POST /generate-script
    Body (JSON): project metadata + ai_config (provider/model/api_key) + narrative_goals
    Response: structured JSON narration script with segments and assembly instructions

POST /rewrite-shorter
    Body (JSON): original_script + target_duration_seconds + ai_config + keywords[]
    Response: { rewritten_script, word_count, max_word_count }
    CASE A: audio was too long — shrinks the script to fit under the target word count.

POST /rewrite-longer
    Body (JSON): original_script + target_duration_seconds + ai_config + keywords[]
    Response: { rewritten_script, word_count, max_word_count }
    CASE B: audio was too short — expands the script to meet the minimum word count.
    Rewrites an oversized script to fit under (target_duration * 2.5) words.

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


class RewriteLongerRequest(BaseModel):
    original_script: str = Field(..., description="The undersized script to expand")
    target_duration_seconds: float = Field(..., gt=0, description="Target duration in seconds")
    ai_config: AiConfig
    keywords: list[str] = Field(default_factory=list, description="Keywords to preserve")


class RewrittenScript(BaseModel):
    rewritten_script: str = Field(..., description="The rewritten script under the word count limit")
    word_count: int = Field(..., description="Actual word count of the rewritten script")
    max_word_count: int = Field(..., description="The word count limit that was enforced")


class RefineScriptRequest(BaseModel):
    original_script: str = Field(..., description="The current segment script to revise")
    user_instruction: str = Field(..., description="The user's editing instruction")
    target_duration_seconds: float = Field(..., gt=0, description="Target duration in seconds")
    ai_config: AiConfig
    keywords: list[str] = Field(default_factory=list, description="Keywords to preserve")


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _build_gemini_runnable(model_name: str, api_key: str, schema, temperature: float):
    """
    Direct Google Gemini integration using the google-genai SDK.
    Returns a LangChain RunnableLambda that accepts a ChatPromptValue and
    returns a parsed Pydantic instance of `schema`.
    """
    from google import genai as google_genai
    from google.genai import types as google_types
    from langchain_core.runnables import RunnableLambda
    from langchain_core.messages import SystemMessage, HumanMessage

    client = google_genai.Client(api_key=api_key)

    def _invoke(prompt_value):
        system_parts: list[str] = []
        human_parts: list[str] = []

        for msg in prompt_value.messages:
            if isinstance(msg, SystemMessage):
                system_parts.append(msg.content)
            elif isinstance(msg, HumanMessage):
                human_parts.append(msg.content)

        system_text = "\n\n".join(system_parts) if system_parts else None
        human_text  = "\n\n".join(human_parts)

        config = google_types.GenerateContentConfig(
            system_instruction=system_text,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )

        response = client.models.generate_content(
            model=model_name,
            contents=human_text,
            config=config,
        )

        return schema.model_validate_json(response.text)

    return RunnableLambda(_invoke)


def _build_llm(ai_config: AiConfig):
    """Return the appropriate LangChain chat model with structured output."""
    provider = ai_config.provider
    model = ai_config.model
    key = ai_config.api_key

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=model, api_key=key, temperature=0.7)
        return llm.with_structured_output(NarrationScript)
    elif provider == "claude":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=model, api_key=key, temperature=0.7)
        return llm.with_structured_output(NarrationScript)
    elif provider in ("gemini", "google"):
        return _build_gemini_runnable(model, key, NarrationScript, temperature=0.7)
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model=model, api_key=key, temperature=0.7)
        return llm.with_structured_output(NarrationScript)
    else:
        raise ValueError(f"Unknown provider: {provider}")


def _build_rewrite_llm(ai_config: AiConfig):
    """Same LLM routing, but structured output targets RewrittenScript — not NarrationScript."""
    provider = ai_config.provider
    model = ai_config.model
    key = ai_config.api_key

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=model, api_key=key, temperature=0.3)
        return llm.with_structured_output(RewrittenScript)
    elif provider == "claude":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(model=model, api_key=key, temperature=0.3)
        return llm.with_structured_output(RewrittenScript)
    elif provider in ("gemini", "google"):
        return _build_gemini_runnable(model, key, RewrittenScript, temperature=0.3)
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        llm = ChatMistralAI(model=model, api_key=key, temperature=0.3)
        return llm.with_structured_output(RewrittenScript)
    else:
        raise ValueError(f"Unknown provider: {provider}")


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
# Rewrite-longer prompt + endpoint  (CASE B: audio too short)
# ---------------------------------------------------------------------------

_REWRITE_LONGER_SYSTEM_PROMPT = """\
You are a professional script editor specializing in natural corporate narration.
Your only job is to expand a given script so it is longer and meets a minimum word count.

Rules:
- The rewritten script MUST meet or exceed the min_word_count. This is non-negotiable.
- Add words that feel natural and conversational — no padding, filler phrases, or repetition.
- Preserve the core business meaning and all listed keywords.
- Expand by adding context, light elaboration, or smooth transitions.
- Write in the same professional tone as the original.
- Return the exact word count of your rewritten script.
"""

_REWRITE_LONGER_HUMAN_PROMPT = """\
Target duration: {target_duration_seconds}s
Minimum word count: {min_word_count} words  (= {target_duration_seconds}s × 2.5 words/sec)
Keywords to preserve: {keywords}

Original script ({original_word_count} words — too short):
{original_script}

Expand it now so it naturally meets at least {min_word_count} words.
"""

_REWRITE_LONGER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _REWRITE_LONGER_SYSTEM_PROMPT),
    ("human", _REWRITE_LONGER_HUMAN_PROMPT),
])


@app.post("/rewrite-longer", response_model=RewrittenScript)
def rewrite_longer(req: RewriteLongerRequest):
    min_word_count = int(req.target_duration_seconds * 2.5)
    original_word_count = len(req.original_script.split())

    log.info(
        "RewriteLonger | provider=%s  original_words=%d  min_words=%d  target=%.1fs",
        req.ai_config.provider, original_word_count, min_word_count, req.target_duration_seconds,
    )

    if original_word_count >= min_word_count:
        # Already long enough — return as-is without calling the LLM
        log.info("RewriteLonger | script already meets minimum word count, skipping LLM call.")
        return RewrittenScript(
            rewritten_script=req.original_script,
            word_count=original_word_count,
            max_word_count=min_word_count,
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
            "min_word_count": min_word_count,
            "keywords": ", ".join(req.keywords) if req.keywords else "none specified",
            "original_word_count": original_word_count,
            "original_script": req.original_script,
        })
    except Exception as exc:
        log.exception("LLM rewrite-longer call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    elapsed = time.perf_counter() - t0
    log.info(
        "RewriteLonger done | words: %d → %d (target min %d)  wall=%.2fs",
        original_word_count, result.word_count, min_word_count, elapsed,
    )
    return result


# ---------------------------------------------------------------------------
# Refine-segment prompt + endpoint
# ---------------------------------------------------------------------------

_REFINE_SYSTEM_PROMPT = """\
You are an expert script editor. Your job is to revise a single narration segment
according to the user's specific instruction while strictly maintaining the timing constraints.

Rules:
- Follow the user's instruction faithfully — this is the primary directive.
- The revised script MUST fit within the approximate word count range for the target duration.
  Target word count: {min_words}–{max_words} words  (≈ duration × 2.0–2.5 words/sec)
- Preserve the professional narration tone and any listed keywords.
- Do NOT add unrelated content or change the fundamental message unless instructed.
- Return the exact word count of your revised script.
"""

_REFINE_HUMAN_PROMPT = """\
Target duration: {target_duration_seconds}s
Approximate word count range: {min_words}–{max_words} words
Keywords to preserve: {keywords}

User instruction:
{user_instruction}

Original script ({original_word_count} words):
{original_script}

Revise the script now according to the instruction.
"""

_REFINE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", _REFINE_SYSTEM_PROMPT),
    ("human", _REFINE_HUMAN_PROMPT),
])


@app.post("/refine-segment", response_model=RewrittenScript)
def refine_segment(req: RefineScriptRequest):
    min_words = int(req.target_duration_seconds * 2.0)
    max_words = int(req.target_duration_seconds * 2.5)
    original_word_count = len(req.original_script.split())

    log.info(
        "RefineSegment | provider=%s  instruction='%.60s'  target=%.1fs  words=%d→%d-%d",
        req.ai_config.provider, req.user_instruction,
        req.target_duration_seconds, original_word_count, min_words, max_words,
    )

    try:
        llm = _build_rewrite_llm(req.ai_config)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        log.exception("Failed to initialise LLM: %s", exc)
        raise HTTPException(status_code=500, detail=f"LLM init failed: {exc}")

    chain = _REFINE_PROMPT | llm

    t0 = time.perf_counter()
    try:
        result: RewrittenScript = chain.invoke({
            "target_duration_seconds": req.target_duration_seconds,
            "min_words": min_words,
            "max_words": max_words,
            "keywords": ", ".join(req.keywords) if req.keywords else "none specified",
            "user_instruction": req.user_instruction,
            "original_word_count": original_word_count,
            "original_script": req.original_script,
        })
    except Exception as exc:
        log.exception("LLM refine call failed: %s", exc)
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}")

    elapsed = time.perf_counter() - t0
    log.info(
        "RefineSegment done | words: %d → %d (range %d–%d)  wall=%.2fs",
        original_word_count, result.word_count, min_words, max_words, elapsed,
    )
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8001, log_level="info")
