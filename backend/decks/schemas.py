"""Shapes of slides and deck reviews, as sent by the browser and by chat assistants."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence

from pydantic import BaseModel, Field


class SlideCritique(BaseModel):
    slide_number: int = Field(description="1-based")
    density: Literal["ok", "too_dense", "too_sparse"]
    issues: List[str] = Field(default_factory=list, max_length=8)
    suggestion: str = Field(default="", max_length=1500)


class DeckCritique(BaseModel):
    overall: str = Field(max_length=3000, description="2-3 sentence assessment of the deck's story and design")
    missing_sections: List[str] = Field(default_factory=list, max_length=12, description="Pitch sections the deck lacks, e.g. 'ask'")
    slides: List[SlideCritique] = Field(default_factory=list, max_length=200)


class SlideIn(BaseModel):
    """A slide sent by the client (outline editor, PDF/PPTX import)."""

    title: str = Field(default="", max_length=300)
    bullets: List[str] = Field(default_factory=list, max_length=20)
    notes: str = Field(default="", max_length=6000, description="What the speaker says on this slide")
    text: str = Field(default="", max_length=8000)
    kind: Optional[str] = Field(default=None, max_length=24, description="hook, problem, solution, product, market, business_model, traction, competition, team, financials, ask or closing")
    time_budget_sec: Optional[int] = Field(default=None, ge=1, le=3600, description="Seconds to spend on this slide")


def density(slide: Dict[str, Any]) -> Dict[str, Any]:
    text = " ".join([slide.get("title") or "", *(slide.get("bullets") or []), slide.get("text") or ""])
    words, bullets = len(text.split()), len(slide.get("bullets") or [])
    return {"words": words, "bullets": bullets, "dense": words > 60 or bullets > 5}


def reviewed(critique: DeckCritique, slides: Sequence[Dict[str, Any]], source: str) -> Dict[str, Any]:
    """The stored review: comments on slides that exist, plus the measured text density."""
    numbers = {s["idx"] + 1 for s in slides}
    return {
        **critique.model_dump(),
        "slides": [c.model_dump() for c in critique.slides if c.slide_number in numbers],
        "density": [{"slide_number": s["idx"] + 1, **density(s)} for s in slides],
        "source": source,
    }
