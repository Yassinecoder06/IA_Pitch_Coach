"""The coach's feedback on a take. The chat assistant writes it; anything it cites must be real."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from backend.coaching.rubric import Scorecard


class Priority(BaseModel):
    title: str = Field(max_length=200, description="Short imperative, e.g. 'Lead with the 30% cost saving'")
    detail: str = Field(max_length=1500, description="What to change and how, in 1-3 sentences")
    evidence: List[str] = Field(default_factory=list, max_length=6, description="Note ids from get_pitch, or exact short quotes from the transcript")


class SlideFeedback(BaseModel):
    slide_number: int = Field(description="1-based slide number, as shown in get_pitch")
    feedback: str = Field(max_length=1500)
    suggested_line: Optional[str] = Field(default=None, max_length=600, description="A stronger line the speaker could say on this slide")


class Rewrite(BaseModel):
    original: str = Field(max_length=2000, description="The weakest passage, quoted exactly from the transcript")
    improved: str = Field(max_length=2000)


class Feedback(BaseModel):
    scorecard: Scorecard
    summary: str = Field(max_length=2000, description="2-3 sentence verdict a coach would give")
    strengths: List[str] = Field(default_factory=list, max_length=8)
    priorities: List[Priority] = Field(default_factory=list, max_length=5, description="The 3 most useful fixes, most important first")
    slide_feedback: List[SlideFeedback] = Field(default_factory=list, max_length=60)
    rewrite: Optional[Rewrite] = None


def verified(feedback: Feedback, rehearsal: Dict[str, Any]) -> Dict[str, Any]:
    """Drops citations that are neither real note ids nor words actually said."""
    cue_ids = {c["id"] for c in rehearsal["cues"]}

    def norm(s: str) -> str:
        return " ".join(s.lower().strip().strip("\"'“”«» ").split())

    spoken = norm(rehearsal["transcript"] or "")
    out = feedback.model_dump()
    for p in out["priorities"]:
        p["evidence"] = [e for e in p["evidence"] if e in cue_ids or (len(norm(e)) >= 3 and norm(e) in spoken)]
    if out["rewrite"] and norm(out["rewrite"]["original"]) not in spoken:
        out["rewrite"] = None
    slides = {s["slide_idx"] for s in rehearsal["segments"]}
    out["slide_feedback"] = [
        {"slide_idx": f["slide_number"] - 1, "feedback": f["feedback"], "suggested_line": f["suggested_line"]}
        for f in out["slide_feedback"] if f["slide_number"] - 1 in slides
    ]
    return out
