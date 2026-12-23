"""The 6-dimension pitch rubric."""

from __future__ import annotations

from statistics import mean

from pydantic import BaseModel, Field


class DimensionScore(BaseModel):
    score: float = Field(ge=0, le=10, description="0-10")
    feedback: str = Field(default="", description="One specific sentence that cites the speaker's words.")


class StructureChecklist(BaseModel):
    hook: bool = False
    problem: bool = False
    solution: bool = False
    market: bool = False
    traction: bool = False
    ask: bool = False


class Scorecard(BaseModel):
    """6-dimension pitch rubric. Filled in by the chat assistant."""

    clarity: DimensionScore
    structure: DimensionScore
    persuasion: DimensionScore
    delivery: DimensionScore
    confidence: DimensionScore
    relevance: DimensionScore
    checklist: StructureChecklist = Field(default_factory=StructureChecklist)

    @property
    def content(self) -> float:
        """Out of 100, from the marks for what was said; how it was said is measured, not judged."""
        return round(10 * mean(d.score for d in (self.clarity, self.structure, self.persuasion, self.relevance)), 1)
