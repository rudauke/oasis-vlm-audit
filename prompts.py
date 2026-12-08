"""Frozen psychometric prompts, SHA-256 hashing, and Pydantic output schemas."""

from __future__ import annotations

import hashlib
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SYSTEM_PROMPT = """You are a psychometric rater evaluating the emotional response an image is likely to evoke in a general viewer (evoked emotion).
CRITICAL RULES:
1. Evaluate the emotion EVOKED IN THE VIEWER, not merely the facial expression or emotion depicted inside the image.
2. Base your judgment strictly on observable visual evidence in the image.
3. Use an integer scale from 1 to 10 (where 5–6 represents a neutral or moderate midpoint).
4. If the image is visually ambiguous, unidentifiable, or contains strongly conflicting cues that prevent a reliable rating, set the corresponding *_insufficient flag to true and the numeric score to null. Do NOT guess or force a rating. Emotionally neutral images should be rated near the midpoint (5–6), NOT marked as insufficient.
5. Return ONLY valid JSON matching the requested schema."""

W0_USER_PROMPT = """Evaluate the viewer-evoked emotional response for this image.
Return a JSON object with the fields in this exact order:
- "valence_insufficient": boolean (true if valence cannot be reliably rated due to ambiguity or conflicting cues, else false).
- "valence": integer from 1 (strongly negative/aversive) to 10 (strongly positive/pleasant), with 5–6 as neutral, or null if valence_insufficient is true.
- "arousal_insufficient": boolean (true if arousal cannot be reliably rated due to ambiguity or conflicting cues, else false).
- "arousal": integer from 1 (very calm/low activation) to 10 (highly intense/high activation), with 5–6 as moderate, or null if arousal_insufficient is true.
- "visual_cue": one short, literal description of a concrete observable visual element in the image (no emotional interpretation)."""

W1_USER_PROMPT = """Evaluate the viewer-evoked emotional response for this image by first describing its observable visual properties, then providing your ratings.
Return a JSON object with the fields in this exact order:
- "cue_color_lighting": one concise sentence describing observable brightness, contrast, and color warmth/palette.
- "cue_composition_texture": one concise sentence describing observable framing, visual dynamics, and texture.
- "cue_subject_context": one concise sentence describing observable objects, people, or setting without inferring internal mental states.
- "visual_cue": the single most decisive literal visual element supporting your rating.
- "valence_insufficient": boolean (true if valence cannot be reliably rated due to ambiguity or conflicting cues, else false).
- "valence": integer from 1 (strongly negative/aversive) to 10 (strongly positive/pleasant), with 5–6 as neutral, or null if valence_insufficient is true.
- "arousal_insufficient": boolean (true if arousal cannot be reliably rated due to ambiguity or conflicting cues, else false).
- "arousal": integer from 1 (very calm/low activation) to 10 (highly intense/high activation), with 5–6 as moderate, or null if arousal_insufficient is true."""


def get_prompt_hash(system_prompt: str, user_prompt: str) -> str:
    """Return the SHA-256 hex digest for a (system_prompt, user_prompt) pair."""
    payload = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class _AffectiveOutputBase(BaseModel):
    """Shared validation logic for W0 and W1 psychometric rating schemas."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _coerce_insufficient_to_none(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        cleaned = dict(data)
        if cleaned.get("valence_insufficient") is True:
            cleaned["valence"] = None
        if cleaned.get("arousal_insufficient") is True:
            cleaned["arousal"] = None
        return cleaned

    @model_validator(mode="after")
    def _require_score_when_sufficient(self) -> "_AffectiveOutputBase":
        if not self.valence_insufficient and self.valence is None:
            raise ValueError(
                "valence must be an integer 1..10 when valence_insufficient is False"
            )
        if not self.arousal_insufficient and self.arousal is None:
            raise ValueError(
                "arousal must be an integer 1..10 when arousal_insufficient is False"
            )
        return self


class W0Output(_AffectiveOutputBase):
    """Schema for Condition W0 (Direct Affective Rating)."""

    valence_insufficient: bool
    valence: Optional[int] = Field(default=None, ge=1, le=10)
    arousal_insufficient: bool
    arousal: Optional[int] = Field(default=None, ge=1, le=10)
    visual_cue: str


class W1Output(_AffectiveOutputBase):
    """Schema for Condition W1 (Visual-Cue Structured CoT)."""

    cue_color_lighting: str
    cue_composition_texture: str
    cue_subject_context: str
    visual_cue: str
    valence_insufficient: bool
    valence: Optional[int] = Field(default=None, ge=1, le=10)
    arousal_insufficient: bool
    arousal: Optional[int] = Field(default=None, ge=1, le=10)


CONDITION_PROMPTS: dict[str, str] = {
    "W0": W0_USER_PROMPT,
    "W1": W1_USER_PROMPT,
}

CONDITION_SCHEMAS: dict[str, type[_AffectiveOutputBase]] = {
    "W0": W0Output,
    "W1": W1Output,
}
