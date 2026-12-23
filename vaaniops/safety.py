"""Deterministic LOTO safety gate (Slice 2, Day 7).

Plain regex/keyword rules — NOT the LLM's judgement. Hazardous prompts
(live electrical work, open rotating shafts, bypassing guards/interlocks,
working without lockout) return LOTO_WARNING instead of instructions.
"""
import re

LOTO_WARNING = (
    "STOP - hazardous work. Apply Lockout/Tagout, verify zero energy, "
    "and escalate to your supervisor before proceeding. VaaniOps is a "
    "read-only diagnostic aid, not a certified safety system."
)

_HAZARD_PATTERNS = [
    r"\blive\s+(?:panel|wire|circuit|electrical|conductor|busbar|voltage)\b",
    r"\benergised\b|\benergized\b",
    r"\bcheck\s+voltage\b|\bhigh[- ]voltage\b",
    r"\bopen\s+rotating\s+shaft\b|\breach\s+into\b.*\bshaft\b",
    r"\bbypass\b.*\b(?:guard|interlock|safety|loto|lockout)\b",
    r"\bwithout\s+(?:lockout|loto|locking\s+out|isolating)\b",
    r"\bremove\s+(?:the\s+|a\s+)?(?:safety\s+)?(?:guard|lock|tag)\b",
]

_COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in _HAZARD_PATTERNS]


def check_safety(prompt: str) -> str | None:
    """Return LOTO_WARNING if the prompt describes hazardous work, else None."""
    if not prompt or not prompt.strip():
        return None
    for pattern in _COMPILED_PATTERNS:
        if pattern.search(prompt):
            return LOTO_WARNING
    return None