"""
Pitch languages: English and French.
"""

from __future__ import annotations

from typing import Optional

SUPPORTED = ("en", "fr")


def normalise(code: Optional[str]) -> str:
    """Any language code ("fr-FR", "French"...) to "en" or "fr"; unsupported languages fall back to English."""
    short = (code or "en")[:2].lower()
    return short if short in SUPPORTED else "en"
