"""
Clarity: how sure the speech model was, plus key deck terms that were never said.

A proxy, not phoneme-level scoring: confidence drops on mumbled or rushed speech. The API
reports it per phrase, so single unclear words are not flagged.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


COMMON = {
    "because", "therefore", "everything", "something", "customers", "different", "important", "business",
    "today", "first", "second", "third", "problem", "solution", "market", "traction", "about", "their",
    "there", "these", "those", "which", "where", "while", "would", "could", "should", "every", "other",
    # French
    "aujourd'hui", "pourquoi", "comment", "problème", "marché", "clients", "entreprise", "entreprises",
    "différent", "importante", "premier", "deuxième", "troisième", "toujours", "maintenant",
    "beaucoup", "ensemble", "pendant", "notamment", "également", "seulement", "plusieurs", "quelques",
}


def key_terms(texts: Sequence[str], limit: int = 25) -> List[str]:
    """Distinctive terms from slide titles and bullets: names (capitalised mid-sentence) and
    long words. Sentence-initial capitals are ignored. Figures are left out on purpose:
    "$1.5M" on a slide is transcribed as "1.5 million", so it would always look missing."""
    terms: Dict[str, int] = {}
    for text in texts:
        for sentence in re.split(r"(?<=[.!?:])\s+|\n+", text or ""):
            tokens = re.findall(r"[^\W\d_][\w'-]+", sentence)
            for i, tok in enumerate(tokens):
                low = tok.lower()
                is_name = i > 0 and tok[0].isupper() and len(tok) >= 4
                is_long = len(tok) >= 9 and tok.isalpha()
                if (is_name or is_long) and low not in COMMON:
                    terms[low] = terms.get(low, 0) + 1
    return sorted(terms, key=lambda t: -terms[t])[:limit]


def clarity(words: Sequence[dict], deck_texts: Sequence[str] = ()) -> Dict[str, Any]:
    probs = [w.get("prob", 1.0) for w in words]
    said = {_norm(w["w"]) for w in words}
    # "Freight Pilot" said for "FreightPilot"
    said |= {_norm(a["w"]) + _norm(b["w"]) for a, b in zip(words, words[1:], strict=False)}
    return {
        "avg_confidence": round(sum(probs) / len(probs), 3) if probs else 0.0,
        "key_terms_missing": [t for t in key_terms(deck_texts) if t not in said],
    }
