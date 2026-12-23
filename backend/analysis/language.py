"""
Word-choice coaching: hedging, vague words, apologies, jargon, passive voice,
weak verbs and repeated words, in English or French. Lexicon in shared/language.json.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

_ALL = json.loads((Path(__file__).resolve().parents[2] / "shared" / "language.json").read_text(encoding="utf-8"))


def _prepare(raw: Dict[str, Any]) -> Dict[str, Any]:
    passive = raw["passive"]
    return {
        **raw,
        "risk": sorted(raw["risk"], key=lambda e: -len(e["tokens"])),  # longest patterns first
        "weak_not_after": set(raw.get("weak_verb_not_after", [])),
        "stop": set(raw["stopwords"]),
        "be": set(passive["be"]),
        "be_with_aux": set(passive.get("be_with_aux", [])),  # only passive before the auxiliary: "a été conçu"
        "aux_skip": set(passive["aux_skip"]),
        "participles": set(passive["participles"]),
        "exceptions": set(passive["exceptions"]),
        "suffixes": tuple(passive["participle_suffixes"]),
    }


LEXICONS = {lang: _prepare(raw) for lang, raw in _ALL.items() if not lang.startswith("_")}


def lexicon(lang: str | None) -> Dict[str, Any]:
    return LEXICONS.get((lang or "en")[:2].lower(), LEXICONS["en"])


def _norm(word: str) -> str:
    return re.sub(r"^[^\w']+|[^\w']+$", "", word.lower().replace("’", "'"))


def analyse_language(words: Sequence[dict], lang: str | None = "en") -> Dict[str, Any]:
    lex = lexicon(lang)
    tpl = lex["templates"]
    tokens = [_norm(w["w"]) for w in words]
    items: List[Dict[str, Any]] = []
    taken = set()

    for entry in lex["risk"]:
        pat = entry["tokens"]
        n = len(pat)
        for i in range(len(tokens) - n + 1):
            if tokens[i:i + n] == pat and not taken.intersection(range(i, i + n)):
                taken.update(range(i, i + n))
                items.append({
                    "kind": entry["category"], "text": " ".join(pat), "word_index": i,
                    "t": words[i]["start"], "tip": entry["tip"],
                })

    passive = lex["passive"]
    passive_end = -1  # "has been built" is one passive, not two
    for i, tok in enumerate(tokens):
        if tok in lex["plain"]:
            items.append({"kind": "jargon", "text": tok, "word_index": i, "t": words[i]["start"],
                          "tip": tpl["jargon"].format(plain=lex["plain"][tok])})
        if tok in lex["weak_verbs"] and i + 1 < len(tokens) and i not in taken and (i == 0 or tokens[i - 1] not in lex["weak_not_after"]):
            items.append({"kind": "weak_verb", "text": tok, "word_index": i, "t": words[i]["start"],
                          "tip": tpl["weak_verb"].format(alt=lex["weak_verbs"][tok])})
        # Passive voice: be-verb (+ optional auxiliary/adverb) + past participle,
        # e.g. "was created", "are being used", "a été conçu", "est utilisée".
        with_aux = tok in lex["be_with_aux"] and i + 1 < len(tokens) and tokens[i + 1] in lex["aux_skip"]
        if (tok in lex["be"] or with_aux) and i > passive_end:
            j = i + 1
            if j < len(tokens) and tokens[j] in lex["aux_skip"]:
                j += 1
            if j < len(tokens) and tokens[j].endswith(passive["adverb_suffix"]):
                j += 1
            if j < len(tokens) and len(tokens[j]) >= passive["min_len"] and tokens[j] not in lex["exceptions"] \
                    and (tokens[j].endswith(lex["suffixes"]) or tokens[j] in lex["participles"]):
                items.append({"kind": "passive", "text": " ".join(tokens[i:j + 1]), "word_index": i,
                              "t": words[i]["start"], "tip": tpl["passive"]})
                passive_end = j

    # Repetition: a content word used 4+ times within any 60-word stretch.
    repeated: Dict[str, int] = {}
    for start in range(0, max(1, len(tokens) - 59), 20):
        window = Counter(t for t in tokens[start:start + 60] if t and t not in lex["stop"] and len(t) > 3)
        for word, c in window.items():
            if c >= 4:
                repeated[word] = max(repeated.get(word, 0), c)
    for word, c in repeated.items():
        first = tokens.index(word)
        items.append({"kind": "repetition", "text": word, "word_index": first, "t": words[first]["start"],
                      "tip": tpl["repetition"].format(word=word, count=c)})

    items.sort(key=lambda x: x["t"])
    counts = Counter(i["kind"] for i in items)
    minutes = max((words[-1]["end"] - words[0]["start"]) / 60, 1 / 60) if words else 1
    return {
        "counts": dict(counts),
        "hedges_per_minute": round((counts["hedge"] + counts["apology"]) / minutes, 1),
        "items": items,
    }
