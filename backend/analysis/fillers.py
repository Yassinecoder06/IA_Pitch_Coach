"""
Context-aware filler detection.

Rules (English and French) live in shared/fillers.json and are mirrored by web/src/lib/fillers.ts;
both implementations are tested against shared/filler_cases.json.

Unlike a plain word list, ambiguous words only count in filler position:
"like" in "it was, like, huge" but not "I'd like to"; "so" in "So, uh," but
not "So we raised"; "right" as a tag question ("..., right?") only.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

RULES_PATH = Path(__file__).resolve().parents[2] / "shared" / "fillers.json"
_ALL_RULES = json.loads(RULES_PATH.read_text(encoding="utf-8"))
LANGUAGES = tuple(k for k in _ALL_RULES if not k.startswith("_"))


@dataclass(frozen=True)
class Rules:
    always: frozenset
    discourse: frozenset
    phrases: Tuple[Tuple[str, ...], ...]
    phrase_rules: Dict[str, dict]
    contextual: Dict[str, Tuple[frozenset, frozenset]]  # word -> (filler_after, not_after)
    tags: Dict[str, Tuple[frozenset, frozenset]]  # word -> (punct, not_after)
    sentence_markers: frozenset


def _compile(raw: dict) -> Rules:
    return Rules(
        always=frozenset(raw["always"]),
        discourse=frozenset(raw["discourse"]),
        phrases=tuple(tuple(p) for p in raw["phrases"]),
        phrase_rules=raw.get("phrase_rules", {}),
        contextual={w: (frozenset(r["filler_after"]), frozenset(r["not_after"])) for w, r in raw.get("contextual", {}).items()},
        tags={w: (frozenset(r["punct"]), frozenset(r.get("not_after", []))) for w, r in raw.get("tags", {}).items()},
        sentence_markers=frozenset(raw["sentence_markers"]),
    )


RULES: Dict[str, Rules] = {lang: _compile(_ALL_RULES[lang]) for lang in LANGUAGES}


def rules_for(lang: Optional[str]) -> Rules:
    """Rules for a language code ("en", "fr", "fr-FR"...); unknown languages use English."""
    return RULES.get((lang or "en")[:2].lower(), RULES["en"])


_TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?")


@dataclass
class Token:
    text: str  # lowercase, curly apostrophes normalised
    start: int  # char offsets in the source text
    end: int
    comma_before: bool
    punct_after: str  # "," "." "?" "!" or ""
    sentence_start: bool


@dataclass
class FillerMatch:
    filler: str
    start: int  # char offsets of the matched span
    end: int


def tokenize(text: str) -> List[Token]:
    tokens: List[Token] = []
    prev_end = 0
    for m in _TOKEN_RE.finditer(text):
        between = text[prev_end:m.start()]
        after = text[m.end():m.end() + 1]
        sentence_start = not tokens or bool(re.search(r"[.!?]", between))
        tokens.append(Token(
            text=m.group(0).lower().replace("’", "'"),
            start=m.start(),
            end=m.end(),
            comma_before="," in between or ";" in between,
            punct_after=after if after in ",.?!;" else "",
            sentence_start=sentence_start,
        ))
        prev_end = m.end()
    return tokens


def _is_plain_filler(tok: Optional[Token], rules: Rules) -> bool:
    return tok is not None and (tok.text in rules.always or tok.text in rules.discourse)


def find_fillers(text: str, lang: Optional[str] = "en") -> List[FillerMatch]:
    rules = rules_for(lang)
    tokens = tokenize(text)
    matches: List[FillerMatch] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        prev = tokens[i - 1] if i > 0 else None
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None

        phrase = _match_phrase(tokens, i, rules)
        if phrase and _phrase_is_filler(tokens, i, phrase, rules):
            n = len(phrase)
            matches.append(FillerMatch(" ".join(phrase), tok.start, tokens[i + n - 1].end))
            i += n
            continue

        w = tok.text
        if w in rules.always or w in rules.discourse:
            matches.append(FillerMatch(w, tok.start, tok.end))
        elif w in rules.contextual and _contextual_is_filler(tok, prev, *rules.contextual[w]):
            matches.append(FillerMatch(w, tok.start, tok.end))
        elif w in rules.tags and _tag_is_filler(tok, prev, nxt, *rules.tags[w]):
            matches.append(FillerMatch(w, tok.start, tok.end))
        elif w in rules.sentence_markers and _marker_is_filler(tok, prev, nxt, rules):
            matches.append(FillerMatch(w, tok.start, tok.end))
        i += 1
    return matches


def _match_phrase(tokens: Sequence[Token], i: int, rules: Rules) -> Optional[Tuple[str, ...]]:
    for phrase in rules.phrases:
        n = len(phrase)
        if i + n <= len(tokens) and tuple(t.text for t in tokens[i:i + n]) == phrase:
            # Punctuation inside the phrase breaks it ("you. Know") except after the last word.
            if all(not t.punct_after for t in tokens[i:i + n - 1]):
                return phrase
    return None


def _phrase_is_filler(tokens: Sequence[Token], i: int, phrase: Tuple[str, ...], rules: Rules) -> bool:
    rule = rules.phrase_rules.get(" ".join(phrase), {})
    first, last = tokens[i], tokens[i + len(phrase) - 1]
    following = tokens[i + len(phrase)] if i + len(phrase) < len(tokens) else None
    set_off = first.comma_before or bool(last.punct_after)
    if rule.get("needs_punct") and not set_off:
        return False
    # "you know what users want" is a real question, not a filler.
    return not (following is not None and following.text in rule.get("not_before", ()) and not last.punct_after)


def _contextual_is_filler(tok: Token, prev: Optional[Token], filler_after: frozenset, not_after: frozenset) -> bool:
    if prev is not None and prev.text in not_after:
        return False
    if tok.comma_before or tok.punct_after == ",":
        return True
    return prev is not None and prev.text in filler_after


def _tag_is_filler(tok: Token, prev: Optional[Token], nxt: Optional[Token], punct: frozenset, not_after: frozenset) -> bool:
    if prev is not None and prev.text in not_after:
        return False
    closes_sentence = tok.punct_after in punct and (nxt is None or nxt.sentence_start)
    return closes_sentence or (tok.comma_before and tok.punct_after == ",")


def _marker_is_filler(tok: Token, prev: Optional[Token], nxt: Optional[Token], rules: Rules) -> bool:
    at_clause_start = tok.sentence_start or _is_plain_filler(prev, rules)
    return at_clause_start and (tok.punct_after == "," or _is_plain_filler(nxt, rules))


def count_fillers(text: str, lang: Optional[str] = "en") -> Dict[str, int]:
    return dict(Counter(m.filler for m in find_fillers(text, lang)))


def find_fillers_in_words(words: Sequence[dict], lang: Optional[str] = "en") -> List[dict]:
    """Fillers with timestamps, for Whisper word lists [{"w", "start", "end"}, ...]."""
    pieces, owner, offset = [], [], 0
    for idx, word in enumerate(words):
        text = word["w"]
        pieces.append(text)
        owner.extend([idx] * (len(text) + 1))  # +1 for the joining space
        offset += len(text) + 1
    joined = " ".join(pieces)
    out = []
    for m in find_fillers(joined, lang):
        first, last = owner[m.start], owner[max(m.start, m.end - 1)]
        out.append({
            "filler": m.filler,
            "start": words[first]["start"],
            "end": words[last]["end"],
            "word_index": first,
        })
    return out
