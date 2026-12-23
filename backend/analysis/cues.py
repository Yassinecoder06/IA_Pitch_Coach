"""
Prescriptive coaching notes: "where and what", each backed by a measurement.

Cue ids are stable ("<kind>" or "<kind>@<slide>") so two attempts can be compared:
a cue present before and gone after is resolved, present in both is persisting.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

SEVERITY_ORDER = {"critical": 0, "warn": 1, "info": 2}
MAX_CUES = 14


def _cue(kind: str, severity: str, message: str, slide: Optional[int] = None, t: Optional[float] = None,
         evidence: Optional[str] = None, value: Any = None) -> Dict[str, Any]:
    return {
        "id": f"{kind}@{slide}" if slide is not None else kind,
        "kind": kind,
        "severity": severity,
        "slide_idx": slide,
        "t": t,
        "message": message,
        "evidence": evidence,
        "value": value,
    }


MESSAGES: Dict[str, Dict[str, str]] = {
    "en": {
        "slide": "slide {n}",
        "take": "this take",
        "pace_fast": "You rushed {slide} at {wpm:.0f} words a minute. Slow down to 130-160.",
        "pace_slow": "{Slide} dragged at {wpm:.0f} words a minute.",
        "pace_evidence": "{words} words in {secs:.0f}s",
        "time_over": "{Slide} took {secs:.0f}s instead of {budget:.0f}s.",
        "time_under": "{Slide} got only {secs:.0f}s of the {budget:.0f}s you planned: is it doing its job?",
        "filler_cluster": "{n} fillers on {slide}: pause silently instead.",
        "monotone": "Your pitch stayed within {st} semitones: vary your voice on key numbers.",
        "monotone_evidence": "pitch range {st} st",
        "upspeak": "{n} statements ended with a rising pitch, which sounds unsure. Land your sentences down.",
        "long_pause": "A {secs:.1f}s silence at {at:.0f}s: did you lose your thread?",
        "hesitation": "{n} mid-sentence hesitations. Rehearse the transitions until they flow.",
        "fillers": "{rate} fillers per minute ({top}).",
        "hedging": "{n} hedges ({examples}) weaken your claims. State them with evidence.",
        "passive": "{n} passive sentences: say who did what.",
        "jargon": "{n} jargon words: use plain English.",
        "weak_verb": "{n} weak verbs (get, make, do): pick stronger ones.",
        "missing_key_terms": "Key terms from your slides never came up: {terms}.",
    },
    "fr": {
        "slide": "la diapositive {n}",
        "take": "cette prise",
        "pace_fast": "Vous avez précipité {slide} à {wpm:.0f} mots/min. Ralentissez vers 130-160.",
        "pace_slow": "{Slide} a traîné à {wpm:.0f} mots/min.",
        "pace_evidence": "{words} mots en {secs:.0f} s",
        "time_over": "{Slide} a duré {secs:.0f} s pour un budget de {budget:.0f} s.",
        "time_under": "{Slide} n'a eu que {secs:.0f} s sur un budget de {budget:.0f} s : remplit-elle son rôle ?",
        "filler_cluster": "{n} mots parasites sur {slide} : marquez plutôt une pause silencieuse.",
        "monotone": "Votre voix est restée dans {st} demi-tons : variez l'intonation sur les chiffres clés.",
        "monotone_evidence": "amplitude de {st} demi-tons",
        "upspeak": "{n} affirmations finissaient sur une intonation montante, ce qui sonne hésitant. Faites descendre vos fins de phrase.",
        "long_pause": "Un silence de {secs:.1f} s à {at:.0f} s : avez-vous perdu le fil ?",
        "hesitation": "{n} hésitations en milieu de phrase. Répétez les transitions jusqu'à ce qu'elles soient fluides.",
        "fillers": "{rate} mots parasites par minute ({top}).",
        "hedging": "{n} formules prudentes ({examples}) affaiblissent vos affirmations. Appuyez-les sur des preuves.",
        "passive": "{n} phrases à la voix passive : dites qui fait quoi.",
        "jargon": "{n} mots de jargon : employez des mots simples.",
        "weak_verb": "{n} verbes faibles (faire, avoir, mettre) : choisissez des verbes plus forts.",
        "missing_key_terms": "Des termes clés de vos diapositives n'ont jamais été prononcés : {terms}.",
    },
}


def generate_cues(a: Dict[str, Any], lang: Optional[str] = "en") -> List[Dict[str, Any]]:
    """Coaching cues, worded in the language of the pitch ("en" or "fr")."""
    msgs = MESSAGES.get((lang or "en")[:2], MESSAGES["en"])
    cues: List[Dict[str, Any]] = []

    def say(key: str, idx: Optional[int] = None, **kw: Any) -> str:
        where = msgs["take"] if idx is None else msgs["slide"].format(n=idx + 1)
        return msgs[key].format(slide=where, Slide=where[:1].upper() + where[1:], **kw)

    for seg in a["segments"]:
        idx, st = None if a["free_talk"] else seg["slide_idx"], seg["stats"]
        evidence = say("pace_evidence", words=st["words"], secs=st["spoken"])
        if st["words"] >= 15 and st["wpm"] > 175:
            cues.append(_cue("pace_fast", "warn", say("pace_fast", idx, wpm=st["wpm"]), idx, seg["start"], evidence, st["wpm"]))
        elif st["words"] >= 15 and st["wpm"] < 110:
            cues.append(_cue("pace_slow", "info", say("pace_slow", idx, wpm=st["wpm"]), idx, seg["start"], evidence, st["wpm"]))
        budget = st.get("budget")
        if budget and st["duration"] > budget * 1.5:
            cues.append(_cue("time_over", "warn", say("time_over", idx, secs=st["duration"], budget=budget),
                             idx, seg["start"], None, st["duration"]))
        elif budget and st["duration"] < budget * 0.5 and st["duration"] > 0:
            cues.append(_cue("time_under", "info", say("time_under", idx, secs=st["duration"], budget=budget),
                             idx, seg["start"], None, st["duration"]))
        if st["fillers"] >= 3 and st["fillers"] / max(st["duration"] / 60, 1 / 60) > 6:
            cues.append(_cue("filler_cluster", "warn", say("filler_cluster", idx, n=st["fillers"]),
                             idx, seg["start"], None, st["fillers"]))

    pro, up = a["prosody"], a["upspeak"]
    if pro["monotone"]:
        cues.append(_cue("monotone", "critical", say("monotone", st=pro["range_st"]),
                         evidence=say("monotone_evidence", st=pro["range_st"]), value=pro["range_st"]))
    if up["rising"] >= 2 and up["share"] >= 0.3:
        first = up["items"][0]
        cues.append(_cue("upspeak", "warn", say("upspeak", n=up["rising"]), t=first["t"], value=up["share"]))

    pauses = a["pauses"]
    for p in [p for p in pauses["items"] if p["kind"] == "long"][:2]:
        cues.append(_cue("long_pause", "info", say("long_pause", secs=p["duration"], at=p["start"]),
                         t=p["start"], value=p["duration"]))
    minutes = max(a["duration"] / 60, 1 / 60)
    if pauses["hesitation"] / minutes > 4:
        cues.append(_cue("hesitation", "warn", say("hesitation", n=pauses["hesitation"]), value=pauses["hesitation"]))
    if a["fillers"]["per_minute"] > 6 and not any(c["kind"] == "filler_cluster" for c in cues):
        top = ", ".join(f'"{k}" x{v}' for k, v in sorted(a["fillers"]["by_word"].items(), key=lambda kv: -kv[1])[:3])
        cues.append(_cue("fillers", "warn", say("fillers", rate=a["fillers"]["per_minute"], top=top),
                         value=a["fillers"]["per_minute"]))

    lang_items = a["language"]["items"]
    hedges = [i for i in lang_items if i["kind"] in ("hedge", "apology")]
    if len(hedges) >= 3:
        examples = ", ".join(sorted({f'"{h["text"]}"' for h in hedges})[:3])
        cues.append(_cue("hedging", "warn", say("hedging", n=len(hedges), examples=examples),
                         t=hedges[0]["t"], value=len(hedges)))
    for kind, minimum in (("passive", 3), ("jargon", 2), ("weak_verb", 4)):
        found = [i for i in lang_items if i["kind"] == kind]
        if len(found) >= minimum:
            cues.append(_cue(kind, "info", say(kind, n=len(found)), t=found[0]["t"], value=len(found)))

    clar = a["clarity"]
    if clar["key_terms_missing"]:
        cues.append(_cue("missing_key_terms", "info", say("missing_key_terms", terms=", ".join(clar["key_terms_missing"][:4])),
                         value=len(clar["key_terms_missing"])))

    cues.sort(key=lambda c: (SEVERITY_ORDER[c["severity"]], c["t"] if c["t"] is not None else 1e9))
    return cues[:MAX_CUES]
