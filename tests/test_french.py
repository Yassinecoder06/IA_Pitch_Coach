"""French pitches: language choice per account, French fillers, word-choice checks and cues."""

from backend.analysis.report import analyse_take
from tests.conftest import upload, voiced, wait_for_report, wav, words_from

FRENCH = (
    "Euh, bonjour. Du coup, je pense que notre produit est un peu cher, mais il est utilisé par 40 magasins. "
    "En fait, on économise 30 % sur chaque livraison, voilà. Je crois que le marché est énorme. "
    "Peut-être que nous allons lever un million."
)


def test_french_take_counts_french_fillers_and_words_cues_in_french():
    words = words_from(FRENCH)
    a = analyse_take(words, None, words[-1]["end"] + 0.5, [{"index": 0, "t": 0.0}], [], None, "fr")
    assert a["lang"] == "fr"
    assert {"euh", "du coup", "en fait", "voilà"} <= set(a["fillers"]["by_word"])
    kinds = {i["kind"] for i in a["language"]["items"]}
    assert {"hedge", "passive"} <= kinds
    hedging = next(c for c in a["cues"] if c["kind"] == "hedging")
    assert "formules prudentes" in hedging["message"]

    # The same words analysed as English find none of the French fillers.
    en = analyse_take(words, None, words[-1]["end"] + 0.5, [{"index": 0, "t": 0.0}], [], None, "en")
    assert not {"euh", "du coup", "en fait"} & set(en["fillers"]["by_word"])


def test_account_language_is_used_unless_the_take_says_otherwise(signed_in, heard):
    c = signed_in
    assert c.patch("/api/auth/me", json={"language": "fr"}).json()["account"]["language"] == "fr"
    assert c.patch("/api/auth/me", json={"language": "de"}).status_code == 422
    heard.update(text="Euh, du coup, on a levé un million.", language="fr")
    report = wait_for_report(c, upload(c, wav(voiced(3))).json()["id"])
    assert report["language"] == "fr" and [f["filler"] for f in report["analysis"]["fillers"]["items"]] == ["euh", "du coup"]
    wait_for_report(c, upload(c, wav(voiced(3)), language="auto").json()["id"])
    assert heard["asked"] == ["fr", "auto"]
