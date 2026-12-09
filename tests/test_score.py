from whosaid.score import score_recording, rates
from whosaid import normalize as N

REF = [dict(speaker="D", start=0, end=3, words="any allergy to medicines"),
       dict(speaker="P", start=3.2, end=6, words="that tablet gave me rash"),
       dict(speaker="R", start=6.2, end=7.2, words="no none"),
       dict(speaker="D", start=25, end=27, words="take this twice daily")]


def ren(m, segs): return [{**s, "speaker": m[s["speaker"]]} for s in segs]


def test_perfect_is_zero():
    c = score_recording(REF, ren(dict(D="s0", P="s1", R="s2"), REF), 30)
    assert c["tcp"] == c["di"] == c["wrong"] == c["invented"] == c["misheard"] == c["missed"] == 0
    assert c["right"] == c["n"] == 15


def test_planted_swap_is_counted_exactly():
    h = ren(dict(D="s0", P="s1", R="s1"), REF)          # relative's 2 words filed under the patient
    c = score_recording(REF, h, 30)
    assert c["wrong"] == 2 and c["invented"] == 0 and c["misheard"] == 0 and c["missed"] == 0
    assert c["tcp"] == 4 and c["di"] == 0                # 2 insertions + 2 deletions, all due to labels


def test_planted_invention_is_counted_exactly():
    h = ren(dict(D="s0", P="s1", R="s2"), REF) + [dict(speaker="s1", start=14, end=16, words="thank you so much")]
    c = score_recording(REF, h, 30)
    assert c["invented"] == 4 and c["wrong"] == 0 and c["right"] == 15
    assert c["ins"] == 4


def test_mishearing_is_not_invention():
    h = ren(dict(D="s0", P="s1", R="s2"), REF); h[1] = {**h[1], "words": "that tablet gave me crash"}
    c = score_recording(REF, h, 30)
    assert c["misheard"] == 1 and c["invented"] == 0 and c["missed"] == 1


def test_unsure_is_tracked_not_hidden():
    h = ren(dict(D="s0", P="s1", R="s1"), REF); h[2]["status"] = "unsure_owner"
    c = score_recording(REF, h, 30); r = rates(c)
    assert c["wrong"] == 2 and r["wrong_conf_pct"] == 0 and r["unsure_pct"] > 0


def test_no_speech_reference():
    c = score_recording([], [dict(speaker="s0", start=1, end=2, words="thank you")], 10)
    assert c["invented"] == 2 and c["sil"] == 10
    assert score_recording([], [], 10)["invented"] == 0
    assert score_recording(REF, [], 30)["missed"] == 15


def test_normalize():
    assert N.normalize("ಹಾ ಹಿಯರ್(hear). ಎಂಟು(8) <noise>", "xx") == "ಹಾ ಹಿಯರ್ ಎಂಟು"
    assert N.normalize("हाँ, ज़्यादा १२।", "xx") == N.normalize("हां ज्यादा 12", "xx")
    assert N.harvest(["ಹಿಯರ್(hear) ಎಂಟು(8)"]) == {"hear": "ಹಿಯರ್", "8": "ಎಂಟು"}
