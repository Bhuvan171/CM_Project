import numpy as np
from whosaid import guard as G, turns as T, align as A

P = dict(G.DEFAULT)
def ev(**k): return {**dict(vad_raw=1.0, vad_clean=1.0, heard=1.0, sim=90.0, loop=False, overlap=0.0, act_margin=1.0, margin=.5, score=-9.0), **k}
def w(t, s=0, spk="S0"): return [dict(w=x, raw=x, start=s + i * .3, end=s + i * .3 + .25, score=-1, seg=0, speaker=spk) for i, x in enumerate(t.split())]


def test_truth_table():
    c = lambda f, t="x", k=frozenset(): G.content_decision(f, t, P, k)[0]
    assert c(ev()) == "keep"
    assert c(ev(vad_raw=0, heard=0, sim=0)) == "remove"
    assert c(ev(heard=0, sim=0)) == "unsure_content"                    # voice only: never deleted on its own
    assert c(ev(vad_raw=0)) == "unsure_content"                         # second listener only
    assert c(ev(heard=0, sim=0, loop=True)) == "remove"
    assert c(ev(heard=0, sim=0), "thank you", {"thank you"}) == "remove"
    assert c(ev(heard=0, sim=0, score=-1.0)) == "keep"                  # silent second listener, but the phrase fits the audio
    assert c(ev(), "thank you", {"thank you"}) == "keep"                # a listed phrase that was heard stays


def test_owner_rules():
    assert G.owner_decision(ev(), P) is None
    assert G.owner_decision(ev(overlap=.9), P) and G.owner_decision(ev(margin=0), P) and G.owner_decision(ev(act_margin=0), P)
    assert G.owner_decision(ev(margin=None), P) is None


def test_everything_removed_is_logged():
    a, b = w("no allergy"), w("thank you", 10)
    e = [(a, "no allergy", 0, 1, ev()), (b, "thank you", 10, 11, ev(vad_raw=0, heard=0, sim=0))]
    words, log = G.apply(e, P); assert [x["w"] for x in words] == ["no", "allergy"]
    assert len(log) == 1 and log[0]["action"] == "remove" and log[0]["text"] == "thank you"


def test_loop_and_phrases():
    assert G.is_loop("a b a b a b a b".split()) and not G.is_loop("no no no".split())
    assert len(G.phrases(w("a b") + w("c", 5))) == 2


def test_turns_respect_limits():
    p = np.zeros((1000, 4)); p[:800, 0] = .9; p[400, 0] = .6; p[790:900, 1] = .9
    t = T.turns(p); assert max(x["end"] - x["start"] for x in t) <= T.MAXLEN + 1e-6 and {x["speaker"] for x in t} == {"S0", "S1"}
    assert T.owner_at(p, t, 75, 76) == "S1"      # silence: credited to the nearest speaker


def test_align_places_words_in_order():
    ch = ["", "a", "b"]; lp = np.full((100, 3), -8.0, np.float32); lp[:, 0] = -.01; lp[20, 1] = lp[70, 2] = 0; lp[20, 0] = lp[70, 0] = -8
    r = A.align("a b", lp, ch, 0, 2, "xx"); assert abs(r[0]["start"] - .4) < .05 and abs(r[1]["start"] - 1.4) < .05
    assert [x["w"] for x in A.greedy(lp, ch)] == ["ab"]
