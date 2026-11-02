import collections

from meeseks.voices.assignment import assign_voices


def test_assignment_is_deterministic_balanced_and_unique(sentences, refs):
    p1 = assign_voices(sentences, refs, per_sentence=2, balance_by="native_language", seed=42)
    p2 = assign_voices(sentences, refs, per_sentence=2, balance_by="native_language", seed=42)
    assert [(s["id"], v.id) for s, v in p1] == [(s["id"], v.id) for s, v in p2]

    # Every sentence gets 2 distinct voices
    by_s = collections.defaultdict(list)
    for s, v in p1:
        by_s[s["id"]].append(v.id)
    assert all(len(set(vs)) == 2 for vs in by_s.values())

    # Check balance across native language groups
    langs = collections.Counter(v.native_language for _, v in p1)
    assert set(langs) == {"Marathi", "Bengali", "Tamil"}
    assert max(langs.values()) - min(langs.values()) <= 2


def test_assignment_balances_by_speaker(sentences, refs):
    pairs = assign_voices(sentences, refs, per_sentence=1, balance_by="speaker", seed=0)
    spk_counts = collections.Counter(v.speaker for _, v in pairs)
    assert max(spk_counts.values()) - min(spk_counts.values()) <= 1
