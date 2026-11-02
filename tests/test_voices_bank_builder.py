from meeseks.voices.bank_builder import is_valid_lahaja_clip, select_diverse_speakers


def test_is_valid_lahaja_clip_criteria():
    good_row = {
        "scenario": "extempore",
        "duration": 6.5,
        "verbatim": "[noise] लोग अक्सर वहाँ जाते हैं। [/noise]",
        "text": "लोग अक्सर वहाँ जाते हैं।",
    }
    ok, res = is_valid_lahaja_clip(good_row)
    assert ok
    assert res == "लोग अक्सर वहाँ जाते हैं।"

    # Read/scripted speech rejected
    bad_scenario = dict(good_row, scenario="read")
    assert not is_valid_lahaja_clip(bad_scenario)[0]

    # Too short / long rejected
    assert not is_valid_lahaja_clip(dict(good_row, duration=4.2))[0]
    assert not is_valid_lahaja_clip(dict(good_row, duration=11.0))[0]

    # Latin letters or digits rejected
    assert not is_valid_lahaja_clip(dict(good_row, verbatim="मैंने 5 लाख जमा किए।", text="मैंने 5 लाख जमा किए।"))[0]
    assert not is_valid_lahaja_clip(dict(good_row, verbatim="meeting शुरू हो गई।", text="meeting शुरू हो गई।"))[0]


def test_select_diverse_speakers_balances_gender_and_state():
    candidates = {}
    # Create 4 speakers across (Male/Delhi) and (Female/Assam)
    for i in range(1, 5):
        spk_id = f"lah_{i:03d}"
        gender = "Male" if i % 2 == 0 else "Female"
        state = "Delhi" if i % 2 == 0 else "Assam"
        candidates[spk_id] = [
            {
                "sp_id": spk_id,
                "gender": gender,
                "native_state": state,
                "cleaned_text": f"पाठ {spk_id} एक।",
            },
            {
                "sp_id": spk_id,
                "gender": gender,
                "native_state": state,
                "cleaned_text": f"पाठ {spk_id} दो।",
            },
        ]

    selected = select_diverse_speakers(candidates, num_speakers=2, clips_per_speaker=1)
    assert len(selected) == 2
    # Ensure one from each demographic group was chosen round-robin
    genders = {s["gender"] for s in selected}
    assert "Male" in genders
    assert "Female" in genders
