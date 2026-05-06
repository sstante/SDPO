"""Tests for debate completion cleanup (turn-marker echoes / multi-turn leakage)."""

from verl.interactions.textarena_self_play import sanitize_debate_player_action


def test_strip_duplicate_turn_header_prefix():
    raw = "**Turn 1 (Player 0):**  Capitalism is fine."
    assert sanitize_debate_player_action(raw, player_id=0) == "Capitalism is fine."


def test_strip_bracket_player_then_turn():
    raw = "[Player 1] **Turn 2 (Player 1):**  Hello."
    assert sanitize_debate_player_action(raw, player_id=1) == "Hello."


def test_truncates_second_turn_block_same_player():
    raw = (
        "**Turn 1 (Player 0):** First speech.\n\n"
        "**Turn 2 (Player 0):**  Second speech should be dropped."
    )
    out = sanitize_debate_player_action(raw, player_id=0)
    assert out == "First speech."


def test_truncates_turn_without_markdown():
    raw = "Opening.\n\nTurn 3 (Player 1): More."
    assert sanitize_debate_player_action(raw, player_id=1) == "Opening."


def test_strip_player_header_prefix_variants():
    raw = "**Player 0 (Negative):**  Main claim."
    assert sanitize_debate_player_action(raw, player_id=0) == "Main claim."
    raw2 = "[Player 1 (Affirmative):]  Response."
    assert sanitize_debate_player_action(raw2, player_id=1) == "Response."


def test_truncates_second_player_block():
    raw = (
        "**Player 0 (Negative):** First point.\n\n"
        "[Player 1 (Affirmative):] Should be dropped from same completion."
    )
    assert sanitize_debate_player_action(raw, player_id=0) == "First point."


def test_strips_plain_player_prefix_for_same_player():
    raw = "[Player 0] Main claim without extra header."
    assert sanitize_debate_player_action(raw, player_id=0) == "Main claim without extra header."


def test_preserves_plain_player_prefix_for_other_player():
    raw = "[Player 1] Main claim without extra header."
    assert sanitize_debate_player_action(raw, player_id=0) == raw
