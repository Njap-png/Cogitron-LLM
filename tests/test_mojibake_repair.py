from pathlib import Path
import runpy

_MODULE = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "audit_mojibake_repair.py")
)
marker_count = _MODULE["marker_count"]
targeted_repair = _MODULE["targeted_repair"]


def test_repairs_known_quote_and_apostrophe_sequences():
    source = "Lucyâ€™s mother said, â€œDonâ€™t be scared.â€"
    assert targeted_repair(source) == "Lucy’s mother said, “Don’t be scared.”"
    assert marker_count(targeted_repair(source)) == 0


def test_repairs_opening_single_quotes_before_generic_quote_prefix():
    source = "She said, â€˜Help me!â€™"
    assert targeted_repair(source) == "She said, ‘Help me!’"
    assert marker_count(targeted_repair(source)) == 0


def test_repairs_dash_and_ellipsis_without_touching_other_text():
    source = "Waitâ€¦ this is true â€“ really!"
    assert targeted_repair(source) == "Wait… this is true – really!"


def test_unknown_text_is_preserved():
    source = "A normal story with café and naïve words."
    assert targeted_repair(source) == source


def test_repair_is_non_mutating_and_idempotent():
    source = "She couldnâ€™t speak â€œhelloâ€"
    fixed = targeted_repair(source)
    assert source == "She couldnâ€™t speak â€œhelloâ€"
    assert targeted_repair(fixed) == fixed
