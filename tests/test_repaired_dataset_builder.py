from pathlib import Path
import runpy
M = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "validate_and_build_repaired_dataset.py"))
repair_text, count_markers, digest = M["repair_text"], M["count_markers"], M["digest"]

def test_quotes_and_prefix_overlap():
    source = "She said, â€˜Help me!â€™ Then: â€œDonâ€™t go.â€"
    assert repair_text(source) == "She said, ‘Help me!’ Then: “Don’t go.”"
    assert count_markers(repair_text(source)) == 0

def test_allowlisted_sequences():
    source = "Ã© Ã¨ Ã¡ Ã¶ Ã¼ â€“ â€” â€¦ Â  ï»¿"
    fixed = repair_text(source)
    assert count_markers(fixed) == 0
    assert all(x not in fixed for x in ("Ã©", "â€", "ï»¿"))

def test_unknown_text_unchanged_and_idempotent():
    source = "café naïve — ordinary curly ‘quotes’"
    assert repair_text(source) == source
    assert repair_text(repair_text(source)) == source

def test_previous_malformed_artifact_is_detectable():
    assert "”˜" in "bad ”˜ quote"
    assert "”˜" not in repair_text("â€˜Helpâ€™")

def test_digest_is_order_sensitive():
    assert digest(["a","b"]) == digest(["a","b"])
    assert digest(["a","b"]) != digest(["b","a"])
