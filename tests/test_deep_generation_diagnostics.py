from cogitron.deep_generation_diagnostics import ending_category, length_bucket

def test_ending_category():
    assert ending_category("A complete story.") == "terminal_punctuation"
    assert ending_category('She said "hello."') == "closing_quote"
    assert ending_category("And then they went") == "no_terminal_punctuation"
    assert ending_category("  ") == "empty"

def test_length_bucket_boundaries():
    assert length_bucket(127) == "under_128"
    assert length_bucket(128) == "128_to_255"
    assert length_bucket(255) == "128_to_255"
    assert length_bucket(256) == "256_to_511"
    assert length_bucket(512) == "512_plus"
