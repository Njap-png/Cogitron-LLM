from cogitron.data.ingest import deduplicate_texts, split_texts


def test_deduplicate_texts_removes_exact_and_whitespace_duplicates():
    texts = ["alpha  beta", "gamma", "alpha beta", "", "  "]

    unique, removed = deduplicate_texts(texts)

    assert unique == ["alpha  beta", "gamma"]
    assert removed == 3


def test_split_texts_is_deterministic_and_has_no_overlap():
    texts = [f"document {index}" for index in range(10)]

    train_a, val_a = split_texts(texts, 0.8, 17)
    train_b, val_b = split_texts(texts, 0.8, 17)

    assert train_a == train_b
    assert val_a == val_b
    assert train_a
    assert val_a
    assert set(train_a).isdisjoint(val_a)
    assert len(train_a) + len(val_a) == len(texts)


def test_split_texts_rejects_invalid_ratios_and_tiny_corpora():
    import pytest

    with pytest.raises(ValueError, match="train_ratio"):
        split_texts(["a", "b"], 1.0, 42)
    with pytest.raises(ValueError, match="At least two unique"):
        split_texts(["only one"], 0.8, 42)


def test_three_way_split_is_deterministic_disjoint_and_complete():
    from cogitron.data.ingest import split_texts_three_way
    docs = [f"doc {i}" for i in range(30)]
    a = split_texts_three_way(docs, 0.8, 0.1, 7)
    b = split_texts_three_way(docs, 0.8, 0.1, 7)
    assert a == b
    train, val, test = map(set, a)
    assert train and val and test
    assert train.isdisjoint(val) and train.isdisjoint(test) and val.isdisjoint(test)
    assert train | val | test == set(docs)


def test_three_way_split_rejects_invalid_ratios_and_small_corpora():
    import pytest
    from cogitron.data.ingest import split_texts_three_way
    with pytest.raises(ValueError, match="sum to less than 1"):
        split_texts_three_way(["a", "b", "c"], 0.9, 0.1, 1)
    with pytest.raises(ValueError, match="At least three"):
        split_texts_three_way(["a", "b"], 0.8, 0.1, 1)
