import pytest
from cogitron.data.audit import audit_texts


def test_audit_counts_duplicates_empty_and_lengths():
    report = audit_texts(["a"*30, "b"*40, "a"*30, "", "short"], min_doc_chars=20)
    assert report["documents"] == 5
    assert report["unique_documents"] == 3
    assert report["duplicate_documents"] == 1
    assert report["empty_documents"] == 1
    assert report["status"] == "warn"
    assert report["document_characters"]["max"] == 40


def test_audit_blocks_single_unique_document():
    assert audit_texts(["same", "same"])["status"] == "fail"


def test_audit_blocks_two_unique_documents_for_three_way_split():
    report = audit_texts(["a" * 30, "b" * 30])

    assert report["status"] == "fail"
    assert report["minimum_unique_documents"] == 3


def test_audit_rejects_invalid_thresholds():
    with pytest.raises(ValueError):
        audit_texts(["x"], min_doc_chars=0)
    with pytest.raises(ValueError):
        audit_texts(["x"], max_duplicate_ratio=1.1)
