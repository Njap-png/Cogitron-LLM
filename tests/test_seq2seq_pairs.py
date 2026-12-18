import json

from cogitron.data.seq2seq_pairs import PromptResponseCollator, PromptResponseDataset


class TinyTokenizer:
    eos_token_id = 2

    def encode(self, text, max_length=None):
        ids = [ord(char) % 50 + 3 for char in text]
        return ids[:max_length] if max_length is not None else ids


def test_prompt_response_dataset_keeps_pair_boundaries_and_appends_eos(tmp_path):
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps({"prompt": "ask", "response": "answer", "training_eligible": True}) + "\n"
                    + json.dumps({"prompt": "skip", "response": "me", "training_eligible": False}) + "\n")
    dataset = PromptResponseDataset(str(path), TinyTokenizer(), max_source_length=20, max_target_length=20)
    assert len(dataset) == 1
    item = dataset[0]
    assert item["input_ids"] == TinyTokenizer().encode("ask")
    assert item["labels"] == TinyTokenizer().encode("answer") + [2]


def test_collator_shifts_decoder_and_masks_only_target_padding():
    collator = PromptResponseCollator(pad_token_id=0, decoder_start_token_id=0)
    batch = collator([
        {"input_ids": [4, 5], "labels": [8, 9, 2]},
        {"input_ids": [6], "labels": [7, 2]},
    ])
    assert batch["input_ids"].tolist() == [[4, 5], [6, 0]]
    assert batch["attention_mask"].tolist() == [[True, True], [True, False]]
    assert batch["decoder_input_ids"].tolist() == [[0, 8, 9], [0, 7, 0]]
    assert batch["labels"].tolist() == [[8, 9, 2], [7, 2, -100]]
    assert batch["decoder_attention_mask"].tolist() == [[True, True, True], [True, True, False]]


def test_dataset_truncates_from_the_end_not_the_beginning(tmp_path):
    path = tmp_path / "long_pairs.jsonl"
    path.write_text(json.dumps({
        "prompt": "abcdefgh",
        "response": "ABCDEFGH",
        "training_eligible": True,
    }) + "\n")
    dataset = PromptResponseDataset(
        str(path), TinyTokenizer(), max_source_length=4, max_target_length=5
    )
    assert dataset[0]["input_ids"] == TinyTokenizer().encode("abcd")
    assert dataset[0]["labels"] == TinyTokenizer().encode("ABCD") + [2]



def test_dataset_tags_task_family_for_diagnostics(tmp_path):
    path = tmp_path / "families.jsonl"
    path.write_text(
        json.dumps({
            "prompt": "Give synonyms for 'bright'",
            "response": "shining",
            "training_eligible": True,
        }) + "\n"
    )
    dataset = PromptResponseDataset(
        str(path), TinyTokenizer(), max_source_length=20, max_target_length=20
    )
    assert dataset[0]["task_family"] == "synonyms"


def test_collator_preserves_task_family_labels():
    collator = PromptResponseCollator(pad_token_id=0, decoder_start_token_id=0)
    batch = collator([
        {"input_ids": [4], "labels": [8, 2], "task_family": "definitions"},
        {"input_ids": [5], "labels": [9, 2], "task_family": "synonyms"},
    ])
    assert batch["task_family"] == ["definitions", "synonyms"]
