import torch

from cogitron.train.seq2seq_supervised import mismatched_prompt_mask


def test_mismatched_prompt_mask_excludes_duplicate_cyclic_pairs():
    ids = torch.tensor([[1, 2, 0], [3, 4, 0], [1, 2, 0], [5, 6, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [1, 1, 0]])
    # Cyclic predecessor pairs: (5,6)->(1,2), (1,2)->(3,4),
    # (3,4)->(1,2), and (1,2)->(5,6): all are distinct here.
    assert mismatched_prompt_mask(ids, mask).tolist() == [True, True, True, True]


def test_mismatched_prompt_mask_detects_identical_neighbor_prompt():
    ids = torch.tensor([[1, 2, 0], [3, 4, 0], [3, 4, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0]])
    # Row 2 receives the identical cyclic predecessor prompt from row 1.
    assert mismatched_prompt_mask(ids, mask).tolist() == [True, True, False]


def test_mismatched_prompt_mask_handles_single_row():
    ids = torch.tensor([[1, 2]])
    mask = torch.ones_like(ids)
    assert mismatched_prompt_mask(ids, mask).tolist() == [False]
