import pytest
import torch

from cogitron.train.pretrain import _dataloader_options


def test_dataloader_options_enable_workers_only_when_requested():
    opts = _dataloader_options({"num_workers": 2, "pin_memory": True, "prefetch_factor": 3}, torch.device("cpu"))
    assert opts == {"num_workers": 2, "pin_memory": True, "persistent_workers": True, "prefetch_factor": 3}


def test_dataloader_options_omit_worker_only_settings_without_workers():
    opts = _dataloader_options({"num_workers": 0, "persistent_workers": True, "prefetch_factor": 4}, torch.device("cpu"))
    assert opts == {"num_workers": 0, "pin_memory": False}


def test_dataloader_options_reject_invalid_worker_settings():
    with pytest.raises(ValueError, match="num_workers"):
        _dataloader_options({"num_workers": -1}, torch.device("cpu"))
    with pytest.raises(ValueError, match="prefetch_factor"):
        _dataloader_options({"num_workers": 1, "prefetch_factor": 0}, torch.device("cpu"))
