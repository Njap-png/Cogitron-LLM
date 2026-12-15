import pytest

from cogitron.train.pretrain import _validate_plateau_settings


def test_plateau_settings_accept_valid_values():
    _validate_plateau_settings(early_patience=4, plateau_patience=2, factor=0.5, min_scale=0.1, min_delta=0.0)


@pytest.mark.parametrize("kwargs", [
    {"early_patience": -1, "plateau_patience": 2, "factor": 0.5, "min_scale": 0.1, "min_delta": 0.0},
    {"early_patience": 2, "plateau_patience": 2, "factor": 1.0, "min_scale": 0.1, "min_delta": 0.0},
    {"early_patience": 2, "plateau_patience": 2, "factor": 0.5, "min_scale": 1.1, "min_delta": 0.0},
])
def test_plateau_settings_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        _validate_plateau_settings(**kwargs)
