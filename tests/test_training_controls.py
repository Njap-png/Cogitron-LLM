import pytest
from cogitron.train.pretrain import _validate_plateau_settings


def test_valid_plateau_controls():
    _validate_plateau_settings(early_patience=4, plateau_patience=2, factor=0.5, min_scale=0.1, min_delta=0.0)


@pytest.mark.parametrize("values", [
    (-1, 2, 0.5, 0.1, 0.0), (2, 2, 1.0, 0.1, 0.0), (2, 2, 0.5, 1.1, 0.0),
])
def test_invalid_plateau_controls(values):
    early, plateau, factor, scale, delta = values
    with pytest.raises(ValueError):
        _validate_plateau_settings(early_patience=early, plateau_patience=plateau,
                                   factor=factor, min_scale=scale, min_delta=delta)
