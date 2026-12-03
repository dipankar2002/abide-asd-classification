import numpy as np
import pytest

from api.app.inference import InputValidationError, parse_timeseries


def test_parse_timeseries_rejects_one_row_input() -> None:
    with pytest.raises(InputValidationError, match="one row"):
        parse_timeseries("1 2 3")


def test_parse_timeseries_rejects_wrong_roi_count() -> None:
    wrong_shape = np.random.default_rng(42).normal(size=(70, 199))
    text = "\n".join(" ".join(map(str, row)) for row in wrong_shape)

    with pytest.raises(InputValidationError, match="Expected 200 CC200 ROI columns"):
        parse_timeseries(text)


def test_parse_timeseries_rejects_constant_rois() -> None:
    constant_data = np.ones((70, 200))
    text = "\n".join(" ".join(map(str, row)) for row in constant_data)

    with pytest.raises(InputValidationError, match="non-constant"):
        parse_timeseries(text)