import numpy as np
import pytest

pytest.importorskip("qtrl")

from qwip.calibration.readout import ReadoutCalibration


@pytest.mark.parametrize("offset", [(0, 0), (10, 0)])
def test_get_separation(offset):
    means = np.array([[0, 0], [3, 4], [0, 8]]) + np.array(offset)
    covariances = np.array([1, 1, 16])

    separations = ReadoutCalibration(processing=None).get_separation(
        means, covariances, N=3
    )

    assert separations == pytest.approx({"0-1": 5, "0-2": 4, "1-2": 2.5})
