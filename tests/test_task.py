import numpy as np
import task


def test_parity3_data_shape_and_labels():
    X, y = task.parity3_data()
    assert X.shape == (8, 3) and y.shape == (8,)
    assert set(np.unique(X)) <= {-1.0, 1.0}
    assert np.allclose(y, np.prod(X, axis=1))


def test_separation_positive_when_classes_split_either_polarity():
    y = np.array([1.0, 1.0, -1.0, -1.0])
    assert task.separation(np.array([2.0, 3.0, -1.0, -0.5]), y) > 0      # + above -
    assert task.separation(np.array([-2.0, -3.0, 1.0, 0.5]), y) > 0      # sign flip is free
    assert task.separation(np.array([1.0, -1.0, 0.5, -0.5]), y) <= 0     # overlapping


def test_verdict_thresholds():
    assert task.verdict(0.0, 0.1)["status"] == "FORECLOSE"     # overlap
    assert task.verdict(0.9, 1.0)["status"] == "FORECLOSE"     # snr < 1
    assert task.verdict(2.0, 1.0)["status"] == "AMBIGUOUS"     # 1 <= snr < 3
    assert task.verdict(5.0, 1.0)["status"] == "PASS"          # snr >= 3
