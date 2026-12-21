import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from analysis.metrics import angle, trunk_lean, L_SHO, R_SHO, L_HIP, R_HIP


def test_right_angle():
    assert abs(angle([1, 0], [0, 0], [0, 1]) - 90) < 1e-6


def test_straight_line():
    assert abs(angle([-1, 0], [0, 0], [1, 0]) - 180) < 1e-2


def test_upright_trunk():
    k = np.zeros((133, 2))
    k[L_SHO], k[R_SHO] = [-1, 0], [1, 0]
    k[L_HIP], k[R_HIP] = [-1, 2], [1, 2]
    assert trunk_lean(k) < 1e-3
