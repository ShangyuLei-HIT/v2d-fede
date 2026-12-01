"""Small pure-data transformation namespace exposed to generated programs."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def _rotation(q):
    q = np.asarray(q, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]])


def _wxyz(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


def euler2quat(ai, aj, ak, axes="sxyz"):
    order = axes[1:].upper() if axes.startswith("r") else axes[1:].lower()
    return _wxyz(Rotation.from_euler(order, [ai, aj, ak]))


def quat2euler(q, axes="sxyz"):
    order = axes[1:].upper() if axes.startswith("r") else axes[1:].lower()
    return _rotation(q).as_euler(order)


def qmult(left, right):
    return _wxyz(_rotation(left) * _rotation(right))


def quat2mat(q):
    return _rotation(q).as_matrix()


def mat2quat(matrix):
    return _wxyz(Rotation.from_matrix(matrix))


def axangle2quat(vector, theta, is_normalized=False):
    vector = np.asarray(vector, dtype=float)
    if not is_normalized:
        vector = vector / np.linalg.norm(vector)
    return _wxyz(Rotation.from_rotvec(vector * theta))


def transforms_namespace():
    return SimpleNamespace(
        euler2quat=euler2quat,
        quat2euler=quat2euler,
        qmult=qmult,
        quat2mat=quat2mat,
        mat2quat=mat2quat,
        axangle2quat=axangle2quat,
        euler=SimpleNamespace(euler2quat=euler2quat, quat2euler=quat2euler),
        quaternions=SimpleNamespace(qmult=qmult, quat2mat=quat2mat, mat2quat=mat2quat),
        axangles=SimpleNamespace(axangle2quat=axangle2quat),
    )
