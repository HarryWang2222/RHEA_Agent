"""Orientation-related utilities for quaternion handling and misorientation."""

import logging
from typing import Tuple

import numpy as np
from scipy.spatial.transform import Rotation

import config

logger = logging.getLogger(__name__)


def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """Convert a single quaternion [q0, q1, q2, q3] to a 3x3 rotation matrix.

    Parameters
    ----------
    q : np.ndarray
        Quaternion in [w, x, y, z] order.

    Returns
    -------
    np.ndarray
        3x3 rotation matrix.
    """
    q = np.asarray(q, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x ** 2 + y ** 2)],
    ])


def quaternion_to_rotation_obj(quaternions: np.ndarray) -> Rotation:
    """Convert an Nx4 array of quaternions to a scipy Rotation object.

    Note
    ----
    The database stores quaternions as [q0, q1, q2, q3] = [w, x, y, z].
    SciPy's ``Rotation`` constructor expects the order [x, y, z, w],
    so a reordering is performed internally.

    Parameters
    ----------
    quaternions : np.ndarray
        Array of shape (N, 4) with [w, x, y, z].

    Returns
    -------
    Rotation
        SciPy Rotation object.
    """
    quaternions = np.asarray(quaternions, dtype=float)
    # Reorder from [w, x, y, z] to [x, y, z, w]
    quat_scipy = np.roll(quaternions, shift=-1, axis=1)
    return Rotation.from_quat(quat_scipy)


def compute_orientation_distance(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute the rotation angle (degree) between two orientations.

    .. warning::
        This implementation does **not** strictly account for cubic
        crystal symmetry (24 equivalent orientations). The reported
        misorientation angles are therefore a lower-bound estimate
        and may overestimate the true symmetrically-reduced
        misorientation. This limitation should be noted in any
        downstream interpretation.

    Parameters
    ----------
    q1, q2 : np.ndarray
        Quaternions in [w, x, y, z] order.

    Returns
    -------
    float
        Rotation angle in degrees.
    """
    r1 = quaternion_to_rotation_obj(q1.reshape(1, -1))
    r2 = quaternion_to_rotation_obj(q2.reshape(1, -1))
    # Relative rotation: r_rel = r1.inv() * r2
    r_rel = r1.inv() * r2
    angle_rad = r_rel.magnitude()[0]
    return float(np.degrees(angle_rad))


def compute_pairwise_orientation_distance(
    orientations: np.ndarray,
    max_pairs: int = None,
    random_state: int = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pairwise orientation distances for a set of orientations.

    If the number of possible pairs exceeds ``max_pairs``, a random
    subset of pairs is drawn with the given random state.

    Parameters
    ----------
    orientations : np.ndarray
        Array of shape (N, 4) with quaternions [w, x, y, z].
    max_pairs : int, optional
        Maximum number of pairs to evaluate. Defaults to config.MAX_PAIRS.
    random_state : int, optional
        Random seed for pair sampling. Defaults to config.RANDOM_SEED.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        idx_i, idx_j, delta_g (degrees)
    """
    if max_pairs is None:
        max_pairs = config.MAX_PAIRS
    if random_state is None:
        random_state = config.RANDOM_SEED

    orientations = np.asarray(orientations, dtype=float)
    n = orientations.shape[0]
    total_pairs = n * (n - 1) // 2

    rng = np.random.default_rng(random_state)

    if total_pairs > max_pairs:
        logger.info(
            f"Pair count {total_pairs} exceeds max_pairs {max_pairs}; "
            f"randomly sampling {max_pairs} pairs."
        )
        # Sample random pairs without replacement
        idx_i = rng.integers(0, n, size=max_pairs)
        idx_j = rng.integers(0, n, size=max_pairs)
        mask = idx_i != idx_j
        # Resample only the colliding pairs
        attempts = 0
        while not mask.all() and attempts < 10:
            idx_j[~mask] = rng.integers(0, n, size=(~mask).sum())
            mask = idx_i != idx_j
            attempts += 1
        # If still collisions, just force them different by simple offset
        if not mask.all():
            idx_j[~mask] = (idx_j[~mask] + 1) % n
        # Ensure uniqueness for (i,j) pairs
        pairs = np.stack([idx_i, idx_j], axis=1)
        pairs = np.unique(np.sort(pairs, axis=1), axis=0)
        if len(pairs) > max_pairs:
            choice = rng.choice(len(pairs), size=max_pairs, replace=False)
            pairs = pairs[choice]
        idx_i = pairs[:, 0]
        idx_j = pairs[:, 1]
    else:
        idx_i, idx_j = np.triu_indices(n, k=1)

    # Batch compute using Rotation objects
    rot = quaternion_to_rotation_obj(orientations)
    rot_inv = rot.inv()
    # Relative rotation for selected pairs
    r_rel = rot_inv[idx_i] * rot[idx_j]
    delta_g = np.degrees(r_rel.magnitude())

    logger.info(
        f"Computed {len(delta_g)} pairwise orientation distances "
        f"(mean={delta_g.mean():.2f}°)."
    )
    return idx_i, idx_j, delta_g
