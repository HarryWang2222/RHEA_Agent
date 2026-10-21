"""
ebsd_orientation_encoding.py
===========================
EBSD 取向编码模块。

将 Bunge 欧拉角 (phi1, Phi, phi2) 转换为考虑晶体对称性的唯一单位四元数，
作为下游机器学习的结构特征输入。

约定说明
--------
- 欧拉角顺序：Bunge ZXZ（被动旋转 / 样品→晶体）。
- SciPy ``Rotation.as_quat()`` 返回的顺序为 (x, y, z, w)，本模块统一转换为
  材料学常用顺序 (w, x, y, z)，即 ``[q0, q1, q2, q3]``。
- 四元数符号统一为 ``q0 >= 0``（因为 q 与 -q 表示同一取向）。
- cubic 对称性使用 24 个 proper rotation matrices（点群 432 / m-3m 的 proper 子集）。
- Fundamental zone 代表元选取规则：枚举 24 个对称等价四元数，取 ``q0`` 最大者。
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


# -----------------------------------------------------------------------------
# 0. 四元数辅助函数
# -----------------------------------------------------------------------------


def _scipy_to_material_quat(quat_xyzw: np.ndarray) -> np.ndarray:
    """将 SciPy (x, y, z, w) 四元数转换为材料学 (w, x, y, z) 顺序。"""
    quat = np.empty_like(quat_xyzw)
    quat[..., 0] = quat_xyzw[..., 3]
    quat[..., 1] = quat_xyzw[..., 0]
    quat[..., 2] = quat_xyzw[..., 1]
    quat[..., 3] = quat_xyzw[..., 2]
    return quat


def _normalize_quat(quat: np.ndarray) -> np.ndarray:
    """按 L2 范数归一化四元数，零向量保持不变。"""
    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return quat / norms


def _unify_sign(quat: np.ndarray) -> np.ndarray:
    """统一四元数符号，确保 ``q0 >= 0``。"""
    neg = quat[..., 0] < 0
    quat = quat.copy()
    quat[neg] = -quat[neg]
    return quat


# -----------------------------------------------------------------------------
# 1. 对称操作生成（独立实现，不依赖 ebsd_alignment.py）
# -----------------------------------------------------------------------------

_CUBIC_SYMMETRY_OPS: np.ndarray | None = None


def _cubic_symmetry_operations() -> np.ndarray:
    """
    返回立方晶系 24 个 proper rotation 矩阵。

    Returns
    -------
    ops : np.ndarray, shape (24, 3, 3)
        行列式为 +1 的 3×3 旋转矩阵。
    """
    global _CUBIC_SYMMETRY_OPS
    if _CUBIC_SYMMETRY_OPS is not None:
        return _CUBIC_SYMMETRY_OPS

    ops: list[np.ndarray] = []
    for perm in itertools.permutations([0, 1, 2]):
        for signs in itertools.product([-1, 1], repeat=3):
            mat = np.zeros((3, 3), dtype=float)
            for i, (j, s) in enumerate(zip(perm, signs)):
                mat[i, j] = float(s)
            if np.isclose(np.linalg.det(mat), 1.0):
                ops.append(mat)

    _CUBIC_SYMMETRY_OPS = np.array(ops, dtype=float)
    return _CUBIC_SYMMETRY_OPS


# -----------------------------------------------------------------------------
# 2. 取向编码器
# -----------------------------------------------------------------------------

class OrientationEncoder:
    """
    将 Bunge 欧拉角编码为考虑晶体对称性的唯一单位四元数。

    Parameters
    ----------
    symmetry : str, optional
        晶体对称性，目前仅支持 ``"cubic"``，默认为 ``"cubic"``。
    """

    def __init__(self, symmetry: str = "cubic") -> None:
        if symmetry != "cubic":
            raise ValueError(f"目前仅支持 cubic 对称性，收到: {symmetry!r}")
        self.symmetry = symmetry
        self._sym_rotations: Rotation = Rotation.from_matrix(_cubic_symmetry_operations())

    def encode(
        self,
        phi1: np.ndarray | float,
        Phi: np.ndarray | float,
        phi2: np.ndarray | float,
        degrees: bool = True,
    ) -> np.ndarray:
        """
        将 Bunge 欧拉角转换为考虑晶体对称性的唯一四元数。

        Parameters
        ----------
        phi1, Phi, phi2 : np.ndarray 或 float
            Bunge 欧拉角。若为数组，长度需一致。
        degrees : bool, optional
            输入角度单位是否为度，默认为 True。

        Returns
        -------
        q : np.ndarray, shape (N, 4)
            单位四元数数组，格式为 ``[q0, q1, q2, q3]``，其中 ``q0 = w``。
            已统一符号（``q0 >= 0``）并选择 cubic 对称等价类中 ``q0`` 最大的代表元。
        """
        phi1 = np.asarray(phi1, dtype=float)
        Phi = np.asarray(Phi, dtype=float)
        phi2 = np.asarray(phi2, dtype=float)

        if phi1.size == 0:
            return np.empty((0, 4), dtype=float)

        # 使用 SciPy 的 Bunge ZXZ 约定
        angles = np.column_stack([np.atleast_1d(phi1), np.atleast_1d(Phi), np.atleast_1d(phi2)])
        rot = Rotation.from_euler("zxz", angles, degrees=degrees)
        n = rot.shape[0]

        # 应用 24 个缓存的 cubic 对称操作：R_equiv = R_sym @ R
        # 当前 SciPy 版本不支持 Rotation 直接用 None 索引广播，
        # 因此通过 repeat/tile 构造等 shape 后使用 Rotation 乘法实现广播效果。
        sym_quat = self._sym_rotations.as_quat()          # (24, 4)
        rot_quat = rot.as_quat()                          # (N, 4)
        sym_rep = np.repeat(sym_quat, n, axis=0)          # (24*N, 4)
        rot_rep = np.tile(rot_quat, (24, 1))              # (24*N, 4)
        equiv = Rotation.from_quat(sym_rep) * Rotation.from_quat(rot_rep)
        equiv_mats = equiv.as_matrix().reshape(24, n, 3, 3)  # shape: (24, N, 3, 3)

        # 提取四元数；SciPy 顺序为 (x, y, z, w)，转换为 (w, x, y, z)
        quat = Rotation.from_matrix(equiv_mats.reshape(-1, 3, 3)).as_quat()
        quat = quat.reshape(24, n, 4)
        quat = _scipy_to_material_quat(quat)
        quat = _normalize_quat(quat)
        quat = _unify_sign(quat)

        # 选择 q0 最大的对称等价代表元；q0 接近时按 (q0,q1,q2,q3) 字典序降序 tie-break
        # np.lexsort 最后一个 key 为主键，因此按 q3, q2, q1, q0 升序排列，
        # 取最后一行即得到 q0 最大（然后 q1、q2、q3 依次降序）的代表元。
        keys = (quat[..., 3], quat[..., 2], quat[..., 1], quat[..., 0])
        best_idx = np.lexsort(keys, axis=0)[-1, :]
        best_quat = quat[best_idx, np.arange(n), :]

        # 若输入为标量，返回形状 (1, 4) 以保持一致
        if best_quat.ndim == 1:
            best_quat = best_quat.reshape(1, -1)
        return best_quat


# -----------------------------------------------------------------------------
# 3. 自检函数
# -----------------------------------------------------------------------------

def _validate(encoder: OrientationEncoder | None = None, verbose: bool = True) -> dict[str, Any]:
    """
    执行取向编码器的一组核心自检。

    Returns
    -------
    report : dict
        键为检查项名称，值为 ``{"passed": bool, "message": str}`` 的字典。
    """
    if encoder is None:
        encoder = OrientationEncoder(symmetry="cubic")

    report: dict[str, Any] = {}
    rng = np.random.default_rng(42)

    # 3.1 四元数模长 ≈ 1
    phi1 = rng.uniform(0, 360, size=100)
    Phi = rng.uniform(0, 180, size=100)
    phi2 = rng.uniform(0, 360, size=100)
    q = encoder.encode(phi1, Phi, phi2, degrees=True)
    norms = np.linalg.norm(q, axis=1)
    max_err = float(np.max(np.abs(norms - 1.0)))
    passed = max_err < 1e-6
    report["quaternion_norm"] = {
        "passed": passed,
        "message": f"max |norm - 1| = {max_err:.2e}",
    }

    # 3.2 q 与 -q 统一符号规则（q0 >= 0）
    min_q0 = float(np.min(q[:, 0]))
    report["sign_consistency"] = {
        "passed": min_q0 >= -1e-9,
        "message": f"min q0 = {min_q0:.2e}",
    }

    # 3.3 degree / radian 输入一致性
    deg = np.array([120.0, 60.0, 30.0])
    rad = np.deg2rad(deg)
    q_deg = encoder.encode(deg[0], deg[1], deg[2], degrees=True)
    q_rad = encoder.encode(rad[0], rad[1], rad[2], degrees=False)
    diff = float(np.max(np.abs(q_deg - q_rad)))
    report["degree_radian_consistency"] = {
        "passed": diff < 1e-9,
        "message": f"max |q_deg - q_rad| = {diff:.2e}",
    }

    # 3.4 cubic 对称操作数量 = 24
    ops = _cubic_symmetry_operations()
    n_ops = len(ops)
    all_proper = all(np.isclose(np.linalg.det(op), 1.0) for op in ops)
    report["cubic_operation_count"] = {
        "passed": n_ops == 24 and all_proper,
        "message": f"operation count = {n_ops}, all proper = {all_proper}",
    }

    # 3.5 Euler → quaternion → matrix 往返一致（允许晶体对称等价）
    angles = np.array([[35.0, 70.0, 15.0], [120.0, 45.0, 90.0], [0.0, 0.0, 0.0]])
    rot_orig = Rotation.from_euler("zxz", angles, degrees=True)
    q_back = encoder.encode(angles[:, 0], angles[:, 1], angles[:, 2], degrees=True)
    # 将编码后的 (w,x,y,z) 转回 SciPy 的 (x,y,z,w)
    q_xyzw = np.column_stack([q_back[:, 1], q_back[:, 2], q_back[:, 3], q_back[:, 0]])
    rot_rec = Rotation.from_quat(q_xyzw)

    # 由于编码过程选择了对称等价代表元，重建的矩阵可能与原始矩阵相差一个对称操作。
    # 因此检查：对重建矩阵施加 24 个对称操作后，是否有至少一个与原始矩阵一致。
    orig_mats = rot_orig.as_matrix()  # (N, 3, 3)
    rec_mats = rot_rec.as_matrix()    # (N, 3, 3)
    sym_mats = _cubic_symmetry_operations()  # (24, 3, 3)
    # sym_mats @ rec_mats: (24, N, 3, 3)
    equiv_rec_mats = np.einsum("rij,njk->rnik", sym_mats, rec_mats)
    diff_per_sym = np.max(np.abs(equiv_rec_mats - orig_mats[None, ...]), axis=(2, 3))
    min_diff_per_sample = np.min(diff_per_sym, axis=0)
    diff_mat = float(np.max(min_diff_per_sample))
    report["euler_quaternion_matrix_roundtrip"] = {
        "passed": diff_mat < 1e-6,
        "message": f"symmetry-allowed max matrix diff = {diff_mat:.2e}",
    }

    # 3.6 q0 最大性验证
    q0_passed = _validate_q0_maximality(encoder)
    report["q0_maximality"] = {
        "passed": q0_passed,
        "message": "编码结果 q0 不低于 24 个对称等价四元数的最大 q0" if q0_passed else "q0 最大性检查失败",
    }

    # 3.7 对称等价取向映射到同一 FZ 表示
    # 随机取向
    p1, P, p2 = rng.uniform(0, 360), rng.uniform(0, 180), rng.uniform(0, 360)
    q_base = encoder.encode(p1, P, p2, degrees=True)

    # 随机选一个对称操作作用后再次编码，应得到相同代表元
    sym_ops = _cubic_symmetry_operations()
    rot_base = Rotation.from_euler("zxz", [p1, P, p2], degrees=True)
    for _ in range(5):
        sym = sym_ops[rng.integers(len(sym_ops))]
        rot_sym = Rotation.from_matrix(sym)
        rot_equiv = rot_sym * rot_base
        equiv_euler = rot_equiv.as_euler("zxz", degrees=True)
        q_equiv = encoder.encode(equiv_euler[0], equiv_euler[1], equiv_euler[2], degrees=True)
        if not np.allclose(q_base, q_equiv, atol=1e-5):
            report["symmetry_equivalent_mapping"] = {
                "passed": False,
                "message": "对称等价取向未映射到同一代表元",
            }
            break
    else:
        report["symmetry_equivalent_mapping"] = {
            "passed": True,
            "message": "5 组随机对称等价取向均映射到同一代表元",
        }

    if verbose:
        print("=" * 60)
        print("EBSD 取向编码自检报告")
        print("=" * 60)
        all_passed = True
        for name, res in report.items():
            status = "通过" if res["passed"] else "失败"
            if not res["passed"]:
                all_passed = False
            print(f"  [{status}] {name}: {res['message']}")
        print("=" * 60)
        print(f"总体结果: {'全部通过' if all_passed else '存在失败项'}")

    return report


# -----------------------------------------------------------------------------
# 4. 命令行入口
# -----------------------------------------------------------------------------

def _validate_q0_maximality(encoder: OrientationEncoder, n_trials: int = 20) -> bool:
    """验证：编码后的 q0 不低于 24 个对称等价四元数中的最大 q0。"""
    rng = np.random.default_rng(42)
    for _ in range(n_trials):
        eulers = rng.uniform(0, 360, size=(5, 3))
        q = encoder.encode(eulers[:, 0], eulers[:, 1], eulers[:, 2], degrees=True)
        rot = Rotation.from_euler("zxz", eulers, degrees=True)
        sym_quat = encoder._sym_rotations.as_quat()  # (24, 4)
        rot_quat = rot.as_quat()  # (N, 4)
        sym_rep = np.repeat(sym_quat, len(eulers), axis=0)
        rot_rep = np.tile(rot_quat, (24, 1))
        equiv = Rotation.from_quat(sym_rep) * Rotation.from_quat(rot_rep)
        equiv_q = _scipy_to_material_quat(_normalize_quat(equiv.as_quat())).reshape(24, len(eulers), 4)
        equiv_q = _unify_sign(equiv_q)
        max_q0 = equiv_q[..., 0].max(axis=0)
        if not np.all(q[:, 0] >= max_q0 - 1e-6):
            return False
    return True


def main() -> None:
    """命令行入口：运行自检并返回退出码。"""
    report = _validate()
    if not all(r["passed"] for r in report.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
