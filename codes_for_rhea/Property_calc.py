import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Tuple


@dataclass(frozen=True)
class ElementProperties:
    """用于合金特征计算的单元素属性容器。"""

    pauling_chi: float
    fusion_enthalpy: float
    density: float
    melting_point: float
    valence_electron: float
    atomic_radius: float
    atomic_mass: float
    cohesive_energy: float
    first_ionization_energy: float
    second_ionization_energy: float
    bulk_modulus: float
    shear_modulus: float


def _load_default_elements() -> Tuple[Dict[str, ElementProperties], Dict[Tuple[str, str], float]]:
    """从 JSON 加载默认元素属性及二元混合焓。

    数据文件相对于本模块位于 ``../configs/elements.json``。
    """
    elements_path = Path(__file__).resolve().parent.parent / "configs" / "elements.json"
    if not elements_path.exists():
        raise FileNotFoundError(
            f"Elements data file not found: {elements_path}. "
            "Please ensure configs/elements.json exists."
        )

    # 读取并解析 JSON 元素数据
    with elements_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # 构建元素属性字典
    properties: Dict[str, ElementProperties] = {
        symbol: ElementProperties(**props) for symbol, props in data["properties"].items()
    }

    # 构建二元混合焓字典
    binary_mix_enthalpy: Dict[Tuple[str, str], float] = {}
    for pair_key, value in data["binary_mix_enthalpy"].items():
        parts = pair_key.split("-")
        if len(parts) != 2:
            raise ValueError(f"Invalid binary pair key: {pair_key!r}")
        pair = tuple(sorted(parts))
        binary_mix_enthalpy[pair] = value

    return properties, binary_mix_enthalpy


DEFAULT_ELEMENT_PROPERTIES, DEFAULT_BINARY_MIX_ENTHALPY = _load_default_elements()


class AlloyPropertyCalculator:
    def __init__(
        self,
        element_properties: Mapping[str, ElementProperties] | None = None,
        binary_mix_enthalpy: Mapping[Tuple[str, str], float] | None = None,
        gas_constant_R: float = 8.314,
    ):
        """初始化 AlloyPropertyCalculator。

        Parameters
        ----------
        element_properties:
            元素属性映射。如果为 ``None``，则使用默认值。
        binary_mix_enthalpy:
            二元混合焓映射。如果为 ``None``，则使用默认值。
        gas_constant_R:
            气体常数 R，默认值为 8.314。
        """
        if element_properties is None:
            element_properties = DEFAULT_ELEMENT_PROPERTIES
        if binary_mix_enthalpy is None:
            binary_mix_enthalpy = DEFAULT_BINARY_MIX_ENTHALPY

        self.element_props: Dict[str, ElementProperties] = {
            symbol: props for symbol, props in element_properties.items()
        }
        self.binary_mix_enthalpy: Dict[Tuple[str, ...], float] = {
            tuple(sorted(pair)): value for pair, value in binary_mix_enthalpy.items()
        }
        self.gas_constant_R = gas_constant_R
        self.elements = tuple(self.element_props.keys())

    def validate_composition(self, composition: Mapping[str, float]) -> bool:
        """验证摩尔分数之和是否约等于 1。"""
        total = sum(composition.values())
        if not 0.99 <= total <= 1.01:
            return False
        # 检查是否存在负分数
        negative = [elem for elem, ratio in composition.items() if ratio < 0]
        if negative:
            elems = ", ".join(sorted(negative))
            raise ValueError(f"Element fractions must be non-negative; found negatives for: {elems}")

        # 检查是否存在未知元素
        unknown = [elem for elem in composition if elem not in self.element_props]
        if unknown:
            unknown_elems = ", ".join(sorted(unknown))
            raise ValueError(f"Unknown elements in composition: {unknown_elems}")
        return True

    def _weighted_average(
        self,
        composition: Mapping[str, float],
        value_getter: Callable[[ElementProperties], float],
    ) -> float:
        """计算加权平均值。"""
        total = 0.0
        for elem, ratio in composition.items():
            total += ratio * value_getter(self.element_props[elem])
        return total

    def _weighted_deviation(
        self,
        composition: Mapping[str, float],
        value_getter: Callable[[ElementProperties], float],
        average: float | None = None,
        zero_error: str | None = None,
    ) -> float:
        """计算加权偏离值（相对标准偏差形式）。"""
        avg_value = average if average is not None else self._weighted_average(composition, value_getter)
        if avg_value == 0:
            message = zero_error or "Average value is zero; cannot compute deviation."
            raise ValueError(message)

        sum_term = 0.0
        for elem, ratio in composition.items():
            value = value_getter(self.element_props[elem])
            sum_term += ratio * ((1 - (value / avg_value)) ** 2)

        return math.sqrt(sum_term)

    def calculate_pauling_chi(self, composition: Mapping[str, float]) -> float:
        """计算加权 Pauling 电负性。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.pauling_chi)

    def calculate_delta_chi_p(self, composition: Mapping[str, float]) -> float:
        """计算电负性失配 delta_chi。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        avg_chi = self.calculate_pauling_chi(composition)
        return self._weighted_deviation(
            composition,
            lambda props: props.pauling_chi,
            average=avg_chi,
            zero_error="Average electronegativity is zero; cannot compute delta_chi.",
        )

    def calculate_mixing_enthalpy(self, composition: Mapping[str, float]) -> float:
        """计算混合焓 delta_H_mix。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        total_mix_enthalpy = 0.0
        elements = list(composition.keys())
        # 遍历所有元素对计算混合焓
        for i in range(len(elements)):
            for j in range(len(elements)):
                if i == j:
                    continue
                elem_i = elements[i]
                elem_j = elements[j]
                c_i = composition[elem_i]
                c_j = composition[elem_j]
                pair = tuple(sorted((elem_i, elem_j)))
                delta_h_ij = self.binary_mix_enthalpy.get(pair, 0.0)
                total_mix_enthalpy += 4 * c_i * c_j * delta_h_ij

        return total_mix_enthalpy

    def calculate_mixing_enthalpy_deviation(self, composition: Mapping[str, float]) -> float:
        """计算混合焓偏差 sigma_delta_H_mix。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        delta_h_mix = self.calculate_mixing_enthalpy(composition)
        if delta_h_mix == 0:
            raise ValueError("Mixing enthalpy is zero; cannot compute deviation.")

        sum_term = 0.0
        elements = list(composition.keys())
        # 遍历所有元素对计算混合焓偏差
        for i in range(len(elements)):
            for j in range(len(elements)):
                if i == j:
                    continue
                elem_i = elements[i]
                elem_j = elements[j]
                c_i = composition[elem_i]
                c_j = composition[elem_j]
                pair = tuple(sorted((elem_i, elem_j)))
                h_ij_mix = self.binary_mix_enthalpy.get(pair, 0.0)
                term = c_i * c_j * ((1 - (h_ij_mix / delta_h_mix)) ** 2)
                sum_term += term

        mixing_enthalpy_deviation = math.sqrt(sum_term)
        return mixing_enthalpy_deviation

    def calculate_melting_point(self, composition: Mapping[str, float]) -> float:
        """计算加权熔点 T_m。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.melting_point)

    def calculate_melting_point_deviation(self, composition: Mapping[str, float]) -> float:
        """计算熔点偏差 sigma_T_m。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        t_m = self.calculate_melting_point(composition)
        return self._weighted_deviation(
            composition,
            lambda props: props.melting_point,
            average=t_m,
            zero_error="Average melting point is zero; cannot compute deviation.",
        )

    def calculate_mixing_entropy(self, composition: Mapping[str, float]) -> float:
        """计算混合熵 delta_S_mix。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        total_mixing_entropy = 0.0
        for elem, ratio in composition.items():
            if ratio < 0:
                raise ValueError(f"Element {elem} has a negative fraction.")
            if ratio <= 0.0:
                continue
            total_mixing_entropy += ratio * math.log(ratio)

        delta_s_mix = -self.gas_constant_R * total_mixing_entropy
        return delta_s_mix

    def calculate_solid_solution_parameter(self, composition: Mapping[str, float]) -> float:
        """计算固溶参数 omega。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        t_m = self.calculate_melting_point(composition)
        delta_s_mix = self.calculate_mixing_entropy(composition)
        delta_h_mix = self.calculate_mixing_enthalpy(composition)

        if abs(delta_h_mix) < 1e-9:
            raise ValueError("Mixing enthalpy magnitude is too small to compute omega.")

        omega = (t_m * delta_s_mix) / abs(delta_h_mix)
        return omega

    def calculate_valence_electron_concentration(self, composition: Mapping[str, float]) -> float:
        """计算平均价电子浓度（VEC）。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.valence_electron)

    def calculate_valence_electron_concentration_deviation(
        self, composition: Mapping[str, float]
    ) -> float:
        """计算价电子浓度偏差 sigma_VEC。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        avg_vec = self.calculate_valence_electron_concentration(composition)
        return self._weighted_deviation(
            composition,
            lambda props: props.valence_electron,
            average=avg_vec,
            zero_error="Average valence electron concentration is zero.",
        )

    def calculate_average_atomic_radius(self, composition: Mapping[str, float]) -> float:
        """计算加权平均原子半径。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.atomic_radius)

    def calculate_atomic_radius_deviation(self, composition: Mapping[str, float]) -> float:
        """计算原子半径偏差 delta。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        avg_r = self.calculate_average_atomic_radius(composition)
        return self._weighted_deviation(
            composition,
            lambda props: props.atomic_radius,
            average=avg_r,
            zero_error="Average atomic radius is zero; cannot compute deviation.",
        )

    def calculate_topological_size_deviation(self, composition: Mapping[str, float]) -> float:
        """计算拓扑尺寸偏差 gamma。"""
        avg_r = self.calculate_average_atomic_radius(composition)

        radii = [props.atomic_radius for props in self.element_props.values()]
        r_L = max(radii)
        r_S = min(radii)

        def term(r: float, avg: float) -> float:
            numerator = math.sqrt(((r + avg) ** 2 - avg**2) / (r + avg) ** 2)
            return 1 - numerator

        term_L = term(r_L, avg_r)
        term_S = term(r_S, avg_r)

        if term_S == 0:
            raise ZeroDivisionError("The denominator term_S is zero; cannot compute gamma.")
        gamma = term_L / term_S
        return gamma

    def calculate_geometric_parameter(self, composition: Mapping[str, float]) -> float:
        """计算几何参数 lambda。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        delta_s_mix = self.calculate_mixing_entropy(composition)
        delta_r = self.calculate_atomic_radius_deviation(composition)

        if delta_r < 1e-9:
            raise ValueError("Atomic radius deviation is too small to compute lambda.")

        lambda_param = delta_s_mix / (delta_r**2)
        return lambda_param

    def calculate_average_shear_modulus(self, composition: Mapping[str, float]) -> float:
        """计算平均剪切模量 G_bar。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.shear_modulus)

    def calculate_shear_modulus_deviation(self, composition: Mapping[str, float]) -> float:
        """计算剪切模量偏差 sigma_G。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        avg_G = self.calculate_average_shear_modulus(composition)
        return self._weighted_deviation(
            composition,
            lambda props: props.shear_modulus,
            average=avg_G,
            zero_error="Average shear modulus is zero; cannot compute deviation.",
        )

    def calculate_average_bulk_modulus(self, composition: Mapping[str, float]) -> float:
        """计算平均体积模量 K_bar。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.bulk_modulus)

    def calculate_bulk_modulus_deviation(self, composition: Mapping[str, float]) -> float:
        """计算体积模量偏差 sigma_K。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        avg_K = self.calculate_average_bulk_modulus(composition)
        return self._weighted_deviation(
            composition,
            lambda props: props.bulk_modulus,
            average=avg_K,
            zero_error="Average bulk modulus is zero; cannot compute deviation.",
        )

    def calculate_average_first_ionization_energy(
        self, composition: Mapping[str, float]
    ) -> float:
        """计算加权第一电离能。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.first_ionization_energy)

    def calculate_average_second_ionization_energy(
        self, composition: Mapping[str, float]
    ) -> float:
        """计算加权第二电离能。"""
        if not self.validate_composition(composition):
            raise ValueError("Element fractions must sum to one.")

        return self._weighted_average(composition, lambda props: props.second_ionization_energy)


if __name__ == "__main__":
    # 创建默认计算器实例
    calculator = AlloyPropertyCalculator()
    # 示例成分：等摩尔五元合金
    example_composition = {"Hf": 0.2, "Nb": 0.2, "Ta": 0.2, "Ti": 0.2, "Zr": 0.2}
    # 定义需要计算的特征函数列表
    feature_functions = [
        ("pauling_chi", calculator.calculate_pauling_chi),
        ("delta_chi_p", calculator.calculate_delta_chi_p),
        ("mixing_enthalpy", calculator.calculate_mixing_enthalpy),
        ("mixing_enthalpy_deviation", calculator.calculate_mixing_enthalpy_deviation),
        ("melting_point", calculator.calculate_melting_point),
        ("melting_point_deviation", calculator.calculate_melting_point_deviation),
        ("mixing_entropy", calculator.calculate_mixing_entropy),
        ("solid_solution_parameter", calculator.calculate_solid_solution_parameter),
        ("valence_electron_concentration", calculator.calculate_valence_electron_concentration),
        (
            "valence_electron_concentration_deviation",
            calculator.calculate_valence_electron_concentration_deviation,
        ),
        ("average_atomic_radius", calculator.calculate_average_atomic_radius),
        ("atomic_radius_deviation", calculator.calculate_atomic_radius_deviation),
        ("topological_size_deviation", calculator.calculate_topological_size_deviation),
        ("geometric_parameter", calculator.calculate_geometric_parameter),
        ("average_shear_modulus", calculator.calculate_average_shear_modulus),
        ("shear_modulus_deviation", calculator.calculate_shear_modulus_deviation),
        ("average_bulk_modulus", calculator.calculate_average_bulk_modulus),
        ("bulk_modulus_deviation", calculator.calculate_bulk_modulus_deviation),
        ("average_first_ionization_energy", calculator.calculate_average_first_ionization_energy),
        ("average_second_ionization_energy", calculator.calculate_average_second_ionization_energy),
    ]

    # 遍历计算并输出每个特征值
    for name, func in feature_functions:
        value = round(func(example_composition), 4)
        print(f"{name}: {value}")
