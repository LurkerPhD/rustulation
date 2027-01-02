"""标准白盒 SOL 111（模态叠加法频率响应分析：``u(ω) = Φ * q(ω)``）求解序列与用户范本。

采用 PyTorch 风格值传递数据流，5 行代码直白表达模态频响求解全流程：
``(K, M) -> 装配 F(ω) -> 齐次约束约减 -> 提取模态基底 Φ -> 广义坐标扫频并叠加回物理空间``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol111Result
from ._sol_common import FieldHandle, SubcaseFlow, execute_subcase_sequence, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义模态频响后处理回调：接收单工况模态频响结果，返回衍生 FieldBuffer 场
ModalFreqPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol111Output:
    """Eager 模式下 ``run_sol_111`` 返回的结构化模态频响结果。"""

    result: Sol111Result                                                # 底层 Rust 模态频响总结果（含各频点物理复位移频谱）
    frequencies_hz: dict[int, list[float]] = field(default_factory=dict)         # 各工况实际扫频频率列表（Hz）
    peak_displacement_mag: dict[int, float] = field(default_factory=dict)        # 各工况全域最大位移幅值 |u(ω)|_max
    peak_frequency_hz: dict[int, float] = field(default_factory=dict)            # 各工况共振峰值频率（Hz）
    num_modes_used: dict[int, int] = field(default_factory=dict)                 # 各工况参与叠加的有效模态阶数
    mass_matrix: CscMatrix | None = None                                         # 若 include_mass_matrix=True，附带稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)    # 用户 post_ops 生成的自定义衍生场


def run_sol_111(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的模态频响工况 ID 列表；None=全部工况
    num_modes: int | None = None,                                       # 参与截断叠加的模态阶数；None=沿用输入卡 EIGRL 设置
    v1_hz: float | None = None,                                         # 模态提取频率下界（Hz）
    v2_hz: float | None = None,                                         # 模态提取频率上界（Hz）
    shift: float | None = None,                                         # Shift-Invert 谱移点（rad/s 平方）；None=自动选择
    eigen_tol: float = 1e-6,                                            # 上游模态特征值求解器的收敛容差
    coupled_mass: bool | None = None,                                   # True=一致质量，False=集中质量，None=沿用输入卡设置
    structural_damping_g: float | None = None,                          # 模态滞回结构阻尼系数 G（None=沿用 PARAM,G / TABDMP1）
    rayleigh_alpha: float = 0.0,                                        # Rayleigh 质量比例黏性阻尼系数 α（C = αM + βK）
    rayleigh_beta: float = 0.0,                                         # Rayleigh 刚度比例黏性阻尼系数 β（C = αM + βK）
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None=沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与模态求解
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带只读质量矩阵 M
    post_ops: Sequence[ModalFreqPostOp] | None = None,                  # 单工况模态频响结果自定义后处理回调（仅 Eager 支持）
) -> Sol111Output | TracedValue:
    """运行标准白盒 SOL 111 模态频率响应分析（Eager 即时执行与 Portable 图冻结同源）。"""

    # 核心模态频响求解流（纯值传递，Eager 与 Trace 共享）
    def solve_subcase(subcase: SubcaseFlow) -> FieldHandle:
        # 1. 组装无载荷刚度矩阵 K 与质量矩阵 M
        physical, mass = subcase.assemble_stiffness_and_mass(coupled_mass=coupled_mass, deterministic=deterministic)
        # 2. 组装频域复激励载荷 F(ω) 与扫频点列表
        dynamic_load = physical.assemble_dynamic_loads(after=mass)
        # 3. 对 (K, M) 同步施加局部旋转、齐次 SPC/MPC 消元与 AutoSPC
        system = physical.apply_homogeneous_passes(
            companion=mass, after=dynamic_load, enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc, auto_spc_tol=auto_spc_tol,
        )
        # 4. 复用 SOL 103 特征值算子提取截断实模态基底 Φ
        eigen_solution = system.solve_eigenmodes(
            num_modes=num_modes, v1_hz=v1_hz, v2_hz=v2_hz, shift=shift, tol=eigen_tol, deterministic=deterministic
        )
        # 5. 将 F(ω) 投影至模态空间求解 q(ω)，再叠加 u(ω) = Φ * q(ω) 还原物理复位移
        return system.solve_modal_frequency_response(
            eigen_solution, dynamic_load, structural_damping_g=structural_damping_g,
            rayleigh_alpha=rayleigh_alpha, rayleigh_beta=rayleigh_beta,
        )

    return execute_subcase_sequence(
        session,
        solve_subcase,
        sol_type="sol_111",
        slot_prefix="sol111",
        value_kind="sol111_result",
        result_getter="get_sol111_result",
        subcases=subcases,
        post_ops=post_ops,
        post_op_reason="SOL 111 custom Python modal frequency post-processing operator is Eager-only",
        capture_mass=include_mass_matrix,
        build_output=lambda result, subcase_results, custom_fields, runtime: Sol111Output(
            result=result,
            frequencies_hz={subcase_id: subcase_result.frequencies_hz() for subcase_id, subcase_result in subcase_results.items()},
            peak_displacement_mag={subcase_id: subcase_result.peak_displacement_mag for subcase_id, subcase_result in subcase_results.items()},
            peak_frequency_hz={subcase_id: subcase_result.peak_frequency_hz for subcase_id, subcase_result in subcase_results.items()},
            num_modes_used={subcase_id: subcase_result.num_modes_used for subcase_id, subcase_result in subcase_results.items()},
            mass_matrix=runtime.captured_mass_matrix,
            custom_fields=custom_fields,
        ),
    )


def trace_canonical_sol_111() -> str:
    """实时追踪标准 ``run_sol_111``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_111", run_sol_111)


sol_111 = run_sol_111
