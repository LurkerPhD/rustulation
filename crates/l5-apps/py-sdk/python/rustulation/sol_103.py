"""标准白盒 SOL 103（实模态特征值分析：``K * φ = λ * M * φ``）求解序列与用户范本。

采用 PyTorch 风格值传递数据流，4 行代码直白表达实模态求解全流程：
``(K, M) -> 齐次约束约减 -> Lanczos 广义特征值求解 -> 还原全局物理振型``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol103Result
from ._sol_common import FieldHandle, SubcaseFlow, execute_subcase_sequence, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义模态后处理回调：接收单工况模态结果，返回衍生 FieldBuffer 场
ModalPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol103Output:
    """Eager 模式下 ``run_sol_103`` 返回的结构化实模态结果。"""

    result: Sol103Result                                                # 底层 Rust 实模态总结果（含振型与模态参与因子）
    frequencies_hz: dict[int, list[float]] = field(default_factory=dict)  # 各工况固有频率列表（Hz）：f = sqrt(λ)/(2π)
    eigenvalues: dict[int, list[float]] = field(default_factory=dict)     # 各工况广义特征值列表（λ = ω²）
    max_residuals: dict[int, float] = field(default_factory=dict)         # 各工况最大特征值相对残差 ||Kφ - λMφ|| / ||Kφ||
    mass_matrix: CscMatrix | None = None                                # 若 include_mass_matrix=True，附带稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)  # 用户 post_ops 生成的自定义衍生场


def run_sol_103(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的模态工况 ID 列表；None=全部工况
    num_modes: int | None = None,                                       # 提取的模态阶数；None=沿用输入卡 EIGRL 设置
    v1_hz: float | None = None,                                         # 频率检索下界（Hz）；None=不设下限
    v2_hz: float | None = None,                                         # 频率检索上界（Hz）；None=不设上限
    shift: float | None = None,                                         # Shift-Invert 谱移点（rad/s 平方）；None=自动选取
    coupled_mass: bool | None = None,                                   # True=一致质量，False=集中质量，None=沿用输入卡 PARAM,COUPMASS
    tol: float = 1e-6,                                                  # Lanczos 特征值求解收敛容差
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None=沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与求解（保证多核可复现）
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带只读质量矩阵 M
    post_ops: Sequence[ModalPostOp] | None = None,                      # 单工况模态结果自定义后处理回调（仅 Eager 支持）
) -> Sol103Output | TracedValue:
    """运行标准白盒 SOL 103 实模态分析（Eager 即时执行与 Portable 图冻结同源）。"""

    # 核心实模态求解流（纯值传递，Eager 与 Trace 共享）
    def solve_subcase(subcase: SubcaseFlow) -> FieldHandle:
        # 1. 组装无载荷刚度矩阵 K 与质量矩阵 M
        physical, mass = subcase.assemble_stiffness_and_mass(coupled_mass=coupled_mass, deterministic=deterministic)
        # 2. 对 (K, M) 同步施加局部旋转、齐次 SPC/MPC 消元与 AutoSPC，保持广义特征值不变
        system = physical.apply_homogeneous_passes(
            companion=mass, enable_local_rotation=enable_local_rotation, enable_auto_spc=enable_auto_spc, auto_spc_tol=auto_spc_tol
        )
        # 3. 在约减空间求解广义特征值问题 K_red * φ_red = λ * M_red * φ_red
        eigen_solution = system.solve_eigenmodes(
            num_modes=num_modes, v1_hz=v1_hz, v2_hz=v2_hz, shift=shift, tol=tol, deterministic=deterministic
        )
        # 4. 逆变换还原全局物理振型 φ_phys
        return system.recover_eigenmodes(eigen_solution, mode="eigenmodes")

    return execute_subcase_sequence(
        session,
        solve_subcase,
        sol_type="sol_103",
        slot_prefix="sol103",
        value_kind="sol103_result",
        result_getter="get_sol103_result",
        subcases=subcases,
        post_ops=post_ops,
        post_op_reason="SOL 103 custom Python modal post-processing operator is Eager-only",
        capture_mass=include_mass_matrix,
        build_output=lambda result, subcase_results, custom_fields, runtime: Sol103Output(
            result=result,
            frequencies_hz={subcase_id: subcase_result.frequencies_hz() for subcase_id, subcase_result in subcase_results.items()},
            eigenvalues={subcase_id: subcase_result.eigenvalues() for subcase_id, subcase_result in subcase_results.items()},
            max_residuals={subcase_id: subcase_result.max_eigen_residual for subcase_id, subcase_result in subcase_results.items()},
            mass_matrix=runtime.captured_mass_matrix,
            custom_fields=custom_fields,
        ),
    )


def trace_canonical_sol_103() -> str:
    """实时追踪标准 ``run_sol_103``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_103", run_sol_103)


sol_103 = run_sol_103
