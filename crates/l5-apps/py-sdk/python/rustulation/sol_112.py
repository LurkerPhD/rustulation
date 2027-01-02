"""标准白盒 SOL 112（模态叠加法瞬态动力学：``u(t) = Φ * q(t)``）求解序列与用户范本。

采用 PyTorch 风格值传递数据流，5 行代码直白表达模态瞬态求解全流程：
``(K, M) -> 装配 F(t) -> 齐次约束约减 -> 提取模态基底 Φ -> 广义坐标 Newmark-β 积分并叠加回物理时程``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol112Result
from ._sol_common import FieldHandle, SubcaseFlow, execute_subcase_sequence, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义模态瞬态后处理回调：接收单工况模态瞬态结果，返回衍生 FieldBuffer 场
ModalTransientPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol112Output:
    """Eager 模式下 ``run_sol_112`` 返回的结构化模态瞬态结果。"""

    result: Sol112Result                                                # 底层 Rust 模态瞬态总结果（含全时程物理位移/速度/加速度）
    times: dict[int, list[float]] = field(default_factory=dict)         # 各工况输出时间采样点列表（s）
    peak_displacement: dict[int, float] = field(default_factory=dict)   # 各工况全时程最大位移绝对值 max|u(t)|
    peak_time: dict[int, float] = field(default_factory=dict)           # 各工况最大位移对应时刻（s）
    modal_frequencies_hz: dict[int, list[float]] = field(default_factory=dict)  # 各工况参与叠加的各阶固有频率（Hz）
    mass_matrix: CscMatrix | None = None                                # 若 include_mass_matrix=True，附带稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)  # 用户 post_ops 生成的自定义衍生场


def run_sol_112(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的模态瞬态工况 ID 列表；None=全部工况
    num_modes: int | None = None,                                       # 参与截断叠加的模态阶数；None=沿用输入卡 EIGRL 设置
    v1_hz: float | None = None,                                         # 模态提取频率下界（Hz）
    v2_hz: float | None = None,                                         # 模态提取频率上界（Hz）
    shift: float | None = None,                                         # Shift-Invert 谱移点（rad/s 平方）；None=自动选择
    eigen_tol: float = 1e-6,                                            # 上游模态特征值求解器的收敛容差
    coupled_mass: bool | None = None,                                   # True=一致质量，False=集中质量，None=沿用输入卡设置
    structural_damping_g: float | None = None,                          # 等效阻尼换算用的结构阻尼系数 G
    rayleigh_alpha: float = 0.0,                                        # Rayleigh 质量比例黏性阻尼系数 α（C = αM + βK）
    rayleigh_beta: float = 0.0,                                         # Rayleigh 刚度比例黏性阻尼系数 β（C = αM + βK）
    newmark_beta: float = 0.25,                                         # 模态坐标 Newmark-β 隐式积分参数（0.25=平均加速度法）
    newmark_gamma: float = 0.5,                                         # 模态坐标 Newmark-γ 隐式积分参数（0.5=零数值耗散二阶精度）
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None=沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与模态求解
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带只读质量矩阵 M
    post_ops: Sequence[ModalTransientPostOp] | None = None,             # 单工况模态瞬态结果自定义后处理回调（仅 Eager 支持）
) -> Sol112Output | TracedValue:
    """运行标准白盒 SOL 112 模态瞬态动力学分析（Eager 即时执行与 Portable 图冻结同源）。"""

    # 核心模态瞬态求解流（纯值传递，Eager 与 Trace 共享）
    def solve_subcase(subcase: SubcaseFlow) -> FieldHandle:
        # 1. 组装无载荷刚度矩阵 K 与质量矩阵 M
        physical, mass = subcase.assemble_stiffness_and_mass(coupled_mass=coupled_mass, deterministic=deterministic)
        # 2. 组装时域激励载荷历史 F(t) 与时间步表（TLOAD* / TSTEP）
        transient_load = physical.assemble_transient_loads(after=mass)
        # 3. 对 (K, M) 同步施加局部旋转、齐次 SPC/MPC 消元与 AutoSPC
        system = physical.apply_homogeneous_passes(
            companion=mass, after=transient_load, enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc, auto_spc_tol=auto_spc_tol,
        )
        # 4. 复用 SOL 103 特征值算子提取截断实模态基底 Φ
        eigen_solution = system.solve_eigenmodes(
            num_modes=num_modes, v1_hz=v1_hz, v2_hz=v2_hz, shift=shift, tol=eigen_tol, deterministic=deterministic
        )
        # 5. 将 F(t) 投影至广义模态坐标用 Newmark-β 推进各阶振子，再叠加 u(t) = Φ * q(t) 还原物理时程
        return system.solve_modal_transient(
            eigen_solution, transient_load, newmark_beta=newmark_beta, newmark_gamma=newmark_gamma,
            structural_damping_g=structural_damping_g, rayleigh_alpha=rayleigh_alpha, rayleigh_beta=rayleigh_beta,
        )

    return execute_subcase_sequence(
        session,
        solve_subcase,
        sol_type="sol_112",
        slot_prefix="sol112",
        value_kind="sol112_result",
        result_getter="get_sol112_result",
        subcases=subcases,
        post_ops=post_ops,
        post_op_reason="SOL 112 custom Python modal transient post-processing operator is Eager-only",
        capture_mass=include_mass_matrix,
        build_output=lambda result, subcase_results, custom_fields, runtime: Sol112Output(
            result=result,
            times={subcase_id: subcase_result.times() for subcase_id, subcase_result in subcase_results.items()},
            peak_displacement={subcase_id: subcase_result.peak_displacement for subcase_id, subcase_result in subcase_results.items()},
            peak_time={subcase_id: subcase_result.peak_time for subcase_id, subcase_result in subcase_results.items()},
            modal_frequencies_hz={subcase_id: subcase_result.modal_frequencies_hz() for subcase_id, subcase_result in subcase_results.items()},
            mass_matrix=runtime.captured_mass_matrix,
            custom_fields=custom_fields,
        ),
    )


def trace_canonical_sol_112() -> str:
    """实时追踪标准 ``run_sol_112``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_112", run_sol_112)


sol_112 = run_sol_112
