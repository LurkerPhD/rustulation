"""标准白盒 SOL 109（直接法 Newmark-β 瞬态动力学：``M ü + C u̇ + K u = F(t)``）求解序列与用户范本。

采用 PyTorch 风格值传递数据流，4 行代码直白表达直接瞬态求解全流程：
``(K, M) -> 装配时域激励 F(t) -> 齐次约束约减 -> 物理空间 Newmark-β 隐式积分``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol109Result
from ._sol_common import FieldHandle, SubcaseFlow, execute_subcase_sequence, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义瞬态后处理回调：接收单工况瞬态结果，返回衍生 FieldBuffer 场
TransientPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol109Output:
    """Eager 模式下 ``run_sol_109`` 返回的结构化直接瞬态结果。"""

    result: Sol109Result                                                # 底层 Rust 直接瞬态总结果（含全时程位移/速度/加速度）
    times: dict[int, list[float]] = field(default_factory=dict)         # 各工况输出时间采样点列表（s）
    peak_displacement: dict[int, float] = field(default_factory=dict)   # 各工况全时程最大位移绝对值 max|u(t)|
    peak_time: dict[int, float] = field(default_factory=dict)           # 各工况最大位移对应时刻（s）
    factorizations: dict[int, int] = field(default_factory=dict)        # 各工况有效刚度 K_eff 稀疏分解次数（等步长下为 1）
    mass_matrix: CscMatrix | None = None                                # 若 include_mass_matrix=True，附带稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)  # 用户 post_ops 生成的自定义衍生场


def run_sol_109(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的瞬态工况 ID 列表；None=全部工况
    coupled_mass: bool | None = None,                                   # True=一致质量，False=集中质量，None=沿用输入卡设置
    structural_damping_g: float | None = None,                          # 等效黏性阻尼换算用的结构阻尼系数 G
    rayleigh_alpha: float = 0.0,                                        # Rayleigh 质量比例黏性阻尼系数 α（C = αM + βK）
    rayleigh_beta: float = 0.0,                                         # Rayleigh 刚度比例黏性阻尼系数 β（C = αM + βK）
    newmark_beta: float = 0.25,                                         # Newmark-β 隐式积分参数（0.25=无条件稳定平均加速度法）
    newmark_gamma: float = 0.5,                                         # Newmark-γ 隐式积分参数（0.5=零数值耗散二阶精度）
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None=沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与求解
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带只读质量矩阵 M
    post_ops: Sequence[TransientPostOp] | None = None,                  # 单工况瞬态结果自定义后处理回调（仅 Eager 支持）
) -> Sol109Output | TracedValue:
    """运行标准白盒 SOL 109 直接法瞬态动力学分析（Eager 即时执行与 Portable 图冻结同源）。"""

    # 核心直接瞬态求解流（纯值传递，Eager 与 Trace 共享）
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
        # 4. 在约减空间推进 Newmark-β 隐式积分（等步长自动复用分解因子）并还原全局物理时程
        return system.solve_direct_transient(
            transient_load, newmark_beta=newmark_beta, newmark_gamma=newmark_gamma,
            structural_damping_g=structural_damping_g, rayleigh_alpha=rayleigh_alpha,
            rayleigh_beta=rayleigh_beta, deterministic=deterministic,
        )

    return execute_subcase_sequence(
        session,
        solve_subcase,
        sol_type="sol_109",
        slot_prefix="sol109",
        value_kind="sol109_result",
        result_getter="get_sol109_result",
        subcases=subcases,
        post_ops=post_ops,
        post_op_reason="SOL 109 custom Python transient post-processing operator is Eager-only",
        capture_mass=include_mass_matrix,
        build_output=lambda result, subcase_results, custom_fields, runtime: Sol109Output(
            result=result,
            times={subcase_id: subcase_result.times() for subcase_id, subcase_result in subcase_results.items()},
            peak_displacement={subcase_id: subcase_result.peak_displacement for subcase_id, subcase_result in subcase_results.items()},
            peak_time={subcase_id: subcase_result.peak_time for subcase_id, subcase_result in subcase_results.items()},
            factorizations={subcase_id: subcase_result.factorizations for subcase_id, subcase_result in subcase_results.items()},
            mass_matrix=runtime.captured_mass_matrix,
            custom_fields=custom_fields,
        ),
    )


def trace_canonical_sol_109() -> str:
    """实时追踪标准 ``run_sol_109``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_109", run_sol_109)


sol_109 = run_sol_109
