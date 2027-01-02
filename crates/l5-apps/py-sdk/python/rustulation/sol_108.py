"""标准白盒 SOL 108（直接频率响应分析：``Z(ω) * u(ω) = F(ω)``）求解序列与用户范本。

采用 PyTorch 风格值传递数据流，4 行代码直白表达直接频响求解全流程：
``(K, M) -> 装配频域复载荷 F(ω) -> 齐次约束约减 -> 逐频点复数直接求解``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol108Result
from ._sol_common import FieldHandle, SubcaseFlow, execute_subcase_sequence, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义频响后处理回调：接收单工况频响结果，返回衍生 FieldBuffer 场
FreqPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol108Output:
    """Eager 模式下 ``run_sol_108`` 返回的结构化直接频响结果。"""

    result: Sol108Result                                                # 底层 Rust 直接频响总结果（含各频点复位移频谱）
    frequencies_hz: dict[int, list[float]] = field(default_factory=dict)         # 各工况实际扫频频率列表（Hz）
    peak_displacement_mag: dict[int, float] = field(default_factory=dict)        # 各工况全域最大位移幅值 |u(ω)|_max
    peak_frequency_hz: dict[int, float] = field(default_factory=dict)            # 各工况共振峰值频率（Hz）
    max_backward_error: dict[int, float] = field(default_factory=dict)           # 各工况最大复数后向误差 ||Z(ω)u - F|| / ||F||
    mass_matrix: CscMatrix | None = None                                         # 若 include_mass_matrix=True，附带稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)    # 用户 post_ops 生成的自定义衍生场


def run_sol_108(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的频响工况 ID 列表；None=全部工况
    coupled_mass: bool | None = None,                                   # True=一致质量，False=集中质量，None=沿用输入卡设置
    structural_damping_g: float | None = None,                          # 滞回结构阻尼系数 G（刚度叠加 i*G*K；None=沿用 PARAM,G）
    rayleigh_alpha: float = 0.0,                                        # Rayleigh 质量比例黏性阻尼系数 α（C = αM + βK）
    rayleigh_beta: float = 0.0,                                         # Rayleigh 刚度比例黏性阻尼系数 β（C = αM + βK）
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None=沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与复数稀疏求解
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带只读质量矩阵 M
    post_ops: Sequence[FreqPostOp] | None = None,                       # 单工况频响结果自定义后处理回调（仅 Eager 支持）
) -> Sol108Output | TracedValue:
    """运行标准白盒 SOL 108 直接频率响应分析（Eager 即时执行与 Portable 图冻结同源）。"""

    # 核心直接频响求解流（纯值传递，Eager 与 Trace 共享）
    def solve_subcase(subcase: SubcaseFlow) -> FieldHandle:
        # 1. 组装无载荷刚度矩阵 K 与质量矩阵 M
        physical, mass = subcase.assemble_stiffness_and_mass(coupled_mass=coupled_mass, deterministic=deterministic)
        # 2. 组装频域复激励载荷 F(ω) 与扫频点列表（RLOAD* / FREQ*）
        dynamic_load = physical.assemble_dynamic_loads(after=mass)
        # 3. 对 (K, M) 同步施加局部旋转、齐次 SPC/MPC 消元与 AutoSPC
        system = physical.apply_homogeneous_passes(
            companion=mass, after=dynamic_load, enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc, auto_spc_tol=auto_spc_tol,
        )
        # 4. 逐频点直接求解复数动力刚度方程 Z(ω) * u(ω) = F(ω) 并还原全局复位移
        return system.solve_direct_frequency_response(
            dynamic_load, structural_damping_g=structural_damping_g,
            rayleigh_alpha=rayleigh_alpha, rayleigh_beta=rayleigh_beta, deterministic=deterministic,
        )

    return execute_subcase_sequence(
        session,
        solve_subcase,
        sol_type="sol_108",
        slot_prefix="sol108",
        value_kind="sol108_result",
        result_getter="get_sol108_result",
        subcases=subcases,
        post_ops=post_ops,
        post_op_reason="SOL 108 custom Python frequency post-processing operator is Eager-only",
        capture_mass=include_mass_matrix,
        build_output=lambda result, subcase_results, custom_fields, runtime: Sol108Output(
            result=result,
            frequencies_hz={subcase_id: subcase_result.frequencies_hz() for subcase_id, subcase_result in subcase_results.items()},
            peak_displacement_mag={subcase_id: subcase_result.peak_displacement_mag for subcase_id, subcase_result in subcase_results.items()},
            peak_frequency_hz={subcase_id: subcase_result.peak_frequency_hz for subcase_id, subcase_result in subcase_results.items()},
            max_backward_error={subcase_id: subcase_result.max_backward_error for subcase_id, subcase_result in subcase_results.items()},
            mass_matrix=runtime.captured_mass_matrix,
            custom_fields=custom_fields,
        ),
    )


def trace_canonical_sol_108() -> str:
    """实时追踪标准 ``run_sol_108``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_108", run_sol_108)


sol_108 = run_sol_108
