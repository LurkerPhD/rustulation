"""标准白盒 SOL 111（模态叠加法频率响应分析：``u(ω) = Φ * q(ω)``）求解序列与用户范本。

本序列先用 SOL 103 同款特征值微算子提取前若干阶实模态基底 Φ，再把频域动力学方程投影至
解耦（或低维）广义模态空间快速扫频，最后叠加回物理自由度，特别适合高自由度模型的大范围密集扫频：
  装配刚度 K 与质量 M -> 装配频域复载荷 F(ω) -> 对 (K, M) 施加局部旋转/齐次约束消元/AutoSPC
  -> 提取实模态基底 Φ -> 模态坐标频响求解并叠加回物理空间 -> 原子提交结果
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol111Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

# 用户自定义模态频响后处理回调类型：接收单工况模态频响结果，返回自定义衍生场
ModalFreqPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol111Output:
    """Eager 模式下 ``run_sol_111`` 返回的结构化模态频响求解结果。"""

    result: Sol111Result                                                # 底层 Rust 模态频响总结果对象（含全部频点的物理复位移频谱）
    frequencies_hz: dict[int, list[float]] = field(                     # 各工况实际扫频的激励频率列表（Hz）：{工况ID: [f1, f2, ...]}
        default_factory=dict
    )
    peak_displacement_mag: dict[int, float] = field(                    # 各工况全域最大位移幅值 |u(ω)|_max
        default_factory=dict
    )
    peak_frequency_hz: dict[int, float] = field(                        # 各工况达到最大位移幅值时对应的共振峰值频率（Hz）
        default_factory=dict
    )
    num_modes_used: dict[int, int] = field(                             # 各工况参与模态叠加的有效模态阶数
        default_factory=dict
    )
    mass_matrix: CscMatrix | None = None                                # 若 include_mass_matrix=True，附带一份只读稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(                # 用户 post_ops 生成的自定义衍生场：{工况ID: [FieldBuffer]}
        default_factory=dict
    )


def run_sol_111(
    session: Session | TracedValue,                                     # 求解会话对象（Eager 传入 Session；Trace 传入工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定要求解的模态频响工况 ID 列表；None 表示全部工况
    num_modes: int | None = None,                                       # 参与截断叠加的模态阶数；None 表示沿用输入卡 EIGRL 设置
    v1_hz: float | None = None,                                         # 模态提取频率下界（Hz）
    v2_hz: float | None = None,                                         # 模态提取频率上界（Hz）
    shift: float | None = None,                                         # Shift-Invert 谱变换偏移量（rad/s 平方）；None 自动选择
    eigen_tol: float = 1e-6,                                            # 上游模态特征值求解器的收敛容差
    coupled_mass: bool | None = None,                                   # 质量矩阵格式：True=一致质量，False=集中质量，None=遵循输入卡设置
    structural_damping_g: float | None = None,                          # 模态滞回结构阻尼系数 G（None 表示沿用输入卡 PARAM,G / TABDMP1）
    rayleigh_alpha: float = 0.0,                                        # Rayleigh 质量比例黏性阻尼系数 α（C = αM + βK）
    rayleigh_beta: float = 0.0,                                         # Rayleigh 刚度比例黏性阻尼系数 β（C = αM + βK）
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部输出坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None 表示沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异自由度判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与模态求解（保证多核可复现）
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带捕获到的稀疏质量矩阵 M
    post_ops: Sequence[ModalFreqPostOp] | None = None,                  # 单工况模态频响结果自定义后处理回调列表（仅 Eager 模式支持）
) -> Sol111Output | TracedValue:
    """运行标准白盒 SOL 111 模态频率响应分析（同时支持 Eager 即时执行与 Portable 图冻结）。"""
    # 1. 判断是否处于图追踪模式，并初始化槽位前缀为 "sol111" 的语义化微算子管线
    is_trace_mode = get_active_tracer() is not None
    state_bag = None if is_trace_mode else StateBag()
    pipeline = SolPipeline(session, state_bag, slot_prefix="sol111")
    # 可选缓存列表：当 include_mass_matrix=True 时用于抓取一份只读质量矩阵 M
    captured_mass_matrices: list[CscMatrix] = []

    # 2. 定义单个工况的模态频响求解体
    def solve_single_subcase(_subcase_id: int | None, _preload_subcase_id: int | None) -> Any:
        # 步骤 1：组装物理空间无载荷刚度矩阵 K 与质量矩阵 M
        pipeline.assemble_stiffness_and_mass(
            deterministic=deterministic,
            coupled_mass=coupled_mass,
            captured_mass_matrices=captured_mass_matrices if include_mass_matrix else None,
        )
        # 步骤 2：组装频域复激励载荷 F(ω) 与扫频点列表
        pipeline.assemble_dynamic_loads(after_node="assemble_mass")
        # 步骤 3：对矩阵对 (K, M) 同步施加局部旋转、齐次 SPC/MPC 消元与 AutoSPC
        pipeline.apply_homogeneous_constraint_passes(
            companion_matrix_slot="mass",
            after_node="assemble_dynamic_load",
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        # 步骤 4：复用 SOL 103 特征值算子提取截断实模态基底 Φ（满足 Φ^T M Φ = I, Φ^T K Φ = Ω²）
        pipeline.solve_eigenmodes(
            num_modes=num_modes,
            v1_hz=v1_hz,
            v2_hz=v2_hz,
            shift=shift,
            tol=eigen_tol,
            deterministic=deterministic,
            after_node="pass_auto_spc",
        )
        # 步骤 5：将 F(ω) 投影至广义模态坐标求解 q(ω)，再通过 u(ω) = Φ * q(ω) 叠加还原全局物理复位移
        return pipeline.solve_modal_frequency_response(
            structural_damping_g=structural_damping_g,
            rayleigh_alpha=rayleigh_alpha,
            rayleigh_beta=rayleigh_beta,
            after_node="solve_eigen",
        )

    # 3. 执行多工况循环并将模态频响结果原子提交至会话
    committed_handle = pipeline.commit_subcases(
        solve_single_subcase,
        sol_type="sol_111",
        value_kind="sol111_result",
        subcases=subcases,
    )

    # 4. Trace 模式：挂载自定义后处理不可移植诊断节点并返回图句柄
    if is_trace_mode:
        return finalize_traced_post_ops(
            committed_handle,
            post_ops,
            reason="SOL 111 custom Python modal frequency post-processing operator is Eager-only",
        )

    # 5. Eager 模式：读取强类型模态频响结果，整理峰值幅值/频率/模态数并运行自定义 post_ops
    assert state_bag is not None
    sol111_result = state_bag.get_sol111_result("sol111.result")
    subcase_results = sol111_result.subcases()
    return Sol111Output(
        result=sol111_result,
        frequencies_hz={
            subcase_id: subcase_result.frequencies_hz()
            for subcase_id, subcase_result in subcase_results.items()
        },
        peak_displacement_mag={
            subcase_id: subcase_result.peak_displacement_mag
            for subcase_id, subcase_result in subcase_results.items()
        },
        peak_frequency_hz={
            subcase_id: subcase_result.peak_frequency_hz
            for subcase_id, subcase_result in subcase_results.items()
        },
        num_modes_used={
            subcase_id: subcase_result.num_modes_used
            for subcase_id, subcase_result in subcase_results.items()
        },
        mass_matrix=captured_mass_matrices[0] if captured_mass_matrices else None,
        custom_fields={
            subcase_id: produced_fields
            for subcase_id, subcase_result in subcase_results.items()
            if (produced_fields := run_post_ops(subcase_result, post_ops))
        },
    )


def trace_canonical_sol_111() -> str:
    """实时追踪标准 ``run_sol_111`` 序列，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_111", run_sol_111)


# 兼容简写别名
sol_111 = run_sol_111
