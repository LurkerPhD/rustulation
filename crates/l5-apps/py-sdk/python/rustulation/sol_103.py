"""标准白盒 SOL 103（实模态特征值分析：``K * φ = λ * M * φ``）求解序列与用户范本。

本序列计算无阻尼结构的固有频率与振型（``f_i = sqrt(λ_i) / (2π)``）：
  装配无载荷刚度 K 与质量矩阵 M -> 对 (K, M) 同步施加局部旋转/齐次约束消元/AutoSPC
  -> Shift-Invert Lanczos 求解广义特征值 -> 逆变换还原全局物理振型 -> 原子提交结果
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol103Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

# 用户自定义模态后处理回调类型：接收单工况模态结果，返回自定义衍生场
ModalPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol103Output:
    """Eager 模式下 ``run_sol_103`` 返回的结构化实模态求解结果。"""

    result: Sol103Result                                                # 底层 Rust 实模态总结果对象（含全部工况的振型与模态质量参与因子）
    frequencies_hz: dict[int, list[float]] = field(                     # 各工况提取的固有频率列表（Hz）：{工况ID: [f1, f2, ...]}
        default_factory=dict
    )
    eigenvalues: dict[int, list[float]] = field(                        # 各工况广义特征值列表（λ = ω²）：{工况ID: [λ1, λ2, ...]}
        default_factory=dict
    )
    max_residuals: dict[int, float] = field(                            # 各工况最大特征值相对残差 ||Kφ - λMφ|| / ||Kφ||
        default_factory=dict
    )
    mass_matrix: CscMatrix | None = None                                # 若 include_mass_matrix=True，附带一份只读稀疏质量矩阵 M
    custom_fields: dict[int, list[FieldBuffer]] = field(                # 用户 post_ops 生成的自定义衍生场：{工况ID: [FieldBuffer]}
        default_factory=dict
    )


def run_sol_103(
    session: Session | TracedValue,                                     # 求解会话对象（Eager 传入 Session；Trace 传入工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定要求解的模态工况 ID 列表；None 表示全部工况
    num_modes: int | None = None,                                       # 需提取的模态阶数；None 表示沿用输入卡 EIGRL 的设置
    v1_hz: float | None = None,                                         # 固有频率检索下界（Hz）；None 表示不设下限
    v2_hz: float | None = None,                                         # 固有频率检索上界（Hz）；None 表示不设上限
    shift: float | None = None,                                         # Shift-Invert 谱变换偏移量（rad/s 平方）；None 自动选取（含刚体模态保护）
    coupled_mass: bool | None = None,                                   # 质量矩阵格式：True=一致质量，False=集中质量，None=遵循输入卡 PARAM,COUPMASS
    tol: float = 1e-6,                                                  # Lanczos 特征值求解收敛容差
    enable_local_rotation: bool = True,                                 # 是否对 (K, M) 同步执行节点局部输出坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用齐次 AutoSPC 约束奇异自由度；None 表示沿用输入文件配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异自由度判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与特征值求解（保证多核可复现）
    include_mass_matrix: bool = False,                                  # 是否在输出对象中附带捕获到的稀疏质量矩阵 M（便于用户自行检查）
    post_ops: Sequence[ModalPostOp] | None = None,                      # 单工况模态结果自定义后处理回调列表（仅 Eager 模式支持）
) -> Sol103Output | TracedValue:
    """运行标准白盒 SOL 103 实模态分析（同时支持 Eager 即时执行与 Portable 图冻结）。"""
    # 1. 判断是否处于图追踪模式，并初始化槽位前缀为 "sol103" 的语义化微算子管线
    is_trace_mode = get_active_tracer() is not None
    state_bag = None if is_trace_mode else StateBag()
    pipeline = SolPipeline(session, state_bag, slot_prefix="sol103")
    # 可选缓存列表：当 include_mass_matrix=True 时用于抓取一份只读质量矩阵 M
    captured_mass_matrices: list[CscMatrix] = []

    # 2. 定义单个工况的实模态求解体
    def solve_single_subcase(_subcase_id: int | None, _preload_subcase_id: int | None) -> Any:
        # 步骤 1：组装无载荷刚度矩阵 K 与质量矩阵 M（对称下三角存储）
        pipeline.assemble_stiffness_and_mass(
            deterministic=deterministic,
            coupled_mass=coupled_mass,
            captured_mass_matrices=captured_mass_matrices if include_mass_matrix else None,
        )
        # 步骤 2：对矩阵对 (K, M) 同步施加局部旋转、齐次 SPC/MPC 消元与 AutoSPC，保持广义特征值等价
        pipeline.apply_homogeneous_constraint_passes(
            companion_matrix_slot="mass",
            after_node="assemble_mass",
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        # 步骤 3：在约减自由度空间调用 Shift-Invert Lanczos 求解 K_red * φ_red = λ * M_red * φ_red
        pipeline.solve_eigenmodes(
            num_modes=num_modes,
            v1_hz=v1_hz,
            v2_hz=v2_hz,
            shift=shift,
            tol=tol,
            deterministic=deterministic,
            after_node="pass_auto_spc",
        )
        # 步骤 4：按逆序把约减振型 φ_red 恢复至全局物理自由度空间（含受约束自由度置零与局部坐标逆旋转）
        return pipeline.recover_physical_eigenmodes(mode="eigenmodes", after_node="solve_eigen")

    # 3. 执行多工况循环并将模态结果原子提交至会话
    committed_handle = pipeline.commit_subcases(
        solve_single_subcase,
        sol_type="sol_103",
        value_kind="sol103_result",
        subcases=subcases,
    )

    # 4. Trace 模式：挂载自定义后处理不可移植诊断节点并返回图句柄
    if is_trace_mode:
        return finalize_traced_post_ops(
            committed_handle,
            post_ops,
            reason="SOL 103 custom Python modal post-processing operator is Eager-only",
        )

    # 5. Eager 模式：读取强类型实模态结果，整理频率/特征值/残差摘要并运行自定义 post_ops
    assert state_bag is not None
    sol103_result = state_bag.get_sol103_result("sol103.result")
    subcase_results = sol103_result.subcases()
    return Sol103Output(
        result=sol103_result,
        frequencies_hz={
            subcase_id: subcase_result.frequencies_hz()
            for subcase_id, subcase_result in subcase_results.items()
        },
        eigenvalues={
            subcase_id: subcase_result.eigenvalues()
            for subcase_id, subcase_result in subcase_results.items()
        },
        max_residuals={
            subcase_id: subcase_result.max_eigen_residual
            for subcase_id, subcase_result in subcase_results.items()
        },
        mass_matrix=captured_mass_matrices[0] if captured_mass_matrices else None,
        custom_fields={
            subcase_id: produced_fields
            for subcase_id, subcase_result in subcase_results.items()
            if (produced_fields := run_post_ops(subcase_result, post_ops))
        },
    )


def trace_canonical_sol_103() -> str:
    """实时追踪标准 ``run_sol_103`` 序列，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_103", run_sol_103)


# 兼容简写别名
sol_103 = run_sol_103
