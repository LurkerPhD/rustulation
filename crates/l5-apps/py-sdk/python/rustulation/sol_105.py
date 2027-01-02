"""标准白盒 SOL 105（线性屈曲特征值分析：``(K + λ * K_g) * φ = 0``）求解序列与用户范本。

本序列清晰呈现经典的两阶段特征值屈曲求解流程：
- **阶段 A（静力预载荷求解）**：先按静力工况求解 ``K * u_static = f_preload`` 并恢复单元应力场 σ_0；
- **阶段 B（几何刚度与屈曲特征值）**：由预应力 σ_0 组装几何刚度矩阵 ``K_g(u_static)``，对
  ``(K, K_g)`` 同步施加齐次约束消元，求解临界失稳荷载因子 λ（``P_cr = λ * P_preload``）与屈曲模态 φ。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol105Result, StateBag
from ._sol_common import (
    SolPipeline,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
)
from .trace import TracedValue, get_active_tracer

# 用户自定义屈曲后处理回调类型：接收单工况屈曲结果，返回自定义衍生场
BucklingPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol105Output:
    """Eager 模式下 ``run_sol_105`` 返回的结构化线性屈曲求解结果。"""

    result: Sol105Result                                                # 底层 Rust 屈曲总结果对象（含全部屈曲模态与预应力参考信息）
    buckling_factors: dict[int, list[float]] = field(                   # 各工况临界屈曲荷载因子 λ 列表：{工况ID: [λ1, λ2, ...]}
        default_factory=dict
    )
    preload_subcase_ids: dict[int, int] = field(                        # 各屈曲工况对应的上游静力预载荷工况 ID 映射
        default_factory=dict
    )
    max_residuals: dict[int, float] = field(                            # 各工况最大屈曲特征值残差 ||(K + λ K_g)φ|| / ||Kφ||
        default_factory=dict
    )
    geom_stiffness_matrices: dict[int, CscMatrix] = field(              # 若 include_geom_stiffness=True，附带各工况几何刚度矩阵 K_g
        default_factory=dict
    )
    custom_fields: dict[int, list[FieldBuffer]] = field(                # 用户 post_ops 生成的自定义衍生场：{工况ID: [FieldBuffer]}
        default_factory=dict
    )


def run_sol_105(
    session: Session | TracedValue,                                     # 求解会话对象（Eager 传入 Session；Trace 传入工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定要求解的屈曲工况 ID 列表；None 表示全部屈曲工况
    num_modes: int | None = None,                                       # 需提取的屈曲模态阶数；None 表示沿用输入卡 EIGB / EIGRL 设置
    v1: float | None = None,                                            # 屈曲特征值 λ 检索下界；None 表示不设下限
    v2: float | None = None,                                            # 屈曲特征值 λ 检索上界；None 表示不设上限
    shift: float | None = None,                                         # Shift-Invert 偏移值；None 自动选择
    tol: float = 1e-6,                                                  # 屈曲广义特征值求解收敛容差
    enable_local_rotation: bool = True,                                 # 是否对静力预载荷及 (K, K_g) 同步施加节点局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否自动约束零刚度奇异自由度；None 表示沿用输入文件配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异自由度判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与求解（保证多核可复现）
    include_geom_stiffness: bool = False,                               # 是否在输出对象中附带捕获到的稀疏几何刚度矩阵 K_g
    post_ops: Sequence[BucklingPostOp] | None = None,                   # 单工况屈曲结果自定义后处理回调列表（仅 Eager 模式支持）
) -> Sol105Output | TracedValue:
    """运行标准白盒 SOL 105 线性屈曲分析（同时支持 Eager 即时执行与 Portable 图冻结）。"""
    # 1. 判断是否处于图追踪模式，并初始化槽位前缀为 "sol105" 的语义化微算子管线
    is_trace_mode = get_active_tracer() is not None
    state_bag = None if is_trace_mode else StateBag()
    pipeline = SolPipeline(session, state_bag, slot_prefix="sol105")
    # 可选缓存字典：当 include_geom_stiffness=True 时按工况 ID 保存几何刚度矩阵 K_g
    captured_geom_stiffness: dict[int, CscMatrix] = {}

    # 2. 定义单个屈曲工况的两阶段白盒求解体
    def solve_single_subcase(subcase_id: int | None, _preload_subcase_id: int | None) -> Any:
        # ======================== 阶段 A：静力预载荷求解 ========================
        # 步骤 A1：按上游预载荷静力工况（STATSUB）组装刚度矩阵 K 与外载荷向量 f_preload
        pipeline.assemble_linear_stiffness(
            params={
                "auto_spc_tol": auto_spc_tol,
                "deterministic": deterministic,
                "enable_auto_spc": enable_auto_spc,
                "enable_local_rotation": enable_local_rotation,
                "include_loads": True,
                "storage": "SymmetricLower",
                "use_preload_subcase": True,
            },
            output_slot="preload_physical",
            node_id="preload_assemble_linear",
            after_node=None,
        )
        # 步骤 A2：将预载荷静力系统旋转至节点局部坐标系 CD
        pipeline.apply_local_frame_rotation(
            enabled=enable_local_rotation,
            physical_slot="preload_physical",
            algebraic_slot="preload_algebraic",
            node_id="preload_pass_local_rotation",
            after_node="preload_assemble_linear",
        )
        # 步骤 A3：施加预载荷工况的 SPC/MPC 约束精确消元
        pipeline.apply_boundary_constraints(
            method="elimination",
            physical_slot="preload_physical",
            algebraic_slot="preload_algebraic",
            node_id="preload_pass_constraint",
            after_node="preload_pass_local_rotation",
        )
        # 步骤 A4：对预载荷静力系统施加 AutoSPC
        pipeline.apply_auto_spc(
            enabled=enable_auto_spc,
            tol=auto_spc_tol,
            physical_slot="preload_physical",
            algebraic_slot="preload_algebraic",
            node_id="preload_pass_auto_spc",
            after_node="preload_pass_constraint",
        )
        # 步骤 A5：采用对称 Cholesky 直接分解求解预载荷静力位移 u_red
        pipeline.solve_linear_system(
            params={"deterministic": deterministic, "precond": "identity", "solver": "faer_llt"},
            physical_slot="preload_physical",
            algebraic_slot="preload_algebraic",
            solution_slot="preload_solution",
            node_id="preload_solve_linear",
            after_node="preload_pass_auto_spc",
        )
        # 步骤 A6：逆序恢复全局物理预载荷位移 u_static
        pipeline.recover_physical_displacements(
            algebraic_slot="preload_algebraic",
            solution_slot="preload_solution",
            output_slot="preload_u_phys",
            node_id="preload_recover_passes",
            after_node="preload_solve_linear",
        )
        # 步骤 A7：恢复预载荷单元应力场 σ_0 并标记存入预应力基底槽位 preload_result
        pipeline.recover_reactions_and_stresses(
            smooth_stress=False,
            store_as_preload=True,
            physical_slot="preload_physical",
            algebraic_slot="preload_algebraic",
            u_phys_slot="preload_u_phys",
            output_slot="preload_result",
            node_id="preload_recover_fields",
            after_node="preload_recover_passes",
        )

        # ======================== 阶段 B：几何刚度与屈曲模态求解 ========================
        # 步骤 B1：按当前屈曲工况约束组装无载荷线弹性刚度矩阵 K
        pipeline.assemble_linear_stiffness(
            params={"deterministic": deterministic, "include_loads": False, "storage": "SymmetricLower"},
            output_slot="physical",
            node_id="assemble_linear",
            after_node="preload_recover_fields",
        )
        # 步骤 B2：根据阶段 A 得到的预应力场 σ_0 组装几何（初应力）刚度矩阵 K_g(u_static)
        pipeline.assemble_geometric_stiffness(
            preload_result_slot="preload_result",
            output_slot="geom_stiffness",
            after_node="assemble_linear",
        )
        # 若用户请求返回几何刚度矩阵 K_g，在 Eager 模式下立即从 StateBag 捕获只读句柄
        if not is_trace_mode and include_geom_stiffness and subcase_id is not None:
            assert state_bag is not None
            captured_geom_stiffness[subcase_id] = state_bag.get_matrix("sol105.geom_stiffness")

        # 步骤 B3：对矩阵对 (K, K_g) 同步施加局部旋转、齐次约束消元与 AutoSPC
        pipeline.apply_homogeneous_constraint_passes(
            companion_matrix_slot="geom_stiffness",
            after_node="assemble_geom_stiffness",
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        # 步骤 B4：求解屈曲广义特征值问题 (K_red + λ * K_g,red) * φ_red = 0
        pipeline.solve_buckling_eigenmodes(
            num_modes=num_modes,
            v1=v1,
            v2=v2,
            shift=shift,
            tol=tol,
            deterministic=deterministic,
            after_node="pass_auto_spc",
        )
        # 步骤 B5：逆变换还原全局物理屈曲振型，并关联预载荷工况元数据
        return pipeline.recover_physical_eigenmodes(
            mode="buckling_modes",
            preload_result_slot="preload_result",
            after_node="solve_eigen",
        )

    # 3. 仅筛选屈曲类型工况执行上述两阶段求解体，并原子提交至会话
    committed_handle = pipeline.commit_subcases(
        solve_single_subcase,
        sol_type="sol_105",
        value_kind="sol105_result",
        subcases=subcases,
        selection="buckling",
    )

    # 4. Trace 模式：挂载自定义后处理不可移植诊断节点并返回图句柄
    if is_trace_mode:
        return finalize_traced_post_ops(
            committed_handle,
            post_ops,
            reason="SOL 105 custom Python buckling post-processing operator is Eager-only",
        )

    # 5. Eager 模式：读取强类型屈曲结果，汇总临界荷载因子与残差并运行自定义 post_ops
    assert state_bag is not None
    sol105_result = state_bag.get_sol105_result("sol105.result")
    subcase_results = sol105_result.subcases()
    return Sol105Output(
        result=sol105_result,
        buckling_factors={
            subcase_id: subcase_result.buckling_factors()
            for subcase_id, subcase_result in subcase_results.items()
        },
        preload_subcase_ids={
            subcase_id: subcase_result.preload_subcase_id
            for subcase_id, subcase_result in subcase_results.items()
        },
        max_residuals={
            subcase_id: subcase_result.max_eigen_residual
            for subcase_id, subcase_result in subcase_results.items()
        },
        geom_stiffness_matrices=captured_geom_stiffness,
        custom_fields={
            subcase_id: produced_fields
            for subcase_id, subcase_result in subcase_results.items()
            if (produced_fields := run_post_ops(subcase_result, post_ops))
        },
    )


def trace_canonical_sol_105() -> str:
    """实时追踪标准 ``run_sol_105`` 序列，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_105", run_sol_105)


# 兼容简写别名
sol_105 = run_sol_105
