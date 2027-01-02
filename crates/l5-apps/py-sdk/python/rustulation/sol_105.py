"""标准白盒 SOL 105（线性屈曲特征值分析：``(K + λ * K_g) * φ = 0``）求解序列与用户范本。

采用 PyTorch 风格值传递数据流，两阶段屈曲求解一目了然：
- **阶段 A**：求解预载荷静力工况 ``K * u_static = f_preload``，获得单元初应力场 σ_0；
- **阶段 B**：由 σ_0 组装几何刚度矩阵 ``K_g``，求解临界失稳荷载因子 λ（``P_cr = λ * P_preload``）与屈曲模态 φ。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, Sol105Result
from ._sol_common import FieldHandle, SubcaseFlow, execute_subcase_sequence, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义屈曲后处理回调：接收单工况屈曲结果，返回衍生 FieldBuffer 场
BucklingPostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]


@dataclass
class Sol105Output:
    """Eager 模式下 ``run_sol_105`` 返回的结构化线性屈曲结果。"""

    result: Sol105Result                                                # 底层 Rust 屈曲总结果对象
    buckling_factors: dict[int, list[float]] = field(default_factory=dict)       # 各工况临界屈曲荷载因子 λ 列表
    preload_subcase_ids: dict[int, int] = field(default_factory=dict)            # 各屈曲工况关联的上游预载荷静力工况 ID
    max_residuals: dict[int, float] = field(default_factory=dict)                # 各工况最大特征值相对残差 ||(K + λ K_g)φ|| / ||Kφ||
    geom_stiffness_matrices: dict[int, CscMatrix] = field(default_factory=dict)  # 若 include_geom_stiffness=True，附带各工况 K_g
    custom_fields: dict[int, list[FieldBuffer]] = field(default_factory=dict)    # 用户 post_ops 生成的自定义衍生场


def run_sol_105(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的屈曲工况 ID 列表；None=全部屈曲工况
    num_modes: int | None = None,                                       # 提取的屈曲模态阶数；None=沿用输入卡 EIGB/EIGRL 设置
    v1: float | None = None,                                            # 屈曲特征值 λ 检索下界
    v2: float | None = None,                                            # 屈曲特征值 λ 检索上界
    shift: float | None = None,                                         # Shift-Invert 偏移值；None=自动选择
    tol: float = 1e-6,                                                  # 屈曲广义特征值求解收敛容差
    enable_local_rotation: bool = True,                                 # 是否对静力预载荷及 (K, K_g) 同步施加局部坐标系 CD 旋转
    enable_auto_spc: bool | None = None,                                # 是否启用 AutoSPC 约束奇异自由度；None=沿用输入配置
    auto_spc_tol: float = 1e-15,                                        # AutoSPC 奇异判定对角刚度容差
    deterministic: bool = True,                                         # 是否强制确定性装配与求解（保证多核可复现）
    include_geom_stiffness: bool = False,                               # 是否在输出对象中附带捕获到的稀疏几何刚度矩阵 K_g
    post_ops: Sequence[BucklingPostOp] | None = None,                   # 单工况屈曲结果自定义后处理回调（仅 Eager 支持）
) -> Sol105Output | TracedValue:
    """运行标准白盒 SOL 105 线性屈曲分析（Eager 即时执行与 Portable 图冻结同源）。"""
    preload_params = {
        "auto_spc_tol": auto_spc_tol,
        "enable_auto_spc": enable_auto_spc,
        "enable_local_rotation": enable_local_rotation,
        "use_preload_subcase": True,
    }

    # 核心两阶段屈曲求解流（纯值传递：stage="preload" 自动隔离预载荷阶段槽位与图节点）
    def solve_subcase(subcase: SubcaseFlow) -> FieldHandle:
        # 阶段 A：求解上游静力预载荷工况 K * u_static = f_preload，得到单元预应力场 σ_0
        preload_phys = subcase.assemble_stiffness(
            include_loads=True, deterministic=deterministic, stage="preload", extra_params=preload_params
        )
        preload_sys = preload_phys.rotate_local_frame(enabled=enable_local_rotation)
        preload_sys = preload_sys.apply_constraints("elimination")
        preload_sys = preload_sys.apply_auto_spc(enabled=enable_auto_spc, tol=auto_spc_tol)
        preload_u_red = preload_sys.solve_linear(solver="faer_llt", precond="identity", deterministic=deterministic)
        preload_u_phys = preload_sys.recover_displacement(preload_u_red)
        preload_result = preload_phys.recover_fields(
            preload_sys, preload_u_phys, smooth_stress=False, store_as_preload=True
        )

        # 阶段 B：基于 σ_0 组装几何刚度 K_g，对 (K, K_g) 同步约减并求解 (K + λ K_g) φ = 0
        physical = subcase.assemble_stiffness(include_loads=False, deterministic=deterministic, after=preload_result)
        geom_stiffness = physical.assemble_geometric_stiffness(preload_result)
        system = physical.apply_homogeneous_passes(
            companion=geom_stiffness,
            enable_local_rotation=enable_local_rotation,
            enable_auto_spc=enable_auto_spc,
            auto_spc_tol=auto_spc_tol,
        )
        buckling_eigen = system.solve_buckling(
            num_modes=num_modes, v1=v1, v2=v2, shift=shift, tol=tol, deterministic=deterministic
        )
        return system.recover_eigenmodes(buckling_eigen, mode="buckling_modes", preload=preload_result)

    return execute_subcase_sequence(
        session,
        solve_subcase,
        sol_type="sol_105",
        slot_prefix="sol105",
        value_kind="sol105_result",
        result_getter="get_sol105_result",
        subcases=subcases,
        selection="buckling",
        post_ops=post_ops,
        post_op_reason="SOL 105 custom Python buckling post-processing operator is Eager-only",
        capture_geom_stiffness=include_geom_stiffness,
        build_output=lambda result, subcase_results, custom_fields, runtime: Sol105Output(
            result=result,
            buckling_factors={subcase_id: subcase_result.buckling_factors() for subcase_id, subcase_result in subcase_results.items()},
            preload_subcase_ids={subcase_id: subcase_result.preload_subcase_id for subcase_id, subcase_result in subcase_results.items()},
            max_residuals={subcase_id: subcase_result.max_eigen_residual for subcase_id, subcase_result in subcase_results.items()},
            geom_stiffness_matrices=runtime.captured_geom_stiffness,
            custom_fields=custom_fields,
        ),
    )


def trace_canonical_sol_105() -> str:
    """实时追踪标准 ``run_sol_105``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_105", run_sol_105)


sol_105 = run_sol_105
