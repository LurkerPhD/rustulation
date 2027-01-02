"""标准白盒 SOL 101（线性静力学：``K * u = f``）求解序列与用户二次开发范本。

本文件既是 Rustulation 的内置线性静力学标准序列，也是用户编写自定义求解流程的推荐范本：
1. **即时执行（Eager）**：直接传入 ``Session``，每一步立即调用底层 Rust 微算子计算。
2. **图追踪冻结（Trace -> Portable）**：放入 ``trace_workflow`` 上下文中运行，可一键冻结为
   ``crates/l4-methods/control/workflows/sol_101.workflow.json``，供无 Python 环境的纯 Rust 运行时回放。

求解步骤与 NASTRAN DMAP 逻辑一一对应：
  装配刚度/载荷 -> 局部坐标系旋转 -> SPC/MPC 约束消元 -> AutoSPC -> 矩阵平衡缩放
  -> 自由度重排 -> 对称格式展开 -> 线性方程组求解 -> 逆序物理位移恢复 -> 反力/应力/平衡校验
  -> 事务提交 -> 节点应力磨平 -> 可选 VTU 导出
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ._native import FieldBuffer, RustulationError, Session, Sol101Result, StateBag
from ._sol_common import (
    SolPipeline,
    apply_custom_algebraic_passes,
    finalize_traced_post_ops,
    run_post_ops,
    trace_canonical_sequence,
    unwind_custom_algebraic_passes,
)
from .trace import TracedValue, get_active_tracer

# 用户自定义后处理回调类型：接收单工况静力结果，返回额外生成的 FieldBuffer 场（或场列表/None）
PostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
# 用户自定义代数变换回调对：(前向变换函数 forward(AlgebraicSystem), 逆向恢复函数 recover(u_red[, token]))
CustomPassHook = tuple[Callable[..., Any], Callable[..., Any]]


@dataclass
class Sol101Output:
    """Eager 模式下 ``run_sol_101`` 返回的结构化静力学求解结果。"""

    result: Sol101Result                                                # 底层 Rust 静力总结果对象（含全部工况的位移/反力/应力）
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = field(       # 节点磨平应力：按 {工况ID: {属性组ID: 节点应力场}} 组织
        default_factory=dict
    )
    custom_fields: dict[int, list[FieldBuffer]] = field(                # 用户 post_ops 生成的自定义衍生场：按 {工况ID: [FieldBuffer]} 组织
        default_factory=dict
    )
    equilibrium: dict[int, dict[str, Any]] = field(                     # 各工况整体力平衡与约束残差校验报告：{工况ID: 平衡诊断字典}
        default_factory=dict
    )
    vtu_export: dict[str, Any] | None = None                            # 若指定了 export_vtu_dir，记录导出的 VTU/PVD 文件清单


def run_sol_101(
    session: Session | TracedValue,                                     # 求解会话对象（Eager 传入 Session；Trace 传入工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定要求解的工况 ID 列表；None 表示求解输入文件中的全部工况
    constraint: str = "elimination",                                    # 约束处理策略："elimination"（精确消元）| "penalty"（罚函数）| "lagrange"（拉格朗日乘子）
    penalty_alpha: float = 1e8,                                         # 罚函数法刚度放大系数（仅 constraint="penalty" 时生效）
    penalty_cond_warn: float = 1e10,                                    # 罚函数法矩阵条件数告警阈值（超过则记录病态告警）
    solver: str = "faer_llt",                                           # 线性方程组求解器（如 "faer_llt"/"faer_ldlt"/"faer_lu"/"pcg"/"gmres"/"auto"）
    precond: str = "identity",                                          # 迭代求解器预条件子（如 "identity"/"jacobi"/"ilu0"/"amg"；直接法忽略）
    tol: float = 1e-10,                                                 # 迭代求解器相对残差收敛容差
    max_iters: int = 1000,                                              # 迭代求解器最大允许迭代步数
    restart: int = 50,                                                  # GMRES 重启维度（仅 solver="gmres" 时生效）
    deterministic: bool = False,                                        # 是否强制确定性执行顺序（True 保证多线程结果位级可复现）
    enable_local_rotation: bool = True,                                 # 是否将全局矩阵与载荷旋转至节点局部输出坐标系 CD
    enable_auto_spc: bool = False,                                      # 是否启用 AutoSPC 自动约束零刚度奇异自由度（如壳单元钻孔自由度）
    auto_spc_tol: float = 1e-12,                                        # AutoSPC 判定自由度奇异的对角刚度阈值
    enable_scaling: bool = False,                                       # 是否启用矩阵行列平衡缩放（改善刚度悬殊模型的条件数）
    enable_reordering: bool = False,                                    # 是否启用降填充自由度重排（RCM/AMD，减少稀疏分解内存占用）
    expand_symmetry: bool | None = None,                                # 是否展开对称下三角矩阵为全存储；None 表示根据求解器类型自动决策
    custom_passes: Sequence[CustomPassHook] | None = None,              # 插入到线性求解前的自定义 Python 代数 Pass 列表（仅 Eager 模式支持）
    smooth_stress: bool = True,                                         # 是否将单元高斯点应力外推磨平至节点（便于云图绘制）
    smoothing_method: str = "element_property",                         # 节点应力磨平算法（默认按单元属性组加权平均）
    per_property_group: bool = True,                                    # 是否按材料/属性组隔离磨平（避免跨材料边界虚假平均应力）
    post_ops: Sequence[PostOp] | None = None,                           # 工况求解完成后运行的用户自定义后处理函数列表（仅 Eager 模式支持）
    export_vtu_dir: str | Path | None = None,                           # 若指定目录路径，自动导出 ParaView 可读的 VTU/PVD 结果文件
    branch_id: str = "main",                                            # VTU 导出记录所关联的快照树分支名称
) -> Sol101Output | TracedValue:
    """运行标准白盒 SOL 101 线性静力学分析（同时支持 Eager 即时执行与 Portable 图冻结）。"""
    # 1. 校验并规范化约束策略名称，避免拼写错误潜伏到深层算子
    constraint_method = constraint.strip().lower()
    if constraint_method not in ("elimination", "penalty", "lagrange"):
        raise ValueError(
            f"未知约束方法 {constraint!r}（仅支持 'elimination'、'penalty' 或 'lagrange'）"
        )

    # 2. 判断当前是否处于图追踪（Trace）模式：Trace 模式下不分配真实内存容器 StateBag
    is_trace_mode = get_active_tracer() is not None
    state_bag = None if is_trace_mode else StateBag()
    # 创建命名空间前缀为 "sol101" 的语义化微算子管线（StateBag 槽位形如 sol101.physical）
    pipeline = SolPipeline(session, state_bag, slot_prefix="sol101")

    # 3. 汇总当前静力求解配置字典，既供装配算子读取，也用于事务失败审计记录
    solver_config: dict[str, Any] = {
        "constraint": constraint_method,
        "penalty_alpha": penalty_alpha,
        "penalty_cond_warn": penalty_cond_warn,
        "solver": solver,
        "precond": precond,
        "tol": tol,
        "max_iters": max_iters,
        "restart": restart,
        "deterministic": deterministic,
        "enable_local_rotation": enable_local_rotation,
        "enable_auto_spc": enable_auto_spc,
        "auto_spc_tol": auto_spc_tol,
        "enable_scaling": enable_scaling,
        "enable_reordering": enable_reordering,
    }

    # 4. 在 Eager 模式下开启单调递增的事务尝试（attempt_id），确保求解失败不会污染已提交快照
    attempt_id = 0
    resolved_subcase_ids: list[int] = []
    if not is_trace_mode:
        assert isinstance(session, Session) and state_bag is not None
        # 解析本次实际要运行的工况 ID 顺序
        resolved_subcase_ids = [
            subcase_id
            for subcase_id, _ in session.resolve_subcase_iterations(subcases=subcases, selection="all")
        ]
        # 注册本次 SOL 101 事务上下文
        attempt_id = session.begin_sol101_attempt(state_bag, subcases=subcases, **solver_config)

    # 5. 定义单个工况的完整白盒有限元求解体（多工况循环时自动跨工况复用刚度分解缓存）
    def solve_single_subcase(_subcase_id: int | None, _preload_subcase_id: int | None) -> Any:
        # 步骤 1：组装物理空间刚度矩阵 K、外载荷向量 f_ext、约束集与局部坐标系（下三角对称存储）
        pipeline.assemble_linear_stiffness(
            params={
                **solver_config,
                "include_loads": True,
                "inherit_case_autospc": True,
                "respect_session_configs": False,
                "storage": "SymmetricLower",
            },
            output_slot="physical",
            node_id="assemble_linear",
            after_node=None,
        )

        # 步骤 2：依次施加可逆代数变换 Pass 链（每一步都会把逆变换自动压入 RecoveryStack）
        # 2a. 将刚度矩阵与载荷旋转到节点局部输出坐标系 CD
        pipeline.apply_local_frame_rotation(enabled=enable_local_rotation)
        # 2b. 施加单点约束 SPC 与多点约束 MPC/RBE2/RBE3/*TIE，约减或增广方程组
        pipeline.apply_boundary_constraints(
            method=constraint_method,
            penalty_alpha=penalty_alpha,
            penalty_cond_warn=penalty_cond_warn,
        )
        # 2c. 自动识别并约束零刚度奇异自由度（AutoSPC）
        pipeline.apply_auto_spc(enabled=enable_auto_spc, tol=auto_spc_tol)
        # 2d. 对约减后矩阵执行行列平衡缩放，降低条件数
        pipeline.apply_matrix_scaling(enabled=enable_scaling)
        # 2e. 执行自由度降填充重排（RCM/AMD），压缩稀疏分解填充元
        pipeline.apply_dof_reordering(enabled=enable_reordering)
        # 2f. 若目标求解器不支持下三角对称格式（如 LU/GMRES），自动展开为完整稀疏存储
        pipeline.expand_symmetric_storage(enabled=expand_symmetry, solver=solver)

        # 步骤 2g（可选）：执行用户注入的 Python 自定义代数 Pass（仅 Eager 可执行）
        last_algebraic_node, custom_unwind_stack = apply_custom_algebraic_passes(
            state_bag,
            pipeline.slot("algebraic"),
            custom_passes,
            after_node="pass_expand_symmetry",
            reason="SOL 101 custom Python algebraic pass is Eager-only",
        )

        # 步骤 3：求解约减线性方程组 K_red * u_red = f_red（直接法跨同刚度工况自动复用分解因子）
        pipeline.solve_linear_system(
            params={
                "deterministic": deterministic,
                "max_iters": max_iters,
                "precond": precond,
                "restart": restart,
                "solver": solver,
                "tol": tol,
            },
            after_node=last_algebraic_node,
        )

        # 步骤 4：按严格后进先出（LIFO）顺序回放逆变换，还原全局物理位移与完整力学场
        # 4a. 先回放用户自定义代数 Pass 的逆向恢复回调
        unwind_custom_algebraic_passes(state_bag, pipeline.slot("solution"), custom_unwind_stack)
        # 4b. 回放内置 Pass 栈逆变换（重排/缩放/AutoSPC/约束/局部旋转），得到全局物理位移 u_phys
        pipeline.recover_physical_displacements()
        # 4c. 基于 u_phys 计算支座反力、高斯点应力应变、约束残差与整体验算力平衡
        return pipeline.recover_reactions_and_stresses(smooth_stress=smooth_stress, store_as_preload=False)

    # 6. 遍历所有目标工况执行求解体，并将校验通过的工况结果原子提交至会话
    try:
        current_handle = pipeline.commit_subcases(
            solve_single_subcase,
            sol_type="sol_101",
            value_kind="sol101_result",
            subcases=subcases,
            attempt_id=attempt_id,
        )
    except RustulationError as error:
        # 若 Eager 模式下任一工况发生数值失败，把结构化错误码写入事务审计表后再向上抛出
        if not is_trace_mode:
            assert isinstance(session, Session)
            session.record_sol101_attempt_failure(
                attempt_id,
                resolved_subcase_ids,
                getattr(error, "code", "NUMERICAL_FAILURE"),
                getattr(error, "message", str(error)),
                **solver_config,
            )
        raise

    # 7. 若启用应力磨平，按属性组将单元高斯点应力外推磨平至节点
    if smooth_stress:
        current_handle = pipeline.smooth_nodal_stresses(
            method=smoothing_method,
            per_property_group=per_property_group,
            after_handle=current_handle,
        )

    # 8. Trace 模式收尾：挂载自定义后处理校验节点与可选 VTU 导出节点，返回最终图句柄
    if is_trace_mode:
        current_handle = finalize_traced_post_ops(
            current_handle,
            post_ops,
            reason="SOL 101 custom Python post-processing operator is Eager-only",
        )
        if export_vtu_dir is not None:
            current_handle = pipeline.export_vtu_results(
                output_dir=str(export_vtu_dir),
                branch_id=branch_id,
                include_smoothed=smooth_stress,
                after_handle=current_handle,
            )
        return current_handle

    # 9. Eager 模式收尾：从 StateBag 读取强类型结果，运行用户自定义 post_ops 并执行可选 VTU 导出
    assert isinstance(session, Session) and state_bag is not None
    sol101_result = state_bag.get_sol101_result("sol101.result", include_smoothed=smooth_stress)
    subcase_results = sol101_result.subcases()
    custom_fields_by_subcase = {
        subcase_id: produced_fields
        for subcase_id, subcase_result in subcase_results.items()
        if (produced_fields := run_post_ops(subcase_result, post_ops))
    }

    # 若指定了导出目录：有自定义场时逐工况附带额外场导出，否则直接走注册算子批量导出
    vtu_export_report: dict[str, Any] | None = None
    if export_vtu_dir is not None:
        if custom_fields_by_subcase:
            exported_subcase_reports = [
                session.export_vtu(
                    str(export_vtu_dir),
                    subcase_id=subcase_id,
                    branch_id=branch_id,
                    step_id=0,
                    include_smoothed=smooth_stress,
                    extra_fields=custom_fields_by_subcase.get(subcase_id),
                )
                for subcase_id in sol101_result.subcase_ids
            ]
            vtu_export_report = (
                exported_subcase_reports[-1]
                if len(exported_subcase_reports) == 1
                else {"subcases": exported_subcase_reports}
            )
        else:
            vtu_export_report = pipeline.export_vtu_results(
                output_dir=str(export_vtu_dir),
                branch_id=branch_id,
                include_smoothed=smooth_stress,
                after_handle=None,
            )

    # 组装并返回结构化 SOL 101 输出对象
    return Sol101Output(
        result=sol101_result,
        smoothed_stresses=(
            state_bag.get_smoothed_stresses("sol101.smoothed", "sol101.result") if smooth_stress else {}
        ),
        custom_fields=custom_fields_by_subcase,
        equilibrium={
            subcase_id: subcase_result.equilibrium()
            for subcase_id, subcase_result in subcase_results.items()
        },
        vtu_export=vtu_export_report,
    )


def trace_canonical_sol_101() -> str:
    """实时追踪标准 ``run_sol_101`` 序列，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_101", run_sol_101)


# 兼容简写别名
sol_101 = run_sol_101
