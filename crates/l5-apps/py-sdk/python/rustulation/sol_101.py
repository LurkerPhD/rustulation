"""标准白盒 SOL 101（线性静力学：``K * u = f``）求解序列与用户范本。

本文件完全独立自治（所有 SOL 101 专属步骤——事务审计、节点应力磨平、VTU 导出——均明文位于本文件），
同时采用 PyTorch 风格值传递数据流，支持 Eager 即时求解与一键冻结为 ``sol_101.workflow.json``。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ._native import FieldBuffer, RustulationError, Session, Sol101Result
from ._sol_common import FieldHandle, SubcaseFlow, WorkflowFlow, collect_post_ops, trace_canonical_sequence
from .trace import TracedValue

# 用户自定义后处理回调：接收单工况静力结果，返回额外衍生场 FieldBuffer（或场列表/None）
PostOp = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
# 用户自定义代数变换回调对：(forward(AlgebraicSystem), recover(u_red[, token]))
CustomPassHook = tuple[Callable[..., Any], Callable[..., Any]]


@dataclass
class Sol101Output:
    """Eager 模式下 ``run_sol_101`` 返回的结构化静力学结果。"""

    result: Sol101Result                                                # 底层 Rust 静力总结果（含全部工况的位移/反力/高斯点应力）
    smoothed_stresses: dict[int, dict[int, FieldBuffer]] = field(       # 节点磨平应力：{工况ID: {属性组ID: 节点应力场}}
        default_factory=dict
    )
    custom_fields: dict[int, list[FieldBuffer]] = field(                # 用户 post_ops 产出的衍生场：{工况ID: [FieldBuffer]}
        default_factory=dict
    )
    equilibrium: dict[int, dict[str, Any]] = field(                     # 各工况整体力平衡与约束残差校验报告
        default_factory=dict
    )
    vtu_export: dict[str, Any] | None = None                            # 若指定了 export_vtu_dir，记录导出的 VTU/PVD 清单


def run_sol_101(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    *,
    subcases: list[int] | None = None,                                  # 指定求解的工况 ID 列表；None=全部工况
    constraint: str = "elimination",                                    # 约束法："elimination"（精确消元）| "penalty"（罚函数）| "lagrange"（拉格朗日乘子）
    penalty_alpha: float = 1e8,                                         # 罚函数刚度系数（仅 penalty 模式生效）
    penalty_cond_warn: float = 1e10,                                    # 罚函数条件数告警阈值
    solver: str = "faer_llt",                                           # 线性求解器（"faer_llt"/"faer_ldlt"/"faer_lu"/"pcg"/"gmres"/"auto"）
    precond: str = "identity",                                          # 迭代求解器预条件子（"identity"/"jacobi"/"ilu0"/"amg"；直接法忽略）
    tol: float = 1e-10,                                                 # 迭代求解器相对残差收敛容差
    max_iters: int = 1000,                                              # 迭代求解器最大迭代步数
    restart: int = 50,                                                  # GMRES 重启维度
    deterministic: bool = False,                                        # 是否强制确定性执行（True 保证多核位级可复现）
    enable_local_rotation: bool = True,                                 # 是否将矩阵与载荷旋转至节点局部输出坐标系 CD
    enable_auto_spc: bool = False,                                      # 是否启用 AutoSPC 自动约束零刚度奇异自由度
    auto_spc_tol: float = 1e-12,                                        # AutoSPC 判定奇异的对角刚度容差
    enable_scaling: bool = False,                                       # 是否启用矩阵行列平衡缩放（改善病态条件数）
    enable_reordering: bool = False,                                    # 是否启用降填充自由度重排（RCM/AMD）
    expand_symmetry: bool | None = None,                                # 是否展开对称下三角矩阵为全存储；None=按求解器自动判断
    custom_passes: Sequence[CustomPassHook] | None = None,              # 线性求解前插入的自定义 Python 代数 Pass（仅 Eager 支持）
    smooth_stress: bool = True,                                         # 是否将单元高斯点应力按属性组外推磨平至节点
    smoothing_method: str = "element_property",                         # 节点应力磨平算法名称
    per_property_group: bool = True,                                    # 是否按属性/材料组独立磨平（避免跨材料界面虚假平均）
    post_ops: Sequence[PostOp] | None = None,                           # 工况结束后运行的用户自定义后处理回调列表（仅 Eager 支持）
    export_vtu_dir: str | Path | None = None,                           # 若指定目录路径，自动导出 ParaView 可读 VTU/PVD
    branch_id: str = "main",                                            # VTU 导出记录所属快照分支名
) -> Sol101Output | TracedValue:
    """运行标准白盒 SOL 101 线性静力学序列（Eager 即时执行与 Portable 图冻结同源）。"""
    # 校验约束方法名，提前阻断拼写错误
    constraint_method = constraint.strip().lower()
    if constraint_method not in ("elimination", "penalty", "lagrange"):
        raise ValueError(f"未知约束方法 {constraint!r}（仅支持 'elimination'、'penalty' 或 'lagrange'）")

    # 汇总静力求解配置，并初始化通用工作流上下文（自动识别 Eager 或 Trace 模式）
    solver_config = dict(
        constraint=constraint_method, penalty_alpha=penalty_alpha, penalty_cond_warn=penalty_cond_warn,
        solver=solver, precond=precond, tol=tol, max_iters=max_iters, restart=restart,
        deterministic=deterministic, enable_local_rotation=enable_local_rotation,
        enable_auto_spc=enable_auto_spc, auto_spc_tol=auto_spc_tol,
        enable_scaling=enable_scaling, enable_reordering=enable_reordering,
    )
    assembly_params = {**solver_config, "inherit_case_autospc": True, "respect_session_configs": False}
    flow = WorkflowFlow(session, slot_prefix="sol101")

    # SOL 101 事务审计：开启单调递增 attempt_id，确保数值失败不污染已提交快照
    attempt_id, resolved_subcase_ids = 0, []
    if not flow.is_trace_mode:
        assert isinstance(session, Session) and flow.state_bag is not None
        resolved_subcase_ids = [
            subcase_id for subcase_id, _ in session.resolve_subcase_iterations(subcases=subcases, selection="all")
        ]
        attempt_id = session.begin_sol101_attempt(flow.state_bag, subcases=subcases, **solver_config)

    # 核心静力学求解流（纯值传递：输入上一个对象 -> 输出下一个对象，逆变换自动压栈）
    def solve_subcase(subcase: SubcaseFlow) -> FieldHandle:
        # 1. 组装物理空间刚度矩阵 K 与外载荷 f_ext（含约束与局部坐标系定义）
        physical = subcase.assemble_stiffness(include_loads=True, deterministic=deterministic, extra_params=assembly_params)
        # 2. 代数变换 Pass 链：局部旋转 -> 约束消元 -> AutoSPC -> 缩放 -> 重排 -> 格式展开 -> 自定义 Pass
        system = physical.rotate_local_frame(enabled=enable_local_rotation)
        system = system.apply_constraints(constraint_method, penalty_alpha=penalty_alpha, penalty_cond_warn=penalty_cond_warn)
        system = system.apply_auto_spc(enabled=enable_auto_spc, tol=auto_spc_tol)
        system = system.scale(enabled=enable_scaling)
        system = system.reorder(enabled=enable_reordering)
        system = system.expand_symmetry(enabled=expand_symmetry, solver=solver)
        system = system.apply_custom_passes(custom_passes, reason="SOL 101 custom Python algebraic pass is Eager-only")
        # 3. 求解约减线性方程组 K_red * u_red = f_red（直接法跨同刚度工况自动复用分解因子）
        u_reduced = system.solve_linear(
            solver=solver, precond=precond, tol=tol, max_iters=max_iters, restart=restart, deterministic=deterministic
        )
        # 4. 按逆序还原全局物理位移 u_phys，并计算支座反力、单元高斯点应力与整体验算力平衡
        u_physical = system.recover_displacement(u_reduced)
        return physical.recover_fields(system, u_physical, smooth_stress=smooth_stress)

    # 5. 遍历目标工况执行求解体并原子提交（失败时写入 SOL 101 事务审计记录）
    try:
        committed = flow.run_subcases(
            solve_subcase, sol_type="sol_101", value_kind="sol101_result", subcases=subcases, attempt_id=attempt_id
        )
    except RustulationError as error:
        if not flow.is_trace_mode:
            assert isinstance(session, Session)
            session.record_sol101_attempt_failure(
                attempt_id,
                resolved_subcase_ids,
                getattr(error, "code", "NUMERICAL_FAILURE"),
                getattr(error, "message", str(error)),
                **solver_config,
            )
        raise

    # 6. 按属性组将单元高斯点应力磨平至节点（正式 DAG 节点 io.smooth_stresses）
    if smooth_stress:
        committed = committed.smooth_stresses(method=smoothing_method, per_property_group=per_property_group)

    # 7. Trace 冻结路径：挂载后处理诊断与可选 VTU 导出节点并返回图句柄
    committed = committed.record_post_ops_if_tracing(
        post_ops, reason="SOL 101 custom Python post-processing operator is Eager-only"
    )
    if flow.is_trace_mode:
        if export_vtu_dir is not None:
            committed = committed.export_vtu_traced(export_vtu_dir, branch_id=branch_id, include_smoothed=smooth_stress)
        return committed.traced_value

    # 8. Eager 收尾：读取静力结果、运行自定义 post_ops 并执行可选 VTU 导出
    assert flow.state_bag is not None
    sol101_result = flow.state_bag.get_sol101_result("sol101.result", include_smoothed=smooth_stress)
    subcase_results = sol101_result.subcases()
    custom_fields = collect_post_ops(subcase_results, post_ops)
    vtu_export = (
        committed.export_vtu_eager(
            export_vtu_dir,
            branch_id=branch_id,
            include_smoothed=smooth_stress,
            subcase_ids=sol101_result.subcase_ids,
            extra_fields_by_subcase=custom_fields,
        )
        if export_vtu_dir is not None
        else None
    )
    return Sol101Output(
        result=sol101_result,
        smoothed_stresses=flow.state_bag.get_smoothed_stresses("sol101.smoothed", "sol101.result") if smooth_stress else {},
        custom_fields=custom_fields,
        equilibrium={subcase_id: subcase_result.equilibrium() for subcase_id, subcase_result in subcase_results.items()},
        vtu_export=vtu_export,
    )


def trace_canonical_sol_101() -> str:
    """实时追踪标准 ``run_sol_101``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_101", run_sol_101)


sol_101 = run_sol_101
