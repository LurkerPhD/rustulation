"""标准白盒 SOL 106（材料与几何非线性增量静力学）求解序列与用户范本。

本文件完全独立自治（纯 Rust 非线性循环算子、步进器与收敛回调均明文位于本文件）：
- **默认 / Trace 模式**：直接调用 ``solver.nonlinear_loop`` 与原子提交（支持一键冻结为 ``sol_106.workflow.json``）；
- **Eager 白盒回调模式**（传入 ``on_step_converged``）：在 Python 端逐载荷增量步推进 ``Sol106Stepper``，
  仅在牛顿收敛时提交材料塑性状态，发散时自动回滚并折半重试。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import FieldBuffer, RustulationError, Session, Sol106Result, Sol106Stepper
from ._sol_common import WorkflowFlow, trace_canonical_sequence
from .trace import TracedValue

# 单增量步收敛回调类型：接收 (当前步收敛统计字典, 底层非线性步进器)
StepCallback = Callable[[dict[str, Any], Sol106Stepper], None]


@dataclass
class Sol106StepOutput:
    """Eager 模式下挂载 ``on_step_converged`` 时由 ``run_sol_106`` 返回的步进结果。"""

    stepper: Sol106Stepper                                              # 持有最终已提交塑性状态的步进器（支持续算加载/卸载）
    final_load_factor: float                                            # 最终抵达的载荷比例因子 λ_final
    increments: list[dict[str, Any]] = field(default_factory=list)      # 各已收敛增量步的步长、迭代次数与残差报告
    total_iterations: int = 0                                           # 全程累计牛顿迭代总次数
    total_cutbacks: int = 0                                             # 全程累计步长折半总次数

    def displacement(self) -> FieldBuffer: return self.stepper.displacement()  # 获取当前已提交全局位移场
    def reaction(self) -> FieldBuffer: return self.stepper.reaction()          # 获取当前已提交支座反力场
    def stress_gp(self) -> FieldBuffer: return self.stepper.stress_gp()        # 获取当前已提交高斯点柯西应力场
    def strain_gp(self) -> FieldBuffer: return self.stepper.strain_gp()        # 获取当前已提交高斯点应变场
    def kappa_gp(self) -> FieldBuffer: return self.stepper.kappa_gp()          # 获取当前已提交等效塑性应变内变量 κ


def run_sol_106(
    session: Session | TracedValue,                                     # 求解会话（Eager 传 Session；Trace 传工作流虚拟会话）
    load_targets: Sequence[float] = (1.0,),                             # 目标载荷路径（如 (1.0,) 单调加载，或 (1.0, 0.0, -1.0) 循环滞回）
    *,
    method: str = "full_newton",                                        # 迭代法："full_newton"（一致切线全牛顿）| "modified_newton"（修正牛顿）
    solver: str = "faer_lu",                                            # 切线线性求解器（默认非对称稀疏 LU，兼容非关联塑性/接触）
    rel_tol: float = 1e-8,                                              # 不平衡力相对收敛容差 ||R|| / max(||f_ext||, ||f_int||)
    abs_tol: float = 1e-12,                                             # 不平衡力绝对收敛容差 ||R||（保障零载荷卸载步准确收敛）
    max_iters: int = 25,                                                # 单增量步最大牛顿迭代次数（超限触发步长折半）
    line_search: bool = True,                                           # 是否启用 Armijo 回溯线搜索抑制塑性突跳发散
    initial_step_size: float = 0.25,                                    # 初始载荷步长 Δλ_0
    min_step_size: float = 1e-4,                                        # 允许折半的最小步长 Δλ_min（低于则判定发散中止）
    max_step_size: float = 1.0,                                         # 自适应加速允许的最大步长 Δλ_max
    cutback_factor: float = 0.5,                                        # 发散回退时的步长折半系数
    growth_factor: float = 1.5,                                         # 快速收敛时的步长放大系数
    growth_iter_threshold: int = 5,                                     # 触发步长放大的迭代次数阈值（<= 5 步视为平滑收敛）
    max_cutbacks: int = 12,                                             # 全程允许的最大累计折半次数
    subcase_id: int | None = None,                                      # 指定非线性工况 ID；None=选用首个有效工况
    deterministic: bool = False,                                        # 是否强制确定性切线装配与求解
    use_bbar: bool = False,                                             # 是否启用 B-bar 选择性缩减体积积分（消除近不可压缩体积自锁）
    max_anchors: int = 3,                                               # 路径相关状态历史锚点上限（供回退与重启动）
    nlgeom: bool = False,                                               # 是否开启大变形几何非线性（含几何刚度与大转动更新）
    on_step_converged: StepCallback | None = None,                      # 可选：每步收敛后触发的 Python 回调（仅 Eager 支持）
) -> Sol106Result | Sol106StepOutput | TracedValue:
    """运行标准白盒 SOL 106 非线性静态增量分析（支持纯 Rust 循环、白盒步进与图冻结）。"""
    load_factor_targets = [float(target) for target in load_targets]
    flow = WorkflowFlow(session, slot_prefix="sol106")

    # 路径 A：图追踪模式，或未挂载 Python 逐增量回调 -> 执行纯 Rust 非线性增量循环并原子提交
    if flow.is_trace_mode or on_step_converged is None:
        committed = flow.run_single_operator_and_commit(
            "solver.nonlinear_loop",
            params={
                "abs_tol": abs_tol, "cutback_factor": cutback_factor, "deterministic": deterministic,
                "growth_factor": growth_factor, "growth_iter_threshold": growth_iter_threshold,
                "initial_step_size": initial_step_size, "line_search": line_search,
                "load_targets": load_factor_targets, "max_anchors": max_anchors, "max_cutbacks": max_cutbacks,
                "max_iters": max_iters, "max_step_size": max_step_size, "method": method,
                "min_step_size": min_step_size, "nlgeom": nlgeom, "rel_tol": rel_tol,
                "solver": solver, "subcase_id": subcase_id, "use_bbar": use_bbar,
            },
            node_id="nonlinear_loop",
            loop_value_kind="sol106_loop",
            sol_type="sol_106",
            result_value_kind="sol106_result",
        )
        committed = committed.record_callback_if_tracing(
            on_step_converged,
            default_name="on_step_converged",
            reason="SOL 106 Python on_step_converged callback is Eager-only",
        )
        if flow.is_trace_mode:
            return committed.traced_value
        assert flow.state_bag is not None
        return flow.state_bag.get_sol106_result("sol106.result")

    # 路径 B：Eager 白盒逐增量步进循环（每步收敛后把 step_report 与 stepper 交给用户回调）
    assert isinstance(session, Session)
    stepper = session.create_sol106_stepper(
        method=method, solver=solver, rel_tol=rel_tol, abs_tol=abs_tol, max_iters=max_iters,
        line_search=line_search, subcase_id=subcase_id, deterministic=deterministic, use_bbar=use_bbar, nlgeom=nlgeom,
    )
    increments, total_iterations, total_cutbacks = [], 0, 0
    current_lambda = stepper.current_load_factor

    for target_lambda in load_factor_targets:
        step_size = initial_step_size
        while abs(target_lambda - current_lambda) > 1e-12:
            remaining = target_lambda - current_lambda
            trial_step = min(step_size, abs(remaining))
            next_lambda = (
                target_lambda
                if abs(abs(remaining) - trial_step) <= 1e-12
                else current_lambda + (1.0 if remaining >= 0.0 else -1.0) * trial_step
            )
            # 事务型单步牛顿求解：收敛才提交塑性内变量，发散自动回滚
            step_report = stepper.step_increment(next_lambda, commit=True)
            total_iterations += int(step_report["iterations"])

            if step_report["converged"]:
                current_lambda = next_lambda
                step_report["step_size"] = trial_step
                increments.append(step_report)
                on_step_converged(step_report, stepper)
                if int(step_report["iterations"]) <= growth_iter_threshold:
                    step_size = min(trial_step * growth_factor, max_step_size)
            else:
                total_cutbacks += 1
                reduced_step = trial_step * cutback_factor
                if total_cutbacks > max_cutbacks or reduced_step < min_step_size:
                    raise RustulationError(
                        f"白盒 SOL 106 经历 {total_cutbacks} 次步长折半后仍无法收敛至 "
                        f"load_factor={next_lambda:.6f}: {step_report.get('reason')}"
                    )
                step_size = reduced_step

    return Sol106StepOutput(stepper, current_lambda, increments, total_iterations, total_cutbacks)


def trace_canonical_sol_106() -> str:
    """实时追踪标准 ``run_sol_106``，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_106", run_sol_106)


sol_106 = run_sol_106
