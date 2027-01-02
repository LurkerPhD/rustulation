"""标准白盒 SOL 106（材料与几何非线性增量静力学）求解序列与用户范本。

本序列统一驱动 Rust 核心的 ``FemNonlinearEvaluator``（一致切线牛顿 + 回溯线搜索 + 自适应步长折半）：
1. **标准无回调模式 / Trace 冻结模式**：直接调用注册微算子 ``solver.nonlinear_loop`` 与
   ``control.commit_attempt``（全程释放 Python GIL，支持冻结为纯 Rust 工作流 JSON）；
2. **Eager 白盒逐增量回调模式**（传入 ``on_step_converged``）：通过 ``Sol106Stepper`` 在 Python
   端显式推进每一个载荷增量步，只有当牛顿迭代收敛时才提交材料塑性历史状态，并在每步收敛后触发回调。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from ._native import (
    FieldBuffer,
    RustulationError,
    Session,
    Sol106Result,
    Sol106Stepper,
    StateBag,
)
from ._sol_common import SolPipeline, trace_canonical_sequence
from .trace import TracedValue, capture_source_location, get_active_tracer

# 单增量步收敛回调类型：接收 (当前步收敛统计字典 step_report, 步进器 stepper)
StepCallback = Callable[[dict[str, Any], Sol106Stepper], None]


@dataclass
class Sol106StepOutput:
    """Eager 模式下传入 ``on_step_converged`` 时由 ``run_sol_106`` 返回的白盒步进输出。"""

    stepper: Sol106Stepper                                              # 持有最终已提交状态的底层非线性步进器（可继续加载/卸载）
    final_load_factor: float                                            # 最终达到的载荷比例因子 λ_final
    increments: list[dict[str, Any]] = field(default_factory=list)      # 每个已收敛增量步的详细统计列表（步长、迭代次数、残差）
    total_iterations: int = 0                                           # 全过程累计牛顿迭代总次数
    total_cutbacks: int = 0                                             # 全过程累计步长折半（回退）总次数

    def displacement(self) -> FieldBuffer:
        """获取当前已提交状态的全局物理位移场。"""
        return self.stepper.displacement()

    def reaction(self) -> FieldBuffer:
        """获取当前已提交状态的支座反力场。"""
        return self.stepper.reaction()

    def stress_gp(self) -> FieldBuffer:
        """获取当前已提交状态的单元高斯点柯西应力场。"""
        return self.stepper.stress_gp()

    def strain_gp(self) -> FieldBuffer:
        """获取当前已提交状态的单元高斯点应变场。"""
        return self.stepper.strain_gp()

    def kappa_gp(self) -> FieldBuffer:
        """获取当前已提交状态的等效塑性应变 / 硬化内变量场 κ。"""
        return self.stepper.kappa_gp()


def run_sol_106(
    session: Session | TracedValue,                                     # 求解会话对象（Eager 传入 Session；Trace 传入工作流虚拟会话）
    load_targets: Sequence[float] = (1.0,),                             # 目标载荷因子路径序列（例如 (1.0,) 单调加载，或 (1.0, 0.0, -1.0) 循环滞回）
    *,
    method: str = "full_newton",                                        # 非线性迭代法："full_newton"（一致切线全牛顿）| "modified_newton"（修正牛顿）
    solver: str = "faer_lu",                                            # 每次牛顿切线步使用的线性求解器（默认非对称稀疏 LU，兼容非关联塑性/接触）
    rel_tol: float = 1e-8,                                              # 不平衡力相对收敛容差 ||R|| / max(||f_ext||, ||f_int||)
    abs_tol: float = 1e-12,                                             # 不平衡力绝对收敛容差 ||R||（处理零载荷卸载步）
    max_iters: int = 25,                                                # 单增量步最大允许牛顿迭代次数（超限触发步长折半）
    line_search: bool = True,                                           # 是否启用 Armijo 回溯线搜索以抑制塑性突跳发散
    initial_step_size: float = 0.25,                                    # 初始载荷增量步长 Δλ_0
    min_step_size: float = 1e-4,                                        # 允许折半到的最小载荷步长 Δλ_min（低于则判定发散中止）
    max_step_size: float = 1.0,                                         # 自适应加速时允许的最大载荷步长 Δλ_max
    cutback_factor: float = 0.5,                                        # 发散回退时的步长折半系数（默认减半）
    growth_factor: float = 1.5,                                         # 快速收敛时的步长放大系数（默认放大 1.5 倍）
    growth_iter_threshold: int = 5,                                     # 触发步长放大的迭代次数上限（迭代 <= 5 步视为容易收敛）
    max_cutbacks: int = 12,                                             # 全程允许的最大累计折半次数上限
    subcase_id: int | None = None,                                      # 指定非线性静态工况 ID；None 表示选用首个有效工况
    deterministic: bool = False,                                        # 是否强制确定性切线装配与求解（保证多核位级可复现）
    use_bbar: bool = False,                                             # 是否启用 B-bar 选择性缩减体积积分（消除近不可压缩弹塑性体积自锁）
    max_anchors: int = 3,                                               # 路径相关材料状态的历史锚点缓存数量（供回退与重启动使用）
    nlgeom: bool = False,                                               # 是否开启大变形几何非线性（Updated Lagrangian / Total Lagrangian + 几何刚度）
    on_step_converged: StepCallback | None = None,                      # 可选：每当一个载荷增量步收敛时调用的 Python 观察/控制回调（仅 Eager 支持）
) -> Sol106Result | Sol106StepOutput | TracedValue:
    """运行标准白盒 SOL 106 非线性静态增量分析（同时支持纯 Rust 高速循环、白盒步进回调与图冻结）。"""
    # 1. 将目标载荷路径统一规范化为浮点列表，并检测是否处于图追踪模式
    load_factor_targets = [float(target) for target in load_targets]
    active_tracer = get_active_tracer()
    is_trace_mode = active_tracer is not None

    # 2. 路径 A：图追踪模式，或未挂载 Python 逐增量回调时的纯 Rust 注册算子高速路径
    if is_trace_mode or on_step_converged is None:
        state_bag: StateBag | None = None if is_trace_mode else StateBag()
        pipeline = SolPipeline(session, state_bag, slot_prefix="sol106")

        # 步骤 1：执行纯 Rust 非线性增量牛顿循环（含线搜索、自适应折半与路径状态锚点）
        loop_handle = pipeline.solve_nonlinear_static_loop(
            params={
                "abs_tol": abs_tol,
                "cutback_factor": cutback_factor,
                "deterministic": deterministic,
                "growth_factor": growth_factor,
                "growth_iter_threshold": growth_iter_threshold,
                "initial_step_size": initial_step_size,
                "line_search": line_search,
                "load_targets": load_factor_targets,
                "max_anchors": max_anchors,
                "max_cutbacks": max_cutbacks,
                "max_iters": max_iters,
                "max_step_size": max_step_size,
                "method": method,
                "min_step_size": min_step_size,
                "nlgeom": nlgeom,
                "rel_tol": rel_tol,
                "solver": solver,
                "subcase_id": subcase_id,
                "use_bbar": use_bbar,
            }
        )

        # 步骤 2：将收敛后的最终非线性结果原子提交至会话快照
        committed_handle = pipeline.commit_single_result(
            sol_type="sol_106",
            value_kind="sol106_result",
            after_handle=loop_handle,
        )

        # Trace 模式收尾：若用户在追踪图中误挂了 Python 回调，精准记录调用行号以便冻结时报错
        if is_trace_mode:
            assert active_tracer is not None and isinstance(committed_handle, TracedValue)
            current_handle = committed_handle
            if on_step_converged is not None:
                caller_location = capture_source_location()
                callback_name = getattr(on_step_converged, "__name__", "on_step_converged")
                current_handle = active_tracer.record_python_callback(
                    callable_name=callback_name,
                    reason="SOL 106 Python on_step_converged callback is Eager-only",
                    depends_on=[current_handle.node_id],
                    source_location=caller_location,
                )
            return current_handle

        # Eager 无回调模式：直接返回强类型 SOL 106 总结果
        assert state_bag is not None
        return state_bag.get_sol106_result("sol106.result")

    # 3. 路径 B：Eager 白盒单步增量控制循环（挂载了 on_step_converged 回调时进入）
    assert isinstance(session, Session)
    # 创建持有持久化材料内变量与切线评估器的 Rust 步进器
    stepper = session.create_sol106_stepper(
        method=method,
        solver=solver,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        max_iters=max_iters,
        line_search=line_search,
        subcase_id=subcase_id,
        deterministic=deterministic,
        use_bbar=use_bbar,
        nlgeom=nlgeom,
    )

    converged_increments: list[dict[str, Any]] = []  # 记录全部已收敛增量步的诊断统计
    total_iterations = 0                              # 累计牛顿迭代次数
    total_cutbacks = 0                                # 累计步长折半次数
    current_load_factor = stepper.current_load_factor # 当前已提交的载荷因子 λ

    # 逐段追踪目标载荷路径（支持加载 -> 卸载 -> 反向加载的任意多段滞回路径）
    for target_load_factor in load_factor_targets:
        step_size = initial_step_size
        # 只要尚未抵达当前段目标载荷因子，就循环推进单个增量步
        while abs(target_load_factor - current_load_factor) > 1e-12:
            remaining_load = target_load_factor - current_load_factor
            load_direction = 1.0 if remaining_load >= 0.0 else -1.0
            trial_step_size = min(step_size, abs(remaining_load))
            # 精确贴合目标点，避免浮点舍入导致多余极小尾巴步
            next_load_factor = (
                target_load_factor
                if abs(abs(remaining_load) - trial_step_size) <= 1e-12
                else current_load_factor + load_direction * trial_step_size
            )

            # 执行单个事务型牛顿增量步：仅在收敛时才提交塑性状态，发散时原状态纹丝不动
            step_report = stepper.step_increment(next_load_factor, commit=True)
            total_iterations += int(step_report["iterations"])

            if step_report["converged"]:
                # 收敛：更新当前载荷因子、记录本步报告并调用用户自定义观察回调
                current_load_factor = next_load_factor
                step_report["step_size"] = trial_step_size
                converged_increments.append(step_report)
                on_step_converged(step_report, stepper)

                # 若牛顿收敛迅速（迭代次数不超过阈值），自动放大下一步载荷增量以提速
                if int(step_report["iterations"]) <= growth_iter_threshold:
                    step_size = min(trial_step_size * growth_factor, max_step_size)
            else:
                # 未收敛：Rust 内部已自动回滚试算状态，此处将步长折半后重试
                total_cutbacks += 1
                reduced_step_size = trial_step_size * cutback_factor
                if total_cutbacks > max_cutbacks or reduced_step_size < min_step_size:
                    raise RustulationError(
                        f"白盒 SOL 106 在经历 {total_cutbacks} 次步长折半后仍无法收敛至 "
                        f"load_factor={next_load_factor:.6f}: {step_report.get('reason')}"
                    )
                step_size = reduced_step_size

    # 返回白盒步进输出，用户可继续读取全场数据或基于 stepper 续算下一段载荷
    return Sol106StepOutput(
        stepper=stepper,
        final_load_factor=current_load_factor,
        increments=converged_increments,
        total_iterations=total_iterations,
        total_cutbacks=total_cutbacks,
    )


def trace_canonical_sol_106() -> str:
    """实时追踪标准 ``run_sol_106`` 序列，冻结输出纯 Rust 可回放的 Portable 工作流 JSON。"""
    return trace_canonical_sequence("sol_106", run_sol_106)


# 兼容简写别名
sol_106 = run_sol_106
