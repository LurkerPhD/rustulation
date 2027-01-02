"""标准求解序列（SOL 101–112）的 PyTorch 风格值传递数据流运行时。

设计原则（对标 PyTorch ``Tensor`` / ``torch.fx.Proxy``）：
- ``sol_101.py`` ～ ``sol_112.py`` 中 **不出现任何** ``StateBag``、``is_trace_mode``、
  槽位字符串或 ``node_id`` / ``depends_on`` 样板；
- 每个有限元步骤都以纯值传递形式书写（如 ``system = physical.rotate_local_frame(...)``、
  ``u_reduced = system.solve_linear(...)``），返回的轻量句柄自动携带底层槽位与 DAG 依赖；
- Eager 执行与 Trace 冻结共享同一套 Python 数据流，保证冻结输出的
  ``crates/l4-methods/control/workflows/sol_*.workflow.json`` 与纯 Rust ``PortableExecutor`` 字节级一致。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ._native import (
    CscMatrix,
    FieldBuffer,
    RustulationError,
    Session,
    Sol106Stepper,
    StateBag,
)
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

PostProcessHook = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
CustomAlgebraicPassHook = tuple[Callable[..., Any], Callable[..., Any]]
StepCallback = Callable[[dict[str, Any], Sol106Stepper], None]


# =============================================================================
# 一、底层微算子管线引擎（仅内部使用，对 sol_*.py 完全透明）
# =============================================================================


class _WorkflowRuntime:
    """管理单次求解序列的会话、共享 StateBag 与命名空间前缀。"""

    def __init__(
        self,
        session: Session | TracedValue,
        state_bag: StateBag | None,
        slot_prefix: str,
        *,
        capture_mass: bool = False,
        capture_geom_stiffness: bool = False,
    ) -> None:
        self.session = session
        self.state_bag = state_bag
        self.slot_prefix = slot_prefix
        self.is_trace_mode = state_bag is None
        self.capture_mass = capture_mass
        self.capture_geom_stiffness = capture_geom_stiffness
        self.captured_mass_matrix: CscMatrix | None = None
        self.captured_geom_stiffness: dict[int, CscMatrix] = {}
        self.current_subcase_id: int | None = None

    def slot(self, relative_name: str) -> str:
        return f"{self.slot_prefix}.{relative_name}"

    def invoke(
        self,
        operator_id: str,
        *,
        inputs: dict[str, str],
        params: dict[str, Any],
        outputs: dict[str, str],
        node_id: str,
        depends_on: list[str] | None,
        value_kind: str = "op_output",
    ) -> Any:
        return ops.invoke_op(
            self.session,
            operator_id,
            state_bag=self.state_bag,
            inputs={key: self.slot(val) for key, val in inputs.items()},
            params=params,
            outputs={key: self.slot(val) for key, val in outputs.items()},
            node_id=node_id,
            depends_on=depends_on,
            value_kind=value_kind,
        )


# =============================================================================
# 二、PyTorch 风格值传递句柄（类似 Tensor / fx.Proxy：自动携带槽位与图依赖）
# =============================================================================


@dataclass(frozen=True)
class FlowHandle:
    """任意中间计算产物的值传递句柄（封装底层槽位名与 DAG 节点 ID）。"""

    _rt: _WorkflowRuntime
    slot: str
    node_id: str
    stage_prefix: str = ""
    raw_value: Any = None


@dataclass(frozen=True)
class MatrixHandle(FlowHandle):
    """稀疏矩阵值句柄（例如质量矩阵 M、几何刚度矩阵 K_g）。"""


@dataclass(frozen=True)
class LoadHandle(FlowHandle):
    """动力学载荷值句柄（例如频域载荷 F(ω)、时域载荷 F(t)）。"""


@dataclass(frozen=True)
class EigenHandle(FlowHandle):
    """广义特征值求解结果句柄（特征值 λ 与约减振型 φ_red）。"""


@dataclass(frozen=True)
class SolutionHandle(FlowHandle):
    """约减线性方程组解向量句柄 u_red。"""


@dataclass(frozen=True)
class FieldHandle(FlowHandle):
    """物理位移场或单工况结果句柄（u_phys / subcase_result）。"""


@dataclass(frozen=True)
class AlgebraicHandle(FlowHandle):
    """经可逆 Pass 链变换后的代数线性系统句柄（K_red, f_red 及逆变换栈）。"""

    physical_slot: str = "physical"
    custom_unwind_stack: tuple[tuple[Callable[..., Any], bool, Any], ...] = field(default=())

    def _prefixed(self, base: str) -> str:
        return f"{self.stage_prefix}{base}"

    def apply_constraints(
        self,
        method: str,                                # 约束方法："elimination" | "penalty" | "lagrange"
        *,
        penalty_alpha: float | None = None,         # 罚函数刚度系数（仅 penalty 模式需要）
        penalty_cond_warn: float | None = None,     # 罚函数条件数告警阈值
    ) -> AlgebraicHandle:
        """施加 SPC 单点约束与 MPC/RBE2/RBE3/*TIE 多点约束，返回约减或增广后的新代数系统。"""
        params: dict[str, Any] = {"pass": method}
        if penalty_alpha is not None:
            params["alpha"] = penalty_alpha
        if penalty_cond_warn is not None:
            params["cond_warn_threshold"] = penalty_cond_warn
        node_id = self._prefixed("pass_constraint")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params=params,
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            custom_unwind_stack=self.custom_unwind_stack,
        )

    def apply_auto_spc(self, *, enabled: bool | None, tol: float) -> AlgebraicHandle:
        """自动检测并约束零刚度奇异自由度（AutoSPC），返回处理后的代数系统。"""
        node_id = self._prefixed("pass_auto_spc")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "auto_spc", "tol": tol},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            custom_unwind_stack=self.custom_unwind_stack,
        )

    def scale(self, *, enabled: bool) -> AlgebraicHandle:
        """对约减矩阵执行行列平衡缩放以改善病态条件数。"""
        node_id = self._prefixed("pass_scaling")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "scaling"},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            custom_unwind_stack=self.custom_unwind_stack,
        )

    def reorder(self, *, enabled: bool) -> AlgebraicHandle:
        """执行降填充自由度重排（RCM/AMD），压缩稀疏分解内存。"""
        node_id = self._prefixed("pass_reordering")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "reordering"},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            custom_unwind_stack=self.custom_unwind_stack,
        )

    def expand_symmetry(self, *, enabled: bool | None, solver: str) -> AlgebraicHandle:
        """当目标求解器（如 LU/GMRES）要求全稀疏格式时，展开对称下三角矩阵。"""
        node_id = self._prefixed("pass_expand_symmetry")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "expand_symmetry", "solver": solver},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            custom_unwind_stack=self.custom_unwind_stack,
        )

    def apply_custom_passes(
        self,
        custom_passes: Sequence[CustomAlgebraicPassHook] | None,
        *,
        reason: str = "Custom Python algebraic pass is Eager-only",
    ) -> AlgebraicHandle:
        """执行用户自定义 Python 代数变换回调（仅 Eager 可执行；Trace 冻结时精确定位行号报错）。"""
        if not custom_passes:
            return self
        tracer = get_active_tracer()
        if tracer is not None:
            caller_location = capture_source_location()
            last_node = self.node_id
            for index, hook in enumerate(custom_passes):
                callback_name = getattr(hook[0], "__name__", f"custom_pass_{index}")
                recorded = tracer.record_python_callback(
                    callable_name=callback_name,
                    reason=reason,
                    depends_on=[last_node],
                    source_location=caller_location,
                )
                last_node = recorded.node_id
            return AlgebraicHandle(
                self._rt,
                slot=self.slot,
                node_id=last_node,
                stage_prefix=self.stage_prefix,
                physical_slot=self.physical_slot,
                custom_unwind_stack=self.custom_unwind_stack,
            )

        assert self._rt.state_bag is not None
        full_slot = self._rt.slot(self.slot)
        current_algebraic = self._rt.state_bag.get_algebraic_system(full_slot)
        unwind_stack = list(self.custom_unwind_stack)
        for index, (forward_fn, recover_fn) in enumerate(custom_passes):
            transformed = forward_fn(current_algebraic)
            if isinstance(transformed, tuple):
                if len(transformed) != 2:
                    raise ValueError(
                        f"自定义 Pass #{index} 返回了 {len(transformed)} 元组；期望为 (AlgebraicSystem, token)"
                    )
                current_algebraic, user_token = transformed
                unwind_stack.append((recover_fn, True, user_token))
            else:
                current_algebraic = transformed
                unwind_stack.append((recover_fn, False, None))
        self._rt.state_bag.set_algebraic_system(full_slot, current_algebraic)
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=self.node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            custom_unwind_stack=tuple(unwind_stack),
        )

    def solve_linear(
        self,
        *,
        solver: str = "faer_llt",
        precond: str = "identity",
        tol: float | None = None,
        max_iters: int | None = None,
        restart: int | None = None,
        deterministic: bool = False,
    ) -> SolutionHandle:
        """求解约减线性方程组 K_red * u_red = f_red，返回约减位移句柄 u_red。"""
        params: dict[str, Any] = {
            "deterministic": deterministic,
            "precond": precond,
            "solver": solver,
        }
        if max_iters is not None:
            params["max_iters"] = max_iters
        if restart is not None:
            params["restart"] = restart
        if tol is not None:
            params["tol"] = tol
        solution_slot = self._prefixed("solution")
        node_id = self._prefixed("solve_linear")
        self._rt.invoke(
            "solver.linear",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params=params,
            outputs={"solution": solution_slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return SolutionHandle(
            self._rt,
            slot=solution_slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
        )

    def recover_displacement(self, u_reduced: SolutionHandle) -> FieldHandle:
        """按逆序（LIFO）回放自定义与内置 Pass 逆变换，将 u_red 还原为全局物理位移 u_phys。"""
        if self.custom_unwind_stack and self._rt.state_bag is not None:
            full_sol_slot = self._rt.slot(u_reduced.slot)
            sol_buffer = self._rt.state_bag.get_linear_solution(full_sol_slot)
            sol_array = sol_buffer.as_numpy()
            for recover_fn, has_token, user_token in reversed(self.custom_unwind_stack):
                recovered = recover_fn(sol_array, user_token) if has_token else recover_fn(sol_array)
                sol_buffer = FieldBuffer("u_red", recovered, location="Dof")
                sol_array = sol_buffer.as_numpy()
            self._rt.state_bag.set_linear_solution(full_sol_slot, sol_buffer)

        u_phys_slot = self._prefixed("u_phys")
        node_id = self._prefixed("recover_passes")
        self._rt.invoke(
            "pass.recover",
            inputs={"algebraic": self.slot, "solution": u_reduced.slot},
            params={"mode": "displacement"},
            outputs={"u_phys": u_phys_slot},
            node_id=node_id,
            depends_on=[u_reduced.node_id],
        )
        return FieldHandle(
            self._rt,
            slot=u_phys_slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
        )

    def solve_eigenmodes(
        self,
        *,
        num_modes: int | None = None,
        v1_hz: float | None = None,
        v2_hz: float | None = None,
        shift: float | None = None,
        tol: float = 1e-6,
        deterministic: bool = True,
    ) -> EigenHandle:
        """求解实模态广义特征值问题 K * φ = λ * M * φ，返回特征解句柄。"""
        self._rt.invoke(
            "solver.eigen",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={
                "deterministic": deterministic,
                "mode": "modes",
                "num_modes": num_modes,
                "shift": shift,
                "tol": tol,
                "v1_hz": v1_hz,
                "v2_hz": v2_hz,
            },
            outputs={"eigen_solution": "eigen_solution"},
            node_id="solve_eigen",
            depends_on=[self.node_id],
        )
        return EigenHandle(self._rt, slot="eigen_solution", node_id="solve_eigen")

    def solve_buckling(
        self,
        *,
        num_modes: int | None = None,
        v1: float | None = None,
        v2: float | None = None,
        shift: float | None = None,
        tol: float = 1e-6,
        deterministic: bool = True,
    ) -> EigenHandle:
        """求解线性屈曲广义特征值问题 (K + λ * K_g) * φ = 0，返回屈曲特征解句柄。"""
        self._rt.invoke(
            "solver.eigen",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={
                "deterministic": deterministic,
                "mode": "buckling",
                "num_modes": num_modes,
                "shift": shift,
                "tol": tol,
                "v1": v1,
                "v2": v2,
            },
            outputs={"eigen_solution": "eigen_solution"},
            node_id="solve_eigen",
            depends_on=[self.node_id],
        )
        return EigenHandle(self._rt, slot="eigen_solution", node_id="solve_eigen")

    def recover_eigenmodes(
        self,
        eigen_solution: EigenHandle,
        *,
        mode: str = "eigenmodes",
        preload: FieldHandle | None = None,
    ) -> FieldHandle:
        """将约减振型 φ_red 逆变换还原为全局物理空间振型 / 屈曲模态。"""
        inputs = {
            "algebraic": self.slot,
            "eigen_solution": eigen_solution.slot,
            "physical": self.physical_slot,
        }
        if preload is not None:
            inputs["preload_result"] = preload.slot
        raw = self._rt.invoke(
            "pass.recover",
            inputs=inputs,
            params={"mode": mode},
            outputs={"subcase_result": "subcase_result"},
            node_id="recover_modes",
            depends_on=[eigen_solution.node_id],
        )
        return FieldHandle(self._rt, slot="subcase_result", node_id="recover_modes", raw_value=raw)

    def solve_direct_frequency_response(
        self,
        dynamic_load: LoadHandle,
        *,
        structural_damping_g: float | None = None,
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        deterministic: bool = True,
    ) -> FieldHandle:
        """在物理坐标下逐频点直接求解复数动力刚度方程 Z(ω) * u(ω) = F(ω)（SOL 108）。"""
        raw = self._rt.invoke(
            "solver.freq_direct",
            inputs={
                "algebraic": self.slot,
                "dynamic_load": dynamic_load.slot,
                "physical": self.physical_slot,
            },
            params={
                "deterministic": deterministic,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_freq_direct",
            depends_on=[self.node_id],
        )
        return FieldHandle(self._rt, slot="subcase_result", node_id="solve_freq_direct", raw_value=raw)

    def solve_modal_frequency_response(
        self,
        eigen_solution: EigenHandle,
        dynamic_load: LoadHandle,
        *,
        structural_damping_g: float | None = None,
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
    ) -> FieldHandle:
        """基于模态基底 Φ 在广义坐标下求解频响并叠加回物理空间（SOL 111）。"""
        raw = self._rt.invoke(
            "solver.freq_modal",
            inputs={
                "algebraic": self.slot,
                "dynamic_load": dynamic_load.slot,
                "eigen_solution": eigen_solution.slot,
                "physical": self.physical_slot,
            },
            params={
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_freq_modal",
            depends_on=[eigen_solution.node_id],
        )
        return FieldHandle(self._rt, slot="subcase_result", node_id="solve_freq_modal", raw_value=raw)

    def solve_direct_transient(
        self,
        transient_load: LoadHandle,
        *,
        newmark_beta: float = 0.25,
        newmark_gamma: float = 0.5,
        structural_damping_g: float | None = None,
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
        deterministic: bool = True,
    ) -> FieldHandle:
        """在物理坐标下以 Newmark-β 隐式积分推进线性瞬态响应（SOL 109）。"""
        raw = self._rt.invoke(
            "solver.transient_direct",
            inputs={
                "algebraic": self.slot,
                "physical": self.physical_slot,
                "transient_load": transient_load.slot,
            },
            params={
                "deterministic": deterministic,
                "newmark_beta": newmark_beta,
                "newmark_gamma": newmark_gamma,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_transient_direct",
            depends_on=[self.node_id],
        )
        return FieldHandle(
            self._rt, slot="subcase_result", node_id="solve_transient_direct", raw_value=raw
        )

    def solve_modal_transient(
        self,
        eigen_solution: EigenHandle,
        transient_load: LoadHandle,
        *,
        newmark_beta: float = 0.25,
        newmark_gamma: float = 0.5,
        structural_damping_g: float | None = None,
        rayleigh_alpha: float = 0.0,
        rayleigh_beta: float = 0.0,
    ) -> FieldHandle:
        """基于模态基底 Φ 在广义模态坐标下解耦推进瞬态响应并还原物理时程（SOL 112）。"""
        raw = self._rt.invoke(
            "solver.transient_modal",
            inputs={
                "algebraic": self.slot,
                "eigen_solution": eigen_solution.slot,
                "physical": self.physical_slot,
                "transient_load": transient_load.slot,
            },
            params={
                "newmark_beta": newmark_beta,
                "newmark_gamma": newmark_gamma,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_transient_modal",
            depends_on=[eigen_solution.node_id],
        )
        return FieldHandle(
            self._rt, slot="subcase_result", node_id="solve_transient_modal", raw_value=raw
        )


@dataclass(frozen=True)
class PhysicalHandle(FlowHandle):
    """物理空间刚度系统句柄（包含全局刚度 K、外载荷 f、边界约束与局部坐标系）。"""

    def _prefixed(self, base: str) -> str:
        return f"{self.stage_prefix}{base}"

    def rotate_local_frame(self, *, enabled: bool = True) -> AlgebraicHandle:
        """将刚度矩阵与载荷旋转至节点局部输出坐标系 CD，生成初始代数系统。"""
        algebraic_slot = self._prefixed("algebraic")
        node_id = self._prefixed("pass_local_rotation")
        self._rt.invoke(
            "pass.apply",
            inputs={"physical": self.slot},
            params={"enabled": enabled, "pass": "local_rotation"},
            outputs={"algebraic": algebraic_slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return AlgebraicHandle(
            self._rt,
            slot=algebraic_slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.slot,
        )

    def apply_homogeneous_passes(
        self,
        *,
        companion: MatrixHandle,
        after: FlowHandle | None = None,
        enable_local_rotation: bool = True,
        enable_auto_spc: bool | None = None,
        auto_spc_tol: float = 1e-15,
    ) -> AlgebraicHandle:
        """对矩阵对 (K, companion) 同步施加局部旋转、齐次约束消元与 AutoSPC。"""
        dep_node = after.node_id if after is not None else companion.node_id
        self._rt.invoke(
            "pass.apply",
            inputs={"companion": companion.slot, "physical": self.slot},
            params={"enabled": enable_local_rotation, "homogeneous_constraints": True, "pass": "local_rotation"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_local_rotation",
            depends_on=[dep_node],
        )
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": self.slot},
            params={"homogeneous_constraints": True, "pass": "elimination"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": self.slot},
            params={
                "enabled": enable_auto_spc,
                "homogeneous_constraints": True,
                "pass": "auto_spc",
                "tol": auto_spc_tol,
            },
            outputs={"algebraic": "algebraic"},
            node_id="pass_auto_spc",
            depends_on=["pass_constraint"],
        )
        return AlgebraicHandle(
            self._rt,
            slot="algebraic",
            node_id="pass_auto_spc",
            stage_prefix=self.stage_prefix,
            physical_slot=self.slot,
        )

    def assemble_geometric_stiffness(self, preload_result: FieldHandle) -> MatrixHandle:
        """基于预载荷静力应力场 σ_0 组装线性屈曲几何刚度矩阵 K_g(u_static)。"""
        self._rt.invoke(
            "fem.assemble_geometric_stiffness",
            inputs={"physical": self.slot, "preload_result": preload_result.slot},
            params={"storage": "SymmetricLower"},
            outputs={"geom_stiffness": "geom_stiffness"},
            node_id="assemble_geom_stiffness",
            depends_on=[self.node_id],
        )
        if (
            self._rt.capture_geom_stiffness
            and self._rt.state_bag is not None
            and self._rt.current_subcase_id is not None
        ):
            self._rt.captured_geom_stiffness[self._rt.current_subcase_id] = (
                self._rt.state_bag.get_matrix(self._rt.slot("geom_stiffness"))
            )
        return MatrixHandle(self._rt, slot="geom_stiffness", node_id="assemble_geom_stiffness")

    def assemble_dynamic_loads(self, *, after: FlowHandle) -> LoadHandle:
        """组装频域复激励载荷 F(ω) 与扫频频率表（RLOAD* / FREQ*）。"""
        self._rt.invoke(
            "fem.assemble_dynamic_load",
            inputs={"physical": self.slot},
            params={},
            outputs={"dynamic_load": "dynamic_load"},
            node_id="assemble_dynamic_load",
            depends_on=[after.node_id],
        )
        return LoadHandle(self._rt, slot="dynamic_load", node_id="assemble_dynamic_load")

    def assemble_transient_loads(self, *, after: FlowHandle) -> LoadHandle:
        """组装时域激励载荷历史 F(t) 与时间步序列（TLOAD* / TSTEP）。"""
        self._rt.invoke(
            "fem.assemble_transient_load",
            inputs={"physical": self.slot},
            params={},
            outputs={"transient_load": "transient_load"},
            node_id="assemble_transient_load",
            depends_on=[after.node_id],
        )
        return LoadHandle(self._rt, slot="transient_load", node_id="assemble_transient_load")

    def recover_fields(
        self,
        system: AlgebraicHandle,
        u_physical: FieldHandle,
        *,
        smooth_stress: bool = False,
        store_as_preload: bool = False,
    ) -> FieldHandle:
        """由全局物理位移 u_phys 恢复支座反力、单元高斯点应力应变与整体验算力平衡。"""
        output_slot = "preload_result" if self.stage_prefix == "preload_" else "subcase_result"
        node_id = self._prefixed("recover_fields")
        raw = self._rt.invoke(
            "fem.recover_fields",
            inputs={"algebraic": system.slot, "physical": self.slot, "u_phys": u_physical.slot},
            params={"smooth_stress": smooth_stress, "store_as_preload": store_as_preload},
            outputs={"subcase_result": output_slot},
            node_id=node_id,
            depends_on=[u_physical.node_id],
        )
        return FieldHandle(
            self._rt,
            slot=output_slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            raw_value=raw,
        )


class SubcaseFlow:
    """单个工况的纯值传递入口（传给 ``solve_subcase(subcase)``）。"""

    def __init__(self, rt: _WorkflowRuntime) -> None:
        self._rt = rt

    def assemble_stiffness(
        self,
        *,
        include_loads: bool = True,
        deterministic: bool = False,
        stage: str = "",
        after: FlowHandle | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> PhysicalHandle:
        """组装物理空间线性刚度矩阵 K（及可选外载荷 f、约束集与局部坐标系）。"""
        stage_prefix = f"{stage}_" if stage else ""
        output_slot = f"{stage_prefix}physical"
        node_id = f"{stage_prefix}assemble_linear"
        params: dict[str, Any] = {
            **(extra_params or {}),
            "deterministic": deterministic,
            "include_loads": include_loads,
            "storage": "SymmetricLower",
        }
        self._rt.invoke(
            "fem.assemble_linear",
            inputs={},
            params=params,
            outputs={"physical": output_slot},
            node_id=node_id,
            depends_on=[] if after is None else [after.node_id],
        )
        return PhysicalHandle(
            self._rt,
            slot=output_slot,
            node_id=node_id,
            stage_prefix=stage_prefix,
        )

    def assemble_stiffness_and_mass(
        self,
        *,
        coupled_mass: bool | None = None,
        deterministic: bool = True,
    ) -> tuple[PhysicalHandle, MatrixHandle]:
        """组装动力学 / 特征值分析所需的无载荷刚度矩阵 K 与质量矩阵 M，返回 ``(physical, mass)``。"""
        physical = self.assemble_stiffness(include_loads=False, deterministic=deterministic)
        self._rt.invoke(
            "fem.assemble_mass",
            inputs={"physical": physical.slot},
            params={"coupled_mass": coupled_mass, "storage": "SymmetricLower"},
            outputs={"mass": "mass"},
            node_id="assemble_mass",
            depends_on=[physical.node_id],
        )
        if (
            self._rt.capture_mass
            and self._rt.state_bag is not None
            and self._rt.captured_mass_matrix is None
        ):
            self._rt.captured_mass_matrix = self._rt.state_bag.get_matrix(self._rt.slot("mass"))
        mass = MatrixHandle(self._rt, slot="mass", node_id="assemble_mass")
        return physical, mass


# =============================================================================
# 三、统一序列执行器（透明封装 Trace/Eager 切换、事务隔离、后处理与导出）
# =============================================================================


def _finalize_traced_post_ops(
    committed_handle: Any,
    post_ops: Sequence[PostProcessHook] | None,
    *,
    reason: str,
) -> TracedValue:
    tracer = get_active_tracer()
    assert tracer is not None and isinstance(committed_handle, TracedValue)
    current = committed_handle
    if post_ops:
        caller_location = capture_source_location()
        for index, hook_fn in enumerate(post_ops):
            current = tracer.record_python_callback(
                callable_name=getattr(hook_fn, "__name__", f"post_op_{index}"),
                reason=reason,
                depends_on=[current.node_id],
                source_location=caller_location,
            )
    return current


def _run_post_ops(
    subcase_result: Any,
    post_ops: Sequence[PostProcessHook] | None,
) -> list[FieldBuffer]:
    if not post_ops:
        return []
    produced: list[FieldBuffer] = []
    for hook_fn in post_ops:
        output = hook_fn(subcase_result)
        if output is None:
            continue
        if isinstance(output, FieldBuffer):
            produced.append(output)
        else:
            produced.extend(output)
    return produced


def execute_subcase_sequence(
    session: Session | TracedValue,
    solve_subcase: Callable[[SubcaseFlow], FieldHandle],
    *,
    sol_type: str,
    slot_prefix: str,
    value_kind: str,
    result_getter: str,
    build_output: Callable[[Any, dict[int, Any], dict[int, list[FieldBuffer]], _WorkflowRuntime], Any],
    subcases: list[int] | None = None,
    selection: str = "all",
    post_ops: Sequence[PostProcessHook] | None = None,
    post_op_reason: str = "Custom Python post-processing operator is Eager-only",
    capture_mass: bool = False,
    capture_geom_stiffness: bool = False,
) -> Any:
    """运行多工况标准序列（SOL 103/105/108/109/111/112 共用），自动处理 Eager 与 Trace。"""
    is_trace_mode = get_active_tracer() is not None
    state_bag = None if is_trace_mode else StateBag()
    rt = _WorkflowRuntime(
        session,
        state_bag,
        slot_prefix,
        capture_mass=capture_mass,
        capture_geom_stiffness=capture_geom_stiffness,
    )
    flow = SubcaseFlow(rt)

    def _subcase_body(subcase_id: int | None, _preload_id: int | None) -> Any:
        rt.current_subcase_id = subcase_id
        outcome = solve_subcase(flow)
        return outcome.raw_value if isinstance(outcome, FlowHandle) else outcome

    loop_handle = ops.for_each_subcase(
        session,
        _subcase_body,
        state_bag=state_bag,
        subcases=subcases,
        selection=selection,
        attempt_id=0,
        node_id="for_each_subcase",
    )
    committed = rt.invoke(
        "control.commit_attempt",
        inputs={"accumulator": "accumulator"},
        params={"sol_type": sol_type},
        outputs={"result": "result"},
        node_id="commit_attempt",
        depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
        value_kind=value_kind,
    )
    if is_trace_mode:
        return _finalize_traced_post_ops(committed, post_ops, reason=post_op_reason)

    assert state_bag is not None
    raw_result = getattr(state_bag, result_getter)(rt.slot("result"))
    subcase_results = raw_result.subcases()
    custom_fields = {
        subcase_id: fields
        for subcase_id, sc in subcase_results.items()
        if (fields := _run_post_ops(sc, post_ops))
    }
    return build_output(raw_result, subcase_results, custom_fields, rt)


def execute_sol101_sequence(
    session: Session | TracedValue,
    solve_subcase: Callable[[SubcaseFlow], FieldHandle],
    *,
    solver_config: dict[str, Any],
    subcases: list[int] | None,
    smooth_stress: bool,
    smoothing_method: str,
    per_property_group: bool,
    post_ops: Sequence[PostProcessHook] | None,
    export_vtu_dir: str | Path | None,
    branch_id: str,
    build_output: Callable[..., Any],
) -> Any:
    """运行 SOL 101 事务型静力学序列（自动处理事务审计、应力磨平、VTU 导出与 Trace 冻结）。"""
    is_trace_mode = get_active_tracer() is not None
    state_bag = None if is_trace_mode else StateBag()
    rt = _WorkflowRuntime(session, state_bag, "sol101")
    flow = SubcaseFlow(rt)

    attempt_id = 0
    resolved_subcase_ids: list[int] = []
    if not is_trace_mode:
        assert isinstance(session, Session) and state_bag is not None
        resolved_subcase_ids = [
            sc_id for sc_id, _ in session.resolve_subcase_iterations(subcases=subcases, selection="all")
        ]
        attempt_id = session.begin_sol101_attempt(state_bag, subcases=subcases, **solver_config)

    def _subcase_body(subcase_id: int | None, _preload_id: int | None) -> Any:
        rt.current_subcase_id = subcase_id
        outcome = solve_subcase(flow)
        return outcome.raw_value if isinstance(outcome, FlowHandle) else outcome

    try:
        loop_handle = ops.for_each_subcase(
            session,
            _subcase_body,
            state_bag=state_bag,
            subcases=subcases,
            selection="all",
            attempt_id=attempt_id,
            node_id="for_each_subcase",
        )
        current = rt.invoke(
            "control.commit_attempt",
            inputs={"accumulator": "accumulator"},
            params={"sol_type": "sol_101"},
            outputs={"result": "result"},
            node_id="commit_attempt",
            depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
            value_kind="sol101_result",
        )
    except RustulationError as error:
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

    if smooth_stress:
        current = rt.invoke(
            "io.smooth_stresses",
            inputs={"result": "result"},
            params={"method": smoothing_method, "per_property_group": per_property_group},
            outputs={"smoothed": "smoothed"},
            node_id="smooth_stresses",
            depends_on=[current.node_id] if isinstance(current, TracedValue) else None,
            value_kind="smoothed_stresses",
        )

    if is_trace_mode:
        current = _finalize_traced_post_ops(
            current,
            post_ops,
            reason="SOL 101 custom Python post-processing operator is Eager-only",
        )
        if export_vtu_dir is not None:
            current = rt.invoke(
                "io.export_vtu",
                inputs={"result": "result"},
                params={
                    "branch_id": branch_id,
                    "include_smoothed": smooth_stress,
                    "output_dir": str(export_vtu_dir),
                    "step_id": 0,
                },
                outputs={},
                node_id="export_vtu",
                depends_on=[current.node_id],
                value_kind="export_report",
            )
        return current

    assert isinstance(session, Session) and state_bag is not None
    sol101_result = state_bag.get_sol101_result("sol101.result", include_smoothed=smooth_stress)
    subcase_results = sol101_result.subcases()
    custom_fields = {
        sc_id: fields for sc_id, sc in subcase_results.items() if (fields := _run_post_ops(sc, post_ops))
    }

    vtu_export: dict[str, Any] | None = None
    if export_vtu_dir is not None:
        if custom_fields:
            reports = [
                session.export_vtu(
                    str(export_vtu_dir),
                    subcase_id=sc_id,
                    branch_id=branch_id,
                    step_id=0,
                    include_smoothed=smooth_stress,
                    extra_fields=custom_fields.get(sc_id),
                )
                for sc_id in sol101_result.subcase_ids
            ]
            vtu_export = reports[-1] if len(reports) == 1 else {"subcases": reports}
        else:
            vtu_export = rt.invoke(
                "io.export_vtu",
                inputs={"result": "result"},
                params={
                    "branch_id": branch_id,
                    "include_smoothed": smooth_stress,
                    "output_dir": str(export_vtu_dir),
                    "step_id": 0,
                },
                outputs={},
                node_id="export_vtu",
                depends_on=None,
            )

    smoothed_stresses = (
        state_bag.get_smoothed_stresses("sol101.smoothed", "sol101.result") if smooth_stress else {}
    )
    return build_output(sol101_result, subcase_results, smoothed_stresses, custom_fields, vtu_export)


def execute_sol106_rust_loop(
    session: Session | TracedValue,
    *,
    params: dict[str, Any],
    on_step_converged: StepCallback | None,
) -> Any:
    """运行纯 Rust 非线性增量牛顿循环并提交结果（供 SOL 106 无回调 Eager 与 Trace 冻结共享）。"""
    active_tracer = get_active_tracer()
    is_trace_mode = active_tracer is not None
    state_bag = None if is_trace_mode else StateBag()
    rt = _WorkflowRuntime(session, state_bag, "sol106")

    loop_handle = rt.invoke(
        "solver.nonlinear_loop",
        inputs={},
        params=params,
        outputs={"result": "result"},
        node_id="nonlinear_loop",
        depends_on=None,
        value_kind="sol106_loop",
    )
    committed = rt.invoke(
        "control.commit_attempt",
        inputs={"result": "result"},
        params={"sol_type": "sol_106"},
        outputs={"result": "result"},
        node_id="commit_attempt",
        depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
        value_kind="sol106_result",
    )
    if is_trace_mode:
        assert active_tracer is not None and isinstance(committed, TracedValue)
        if on_step_converged is not None:
            return active_tracer.record_python_callback(
                callable_name=getattr(on_step_converged, "__name__", "on_step_converged"),
                reason="SOL 106 Python on_step_converged callback is Eager-only",
                depends_on=[committed.node_id],
                source_location=capture_source_location(),
            )
        return committed

    assert state_bag is not None
    return state_bag.get_sol106_result("sol106.result")


def trace_canonical_sequence(
    sol_type: str,
    sequence_runner: Callable[[TracedValue], Any],
) -> str:
    """对标准 Python 求解序列做实时图追踪，冻结输出供纯 Rust 回放的 Portable 工作流 JSON。"""
    with trace_workflow(
        sol_type,
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": sol_type},
        canonical=True,
    ) as workflow:
        sequence_runner(workflow.external_session())
    return workflow.freeze()
