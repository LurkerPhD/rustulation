"""白盒求解序列共享的 PyTorch 风格值传递数据流原语。

本模块严格保持**序列无关（SOL-agnostic）**：不包含任何特定求解序列的专属逻辑、名称或事务分支，
只提供所有标准序列与用户自定义序列通用的基础原语：
- 值传递句柄（``PhysicalHandle``、``AlgebraicHandle``、``SolutionHandle``、``MatrixHandle`` 等），
  自带底层槽位、DAG 依赖与原地覆写防误用版本校验；
- 通用工作流编排上下文（``WorkflowFlow`` / ``CommittedResultHandle`` / ``execute_subcase_sequence``）；
- 统一实时图追踪冻结入口（``trace_canonical_sequence``）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, StateBag
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

PostProcessHook = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
CustomAlgebraicPassHook = tuple[Callable[..., Any], Callable[..., Any]]


# =============================================================================
# 一、通用底层运行时（仅管理会话、StateBag 命名空间与槽位版本，不感知具体求解序列）
# =============================================================================


class _WorkflowRuntime:
    """管理单次工作流的会话、共享 StateBag、槽位命名空间及原地覆写版本号。"""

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
        self._slot_versions: dict[str, int] = {}

    def slot(self, relative_name: str) -> str:
        return f"{self.slot_prefix}.{relative_name}"

    def bump_slot_version(self, relative_name: str) -> int:
        next_version = self._slot_versions.get(relative_name, 0) + 1
        self._slot_versions[relative_name] = next_version
        return next_version

    def check_slot_version(self, relative_name: str, expected_version: int) -> None:
        current_version = self._slot_versions.get(relative_name, 0)
        if expected_version != current_version:
            raise RuntimeError(
                f"检测到过期句柄复用：槽位 {self.slot(relative_name)!r} 的句柄版本为 {expected_version}，"
                f"但已被后续原地变换更新至版本 {current_version}。"
                f"请按线性链式传递新返回的句柄，或在需要分叉时重新装配物理系统。"
            )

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
# 二、PyTorch 风格值传递句柄（类似 Tensor / fx.Proxy：自动携带槽位、依赖与版本）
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
    """经可逆 Pass 链变换后的代数线性系统句柄（K_red, f_red、逆变换栈与防过期版本号）。"""

    physical_slot: str = "physical"
    slot_version: int = 0
    custom_unwind_stack: tuple[tuple[Callable[..., Any], bool, Any], ...] = field(default=())

    def _prefixed(self, base: str) -> str:
        return f"{self.stage_prefix}{base}"

    def _ensure_fresh(self) -> None:
        self._rt.check_slot_version(self.slot, self.slot_version)

    def _next_handle(
        self,
        *,
        node_id: str,
        custom_unwind_stack: tuple[tuple[Callable[..., Any], bool, Any], ...] | None = None,
    ) -> AlgebraicHandle:
        next_version = self._rt.bump_slot_version(self.slot)
        return AlgebraicHandle(
            self._rt,
            slot=self.slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.physical_slot,
            slot_version=next_version,
            custom_unwind_stack=self.custom_unwind_stack if custom_unwind_stack is None else custom_unwind_stack,
        )

    def apply_constraints(
        self,
        method: str,                                # 约束方法："elimination" | "penalty" | "lagrange"
        *,
        penalty_alpha: float | None = None,         # 罚函数刚度系数（仅 penalty 模式生效）
        penalty_cond_warn: float | None = None,     # 罚函数条件数告警阈值
    ) -> AlgebraicHandle:
        """施加 SPC 单点约束与 MPC/RBE2/RBE3/*TIE 多点约束，返回约减或增广后的新代数系统。"""
        self._ensure_fresh()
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
        return self._next_handle(node_id=node_id)

    def apply_auto_spc(self, *, enabled: bool | None, tol: float) -> AlgebraicHandle:
        """自动检测并约束零刚度奇异自由度（AutoSPC），返回处理后的代数系统。"""
        self._ensure_fresh()
        node_id = self._prefixed("pass_auto_spc")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "auto_spc", "tol": tol},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return self._next_handle(node_id=node_id)

    def scale(self, *, enabled: bool) -> AlgebraicHandle:
        """对约减矩阵执行行列平衡缩放以改善病态条件数。"""
        self._ensure_fresh()
        node_id = self._prefixed("pass_scaling")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "scaling"},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return self._next_handle(node_id=node_id)

    def reorder(self, *, enabled: bool) -> AlgebraicHandle:
        """执行降填充自由度重排（RCM/AMD），压缩稀疏分解内存。"""
        self._ensure_fresh()
        node_id = self._prefixed("pass_reordering")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "reordering"},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return self._next_handle(node_id=node_id)

    def expand_symmetry(self, *, enabled: bool | None, solver: str) -> AlgebraicHandle:
        """当目标求解器（如 LU/GMRES）要求全稀疏格式时，展开对称下三角矩阵。"""
        self._ensure_fresh()
        node_id = self._prefixed("pass_expand_symmetry")
        self._rt.invoke(
            "pass.apply",
            inputs={"algebraic": self.slot, "physical": self.physical_slot},
            params={"enabled": enabled, "pass": "expand_symmetry", "solver": solver},
            outputs={"algebraic": self.slot},
            node_id=node_id,
            depends_on=[self.node_id],
        )
        return self._next_handle(node_id=node_id)

    def apply_custom_passes(
        self,
        custom_passes: Sequence[CustomAlgebraicPassHook] | None,
        *,
        reason: str = "Custom Python algebraic pass is Eager-only",
    ) -> AlgebraicHandle:
        """执行用户自定义 Python 代数变换回调（仅 Eager 可执行；Trace 冻结时精确定位行号报错）。"""
        self._ensure_fresh()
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
            return self._next_handle(node_id=last_node)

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
        return self._next_handle(node_id=self.node_id, custom_unwind_stack=tuple(unwind_stack))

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
        self._ensure_fresh()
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
        self._ensure_fresh()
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
        self._ensure_fresh()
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
        self._ensure_fresh()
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
        self._ensure_fresh()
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
        """在物理坐标下逐频点直接求解复数动力刚度方程 Z(ω) * u(ω) = F(ω)。"""
        self._ensure_fresh()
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
        """基于模态基底 Φ 在广义坐标下求解频响并叠加回物理空间。"""
        self._ensure_fresh()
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
        """在物理坐标下以 Newmark-β 隐式积分推进线性瞬态响应。"""
        self._ensure_fresh()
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
        """基于模态基底 Φ 在广义模态坐标下解耦推进瞬态响应并还原物理时程。"""
        self._ensure_fresh()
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
        version = self._rt.bump_slot_version(algebraic_slot)
        return AlgebraicHandle(
            self._rt,
            slot=algebraic_slot,
            node_id=node_id,
            stage_prefix=self.stage_prefix,
            physical_slot=self.slot,
            slot_version=version,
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
        version = self._rt.bump_slot_version("algebraic")
        return AlgebraicHandle(
            self._rt,
            slot="algebraic",
            node_id="pass_auto_spc",
            stage_prefix=self.stage_prefix,
            physical_slot=self.slot,
            slot_version=version,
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
        system._ensure_fresh()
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
# 三、通用工作流编排与结果后处理原语（100% 序列无关）
# =============================================================================


@dataclass(frozen=True)
class CommittedResultHandle:
    """已原子提交的工作流结果句柄，支持链式应力磨平、回调追踪与 VTU 导出。"""

    _rt: _WorkflowRuntime
    current_value: Any

    @property
    def traced_value(self) -> TracedValue:
        assert isinstance(self.current_value, TracedValue)
        return self.current_value

    def smooth_stresses(
        self,
        *,
        method: str = "element_property",
        per_property_group: bool = True,
    ) -> CommittedResultHandle:
        """按属性组将单元高斯点应力外推磨平至节点（通用 ``io.smooth_stresses`` 算子）。"""
        next_val = self._rt.invoke(
            "io.smooth_stresses",
            inputs={"result": "result"},
            params={"method": method, "per_property_group": per_property_group},
            outputs={"smoothed": "smoothed"},
            node_id="smooth_stresses",
            depends_on=[self.current_value.node_id] if isinstance(self.current_value, TracedValue) else None,
            value_kind="smoothed_stresses",
        )
        return CommittedResultHandle(self._rt, next_val)

    def record_post_ops_if_tracing(
        self,
        post_ops: Sequence[PostProcessHook] | None,
        *,
        reason: str,
    ) -> CommittedResultHandle:
        """在 Trace 模式下记录自定义 Python 后处理回调，冻结时精准定位用户调用行号。"""
        if not self._rt.is_trace_mode or not post_ops:
            return self
        tracer = get_active_tracer()
        assert tracer is not None and isinstance(self.current_value, TracedValue)
        caller_location = capture_source_location()
        current = self.current_value
        for index, hook_fn in enumerate(post_ops):
            current = tracer.record_python_callback(
                callable_name=getattr(hook_fn, "__name__", f"post_op_{index}"),
                reason=reason,
                depends_on=[current.node_id],
                source_location=caller_location,
            )
        return CommittedResultHandle(self._rt, current)

    def record_callback_if_tracing(
        self,
        callback: Callable[..., Any] | None,
        *,
        default_name: str,
        reason: str,
    ) -> CommittedResultHandle:
        """在 Trace 模式下记录单个不可移植 Python 回调（如自定义步进监听钩子）。"""
        if not self._rt.is_trace_mode or callback is None:
            return self
        tracer = get_active_tracer()
        assert tracer is not None and isinstance(self.current_value, TracedValue)
        recorded = tracer.record_python_callback(
            callable_name=getattr(callback, "__name__", default_name),
            reason=reason,
            depends_on=[self.current_value.node_id],
            source_location=capture_source_location(),
        )
        return CommittedResultHandle(self._rt, recorded)

    def export_vtu_traced(
        self,
        output_dir: str | Path,
        *,
        branch_id: str = "main",
        include_smoothed: bool = True,
    ) -> CommittedResultHandle:
        """在 Trace 模式下挂载通用 ``io.export_vtu`` 导出节点。"""
        assert isinstance(self.current_value, TracedValue)
        next_val = self._rt.invoke(
            "io.export_vtu",
            inputs={"result": "result"},
            params={
                "branch_id": branch_id,
                "include_smoothed": include_smoothed,
                "output_dir": str(output_dir),
                "step_id": 0,
            },
            outputs={},
            node_id="export_vtu",
            depends_on=[self.current_value.node_id],
            value_kind="export_report",
        )
        return CommittedResultHandle(self._rt, next_val)

    def export_vtu_eager(
        self,
        output_dir: str | Path,
        *,
        branch_id: str = "main",
        include_smoothed: bool = True,
        subcase_ids: Sequence[int] = (),
        extra_fields_by_subcase: dict[int, list[FieldBuffer]] | None = None,
    ) -> dict[str, Any]:
        """在 Eager 模式下导出 VTU/PVD 文件（有自定义衍生场时逐工况附带导出）。"""
        assert isinstance(self._rt.session, Session)
        if extra_fields_by_subcase:
            reports = [
                self._rt.session.export_vtu(
                    str(output_dir),
                    subcase_id=subcase_id,
                    branch_id=branch_id,
                    step_id=0,
                    include_smoothed=include_smoothed,
                    extra_fields=extra_fields_by_subcase.get(subcase_id),
                )
                for subcase_id in subcase_ids
            ]
            return reports[-1] if len(reports) == 1 else {"subcases": reports}
        return self._rt.invoke(
            "io.export_vtu",
            inputs={"result": "result"},
            params={
                "branch_id": branch_id,
                "include_smoothed": include_smoothed,
                "output_dir": str(output_dir),
                "step_id": 0,
            },
            outputs={},
            node_id="export_vtu",
            depends_on=None,
        )


class WorkflowFlow:
    """面向任意求解序列的通用编排入口（自动统一 Eager 与 Trace 模式）。"""

    def __init__(
        self,
        session: Session | TracedValue,
        *,
        slot_prefix: str,
        capture_mass: bool = False,
        capture_geom_stiffness: bool = False,
    ) -> None:
        is_trace_mode = get_active_tracer() is not None
        state_bag = None if is_trace_mode else StateBag()
        self._rt = _WorkflowRuntime(
            session,
            state_bag,
            slot_prefix,
            capture_mass=capture_mass,
            capture_geom_stiffness=capture_geom_stiffness,
        )
        self._subcase_flow = SubcaseFlow(self._rt)

    @property
    def is_trace_mode(self) -> bool:
        return self._rt.is_trace_mode

    @property
    def state_bag(self) -> StateBag | None:
        return self._rt.state_bag

    @property
    def runtime(self) -> _WorkflowRuntime:
        return self._rt

    def run_subcases(
        self,
        solve_subcase: Callable[[SubcaseFlow], FieldHandle],
        *,
        sol_type: str,
        value_kind: str,
        subcases: list[int] | None = None,
        selection: str = "all",
        attempt_id: int = 0,
    ) -> CommittedResultHandle:
        """遍历全部目标工况执行 ``solve_subcase`` 并将结果原子提交至会话。"""

        def _subcase_body(subcase_id: int | None, _preload_id: int | None) -> Any:
            self._rt.current_subcase_id = subcase_id
            outcome = solve_subcase(self._subcase_flow)
            return outcome.raw_value if isinstance(outcome, FlowHandle) else outcome

        loop_handle = ops.for_each_subcase(
            self._rt.session,
            _subcase_body,
            state_bag=self._rt.state_bag,
            subcases=subcases,
            selection=selection,
            attempt_id=attempt_id,
            node_id="for_each_subcase",
        )
        committed = self._rt.invoke(
            "control.commit_attempt",
            inputs={"accumulator": "accumulator"},
            params={"sol_type": sol_type},
            outputs={"result": "result"},
            node_id="commit_attempt",
            depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
            value_kind=value_kind,
        )
        return CommittedResultHandle(self._rt, committed)

    def run_single_operator_and_commit(
        self,
        operator_id: str,
        *,
        params: dict[str, Any],
        node_id: str,
        loop_value_kind: str,
        sol_type: str,
        result_value_kind: str,
    ) -> CommittedResultHandle:
        """执行单个顶层求解微算子（输出到 ``result`` 槽位）并原子提交至会话。"""
        op_handle = self._rt.invoke(
            operator_id,
            inputs={},
            params=params,
            outputs={"result": "result"},
            node_id=node_id,
            depends_on=None,
            value_kind=loop_value_kind,
        )
        committed = self._rt.invoke(
            "control.commit_attempt",
            inputs={"result": "result"},
            params={"sol_type": sol_type},
            outputs={"result": "result"},
            node_id="commit_attempt",
            depends_on=[op_handle.node_id] if isinstance(op_handle, TracedValue) else None,
            value_kind=result_value_kind,
        )
        return CommittedResultHandle(self._rt, committed)


def collect_post_ops(
    subcase_results: dict[int, Any],
    post_ops: Sequence[PostProcessHook] | None,
) -> dict[int, list[FieldBuffer]]:
    """在 Eager 模式下对全部工况依次执行用户自定义后处理回调并收集衍生场。"""
    if not post_ops:
        return {}
    collected: dict[int, list[FieldBuffer]] = {}
    for subcase_id, subcase_result in subcase_results.items():
        produced: list[FieldBuffer] = []
        for hook_fn in post_ops:
            output = hook_fn(subcase_result)
            if output is None:
                continue
            if isinstance(output, FieldBuffer):
                produced.append(output)
            else:
                produced.extend(output)
        if produced:
            collected[subcase_id] = produced
    return collected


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
    """运行通用多工况序列（供任意标准或自定义多工况求解序列复用），自动处理 Eager 与 Trace。"""
    flow = WorkflowFlow(
        session,
        slot_prefix=slot_prefix,
        capture_mass=capture_mass,
        capture_geom_stiffness=capture_geom_stiffness,
    )
    committed = flow.run_subcases(
        solve_subcase,
        sol_type=sol_type,
        value_kind=value_kind,
        subcases=subcases,
        selection=selection,
    )
    committed = committed.record_post_ops_if_tracing(post_ops, reason=post_op_reason)
    if flow.is_trace_mode:
        return committed.traced_value

    assert flow.state_bag is not None
    raw_result = getattr(flow.state_bag, result_getter)(flow.runtime.slot("result"))
    subcase_results = raw_result.subcases()
    custom_fields = collect_post_ops(subcase_results, post_ops)
    return build_output(raw_result, subcase_results, custom_fields, flow.runtime)


def trace_canonical_sequence(
    sol_type: str,
    sequence_runner: Callable[[TracedValue], Any],
) -> str:
    """对任意 Python 求解序列做实时图追踪，冻结输出供纯 Rust 回放的 Portable 工作流 JSON。"""
    with trace_workflow(
        sol_type,
        tier=ExecutionTier.TRACEABLE,
        metadata={"sol_type": sol_type},
        canonical=True,
    ) as workflow:
        sequence_runner(workflow.external_session())
    return workflow.freeze()
