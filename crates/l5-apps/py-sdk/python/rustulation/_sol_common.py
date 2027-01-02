"""标准求解序列（SOL 101–112）共享的白盒工作流构建器。

本模块将底层 `StateBag` 槽位命名与 `ops.invoke_op` 样板封装为望文生义的有限元步骤方法，
让 `sol_101.py` ～ `sol_112.py` 既保持像 NASTRAN DMAP 一样直观易读，又保证追踪冻结出的
`crates/l4-methods/control/workflows/sol_*.workflow.json` 与纯 Rust `PortableExecutor` 字节级一致。
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from ._native import CscMatrix, FieldBuffer, Session, StateBag
from . import ops
from .trace import ExecutionTier, TracedValue, capture_source_location, get_active_tracer, trace_workflow

PostProcessHook = Callable[[Any], FieldBuffer | Sequence[FieldBuffer] | None]
CustomAlgebraicPassHook = tuple[Callable[..., Any], Callable[..., Any]]


class SolPipeline:
    """面向单个求解序列槽位前缀（如 ``sol101``）的语义化微算子管线封装。"""

    def __init__(
        self,
        session: Session | TracedValue,  # 当前求解会话（Eager 模式为 Session，Trace 模式为 TracedValue）
        state_bag: StateBag | None,      # 运行时中间矩阵/场数据容器（Trace 模式下为 None）
        slot_prefix: str,                # StateBag 槽位命名空间前缀（例如 "sol101"、"sol103"）
    ) -> None:
        self.session = session           # 保存底层会话或追踪句柄
        self.state_bag = state_bag       # 保存共享 StateBag，用于算子间零拷贝传参
        self.slot_prefix = slot_prefix   # 保存当前求解序列的槽位前缀

    def slot(self, name: str) -> str:
        """拼接带命名空间前缀的完整 StateBag 槽位名（例如 ``sol101.physical``）。"""
        return f"{self.slot_prefix}.{name}"

    def invoke(
        self,
        operator_id: str,                # 注册表中的底层 Rust 微算子 ID
        *,
        inputs: dict[str, str],          # 输入参数名 -> 相对槽位名映射
        params: dict[str, Any],          # 传递给微算子的结构化 JSON 参数字典
        outputs: dict[str, str],         # 输出参数名 -> 相对槽位名映射
        node_id: str,                    # 工作流 DAG 中的唯一节点名称
        depends_on: list[str] | None,    # 前置依赖节点 ID 列表（用于冻结 DAG 拓扑排序）
        value_kind: str = "op_output",   # 追踪模式下的节点输出类型标记
    ) -> Any:
        """调用单个已注册 Rust 微算子，在 Eager 模式下立即执行，在 Trace 模式下记录图节点。"""
        return ops.invoke_op(
            self.session,
            operator_id,
            state_bag=self.state_bag,
            inputs={key: self.slot(slot_name) for key, slot_name in inputs.items()},
            params=params,
            outputs={key: self.slot(slot_name) for key, slot_name in outputs.items()},
            node_id=node_id,
            depends_on=depends_on,
            value_kind=value_kind,
        )

    # -------------------------------------------------------------------------
    # 一、物理装配阶段（刚度矩阵 K、质量矩阵 M、几何刚度 K_g、动载荷）
    # -------------------------------------------------------------------------

    def assemble_linear_stiffness(
        self,
        *,
        params: dict[str, Any],          # 装配配置（是否包含载荷、存储格式、确定性开关等）
        output_slot: str = "physical",   # 输出物理系统槽位名（默认 physical）
        node_id: str = "assemble_linear",# DAG 节点名
        after_node: str | None = None,   # 前置节点名（None 表示无前置依赖）
    ) -> Any:
        """组装物理空间线性刚度矩阵 K（及可选外载荷 f_ext、约束集与局部坐标系）。"""
        return self.invoke(
            "fem.assemble_linear",
            inputs={},
            params=params,
            outputs={"physical": output_slot},
            node_id=node_id,
            depends_on=[] if after_node is None else [after_node],
        )

    def assemble_stiffness_and_mass(
        self,
        *,
        deterministic: bool,             # 是否强制单线程确定性装配（保证位级可复现）
        coupled_mass: bool | None,       # 质量矩阵类型：True=一致质量，False=集中质量，None=沿用算例设置
        captured_mass_matrices: list[CscMatrix] | None = None,  # 若传入列表，则额外捕获一份只读质量矩阵 M
    ) -> None:
        """组装广义特征值与动力学分析所需的无载荷刚度矩阵 K 与质量矩阵 M。"""
        self.assemble_linear_stiffness(
            params={"deterministic": deterministic, "include_loads": False, "storage": "SymmetricLower"},
            output_slot="physical",
            node_id="assemble_linear",
            after_node=None,
        )
        self.invoke(
            "fem.assemble_mass",
            inputs={"physical": "physical"},
            params={"coupled_mass": coupled_mass, "storage": "SymmetricLower"},
            outputs={"mass": "mass"},
            node_id="assemble_mass",
            depends_on=["assemble_linear"],
        )
        if captured_mass_matrices is not None and self.state_bag is not None and not captured_mass_matrices:
            captured_mass_matrices.append(self.state_bag.get_matrix(self.slot("mass")))

    def assemble_geometric_stiffness(
        self,
        *,
        preload_result_slot: str = "preload_result",   # 预应力静力工况恢复结果槽位名
        output_slot: str = "geom_stiffness",           # 输出几何刚度矩阵 K_g 槽位名
        after_node: str = "assemble_linear",           # 前置节点名
    ) -> Any:
        """根据预载荷静力应力场组装线性屈曲所需的几何刚度矩阵 K_g(u_static)。"""
        return self.invoke(
            "fem.assemble_geometric_stiffness",
            inputs={"physical": "physical", "preload_result": preload_result_slot},
            params={"storage": "SymmetricLower"},
            outputs={"geom_stiffness": output_slot},
            node_id="assemble_geom_stiffness",
            depends_on=[after_node],
        )

    def assemble_dynamic_loads(self, *, after_node: str = "assemble_mass") -> Any:
        """组装频响分析（SOL 108 / 111）所需的频域复载荷向量 F(ω) 与扫频表。"""
        return self.invoke(
            "fem.assemble_dynamic_load",
            inputs={"physical": "physical"},
            params={},
            outputs={"dynamic_load": "dynamic_load"},
            node_id="assemble_dynamic_load",
            depends_on=[after_node],
        )

    def assemble_transient_loads(self, *, after_node: str = "assemble_mass") -> Any:
        """组装瞬态动力学（SOL 109 / 112）所需的时域激励载荷 F(t) 与时间步表。"""
        return self.invoke(
            "fem.assemble_transient_load",
            inputs={"physical": "physical"},
            params={},
            outputs={"transient_load": "transient_load"},
            node_id="assemble_transient_load",
            depends_on=[after_node],
        )

    # -------------------------------------------------------------------------
    # 二、代数变换 Pass 链（对应 NASTRAN DMAP 的局部旋转、MCE/SCE、AutoSPC、缩放重排）
    # -------------------------------------------------------------------------

    def apply_local_frame_rotation(
        self,
        *,
        enabled: bool,                   # 是否将刚度/载荷旋转至节点局部输出坐标系 CD
        physical_slot: str = "physical", # 物理系统输入槽位
        algebraic_slot: str = "algebraic",  # 变换后代数系统输出槽位
        node_id: str = "pass_local_rotation",
        after_node: str = "assemble_linear",
    ) -> Any:
        """执行节点局部坐标系旋转变换（K_loc = T^T K T, f_loc = T^T f）。"""
        return self.invoke(
            "pass.apply",
            inputs={"physical": physical_slot},
            params={"enabled": enabled, "pass": "local_rotation"},
            outputs={"algebraic": algebraic_slot},
            node_id=node_id,
            depends_on=[after_node],
        )

    def apply_boundary_constraints(
        self,
        *,
        method: str,                     # 约束施加方法："elimination"（消元）| "penalty"（罚函数）| "lagrange"（拉格朗日乘子）
        penalty_alpha: float | None = None,        # 罚函数刚度系数（仅 penalty 模式生效）
        penalty_cond_warn: float | None = None,    # 罚函数条件数告警阈值
        physical_slot: str = "physical",
        algebraic_slot: str = "algebraic",
        node_id: str = "pass_constraint",
        after_node: str = "pass_local_rotation",
    ) -> Any:
        """施加边界条件 SPC 与多点约束 MPC/RBE2/RBE3/*TIE，约减或增广线性系统。"""
        params: dict[str, Any] = {"pass": method}
        if penalty_alpha is not None:
            params["alpha"] = penalty_alpha
        if penalty_cond_warn is not None:
            params["cond_warn_threshold"] = penalty_cond_warn
        return self.invoke(
            "pass.apply",
            inputs={"algebraic": algebraic_slot, "physical": physical_slot},
            params=params,
            outputs={"algebraic": algebraic_slot},
            node_id=node_id,
            depends_on=[after_node],
        )

    def apply_auto_spc(
        self,
        *,
        enabled: bool | None,            # 是否自动约束奇异/零刚度自由度（如平面壳面内钻孔转角）
        tol: float,                      # 判定奇异自由度的对角刚度容差
        physical_slot: str = "physical",
        algebraic_slot: str = "algebraic",
        node_id: str = "pass_auto_spc",
        after_node: str = "pass_constraint",
    ) -> Any:
        """自动检测并约束奇异自由度（AutoSPC，拉格朗日鞍点系统下会自动拒绝以防误锁）。"""
        return self.invoke(
            "pass.apply",
            inputs={"algebraic": algebraic_slot, "physical": physical_slot},
            params={"enabled": enabled, "pass": "auto_spc", "tol": tol},
            outputs={"algebraic": algebraic_slot},
            node_id=node_id,
            depends_on=[after_node],
        )

    def apply_matrix_scaling(
        self,
        *,
        enabled: bool,                   # 是否启用行列平衡缩放（Equilibration Scaling）以改善病态条件数
        after_node: str = "pass_auto_spc",
    ) -> Any:
        """对约减后的代数矩阵执行行列平衡缩放。"""
        return self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={"enabled": enabled, "pass": "scaling"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_scaling",
            depends_on=[after_node],
        )

    def apply_dof_reordering(
        self,
        *,
        enabled: bool,                   # 是否启用降填充自由度重排（RCM / AMD）
        after_node: str = "pass_scaling",
    ) -> Any:
        """对稀疏矩阵执行降填充自由度重排，减小稀疏分解内存占用。"""
        return self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={"enabled": enabled, "pass": "reordering"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_reordering",
            depends_on=[after_node],
        )

    def expand_symmetric_storage(
        self,
        *,
        enabled: bool | None,            # 是否将对称下三角矩阵展开为全稀疏格式（None=按求解器要求自动判断）
        solver: str,                     # 目标线性求解器名称（用于判断是否需要全存储格式）
        after_node: str = "pass_reordering",
    ) -> Any:
        """当目标求解器（如 LU / GMRES）需要一般稀疏格式时，将对称下三角矩阵显式展开为完整矩阵。"""
        return self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={"enabled": enabled, "pass": "expand_symmetry", "solver": solver},
            outputs={"algebraic": "algebraic"},
            node_id="pass_expand_symmetry",
            depends_on=[after_node],
        )

    def apply_homogeneous_constraint_passes(
        self,
        *,
        companion_matrix_slot: str,      # 随刚度 K 同步变换的伴随矩阵槽位（"mass" 或 "geom_stiffness"）
        after_node: str,                 # 前置节点 ID
        enable_local_rotation: bool,     # 是否对 (K, B) 同步做节点局部坐标系旋转
        enable_auto_spc: bool | None,    # 是否对奇异自由度执行齐次 AutoSPC 消元
        auto_spc_tol: float,             # AutoSPC 刚度奇异判定容差
    ) -> None:
        """对广义特征值/动力学矩阵对 (K, M) 或 (K, K_g) 同步施加局部旋转、齐次约束消元与 AutoSPC。"""
        self.invoke(
            "pass.apply",
            inputs={"companion": companion_matrix_slot, "physical": "physical"},
            params={"enabled": enable_local_rotation, "homogeneous_constraints": True, "pass": "local_rotation"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_local_rotation",
            depends_on=[after_node],
        )
        self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
            params={"homogeneous_constraints": True, "pass": "elimination"},
            outputs={"algebraic": "algebraic"},
            node_id="pass_constraint",
            depends_on=["pass_local_rotation"],
        )
        self.invoke(
            "pass.apply",
            inputs={"algebraic": "algebraic", "physical": "physical"},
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

    # -------------------------------------------------------------------------
    # 三、数值求解阶段（线性、特征值、频响、瞬态、非线性增量）
    # -------------------------------------------------------------------------

    def solve_linear_system(
        self,
        *,
        params: dict[str, Any],          # 线性求解器参数（solver / precond / tol / max_iters / restart / deterministic）
        physical_slot: str = "physical",
        algebraic_slot: str = "algebraic",
        solution_slot: str = "solution",
        node_id: str = "solve_linear",
        after_node: str = "pass_expand_symmetry",
    ) -> Any:
        """求解约减线性方程组 K_red * u_red = f_red（支持 3 阶段直接分解缓存复用或 Krylov 迭代）。"""
        return self.invoke(
            "solver.linear",
            inputs={"algebraic": algebraic_slot, "physical": physical_slot},
            params=params,
            outputs={"solution": solution_slot},
            node_id=node_id,
            depends_on=[after_node],
        )

    def solve_eigenmodes(
        self,
        *,
        num_modes: int | None,           # 需提取的模态阶数（None=沿用输入卡片 EIGRL）
        v1_hz: float | None,             # 频率检索下界（Hz）
        v2_hz: float | None,             # 频率检索上界（Hz）
        shift: float | None,             # Shift-Invert 频移点（rad/s 平方；None=自动选择）
        tol: float,                      # Lanczos 特征值收敛容差
        deterministic: bool,             # 是否启用确定性求解
        after_node: str = "pass_auto_spc",
    ) -> Any:
        """求解实模态广义特征值问题 K * φ = λ * M * φ（Shift-Invert Lanczos）。"""
        return self.invoke(
            "solver.eigen",
            inputs={"algebraic": "algebraic", "physical": "physical"},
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
            depends_on=[after_node],
        )

    def solve_buckling_eigenmodes(
        self,
        *,
        num_modes: int | None,           # 需提取的屈曲模态阶数
        v1: float | None,                # 屈曲特征值 λ 检索下界
        v2: float | None,                # 屈曲特征值 λ 检索上界
        shift: float | None,             # Shift-Invert 偏移值
        tol: float,                      # 特征值收敛容差
        deterministic: bool,             # 是否启用确定性求解
        after_node: str = "pass_auto_spc",
    ) -> Any:
        """求解线性屈曲广义特征值问题 (K + λ * K_g) * φ = 0，正压缩临界荷载因子优先。"""
        return self.invoke(
            "solver.eigen",
            inputs={"algebraic": "algebraic", "physical": "physical"},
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
            depends_on=[after_node],
        )

    def solve_direct_frequency_response(
        self,
        *,
        structural_damping_g: float | None,  # 结构阻尼系数 G（覆盖 PARAM,G）
        rayleigh_alpha: float,               # Rayleigh 质量比例阻尼 α
        rayleigh_beta: float,                # Rayleigh 刚度比例阻尼 β
        deterministic: bool,                 # 是否启用确定性复数求解
        after_node: str = "pass_auto_spc",
    ) -> Any:
        """逐频点直接求解复数动力刚度方程 Z(ω) * u(ω) = F(ω)（SOL 108）。"""
        return self.invoke(
            "solver.freq_direct",
            inputs={"algebraic": "algebraic", "dynamic_load": "dynamic_load", "physical": "physical"},
            params={
                "deterministic": deterministic,
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_freq_direct",
            depends_on=[after_node],
        )

    def solve_modal_frequency_response(
        self,
        *,
        structural_damping_g: float | None,  # 模态结构阻尼系数 G
        rayleigh_alpha: float,               # Rayleigh 质量比例阻尼 α
        rayleigh_beta: float,                # Rayleigh 刚度比例阻尼 β
        after_node: str = "solve_eigen",
    ) -> Any:
        """基于模态基底 Φ 在广义模态坐标下求解频响并叠加回物理空间（SOL 111）。"""
        return self.invoke(
            "solver.freq_modal",
            inputs={
                "algebraic": "algebraic",
                "dynamic_load": "dynamic_load",
                "eigen_solution": "eigen_solution",
                "physical": "physical",
            },
            params={
                "rayleigh_alpha": rayleigh_alpha,
                "rayleigh_beta": rayleigh_beta,
                "structural_damping_g": structural_damping_g,
            },
            outputs={"subcase_result": "subcase_result"},
            node_id="solve_freq_modal",
            depends_on=[after_node],
        )

    def solve_direct_transient(
        self,
        *,
        newmark_beta: float,                 # Newmark-β 积分参数（0.25 对应无条件稳定平均加速度法）
        newmark_gamma: float,                # Newmark-γ 积分参数（0.5 对应零数值阻尼二阶精度）
        structural_damping_g: float | None,  # 等效瑞利阻尼换算用的结构阻尼 G
        rayleigh_alpha: float,               # Rayleigh 质量比例阻尼 α
        rayleigh_beta: float,                # Rayleigh 刚度比例阻尼 β
        deterministic: bool,                 # 是否启用确定性求解
        after_node: str = "pass_auto_spc",
    ) -> Any:
        """采用直接 Newmark-β 隐式积分在物理空间推进线性瞬态响应（SOL 109）。"""
        return self.invoke(
            "solver.transient_direct",
            inputs={"algebraic": "algebraic", "physical": "physical", "transient_load": "transient_load"},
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
            depends_on=[after_node],
        )

    def solve_modal_transient(
        self,
        *,
        newmark_beta: float,                 # 模态坐标 Newmark-β 积分参数
        newmark_gamma: float,                # 模态坐标 Newmark-γ 积分参数
        structural_damping_g: float | None,  # 结构阻尼系数 G
        rayleigh_alpha: float,               # Rayleigh 质量比例阻尼 α
        rayleigh_beta: float,                # Rayleigh 刚度比例阻尼 β
        after_node: str = "solve_eigen",
    ) -> Any:
        """基于模态基底 Φ 在广义模态坐标下解耦推进瞬态响应并还原物理位移（SOL 112）。"""
        return self.invoke(
            "solver.transient_modal",
            inputs={
                "algebraic": "algebraic",
                "eigen_solution": "eigen_solution",
                "physical": "physical",
                "transient_load": "transient_load",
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
            depends_on=[after_node],
        )

    def solve_nonlinear_static_loop(self, *, params: dict[str, Any]) -> Any:
        """执行纯 Rust 增量非线性静态牛顿循环（含回溯线搜索、自适应步长折半与状态锚点，SOL 106）。"""
        return self.invoke(
            "solver.nonlinear_loop",
            inputs={},
            params=params,
            outputs={"result": "result"},
            node_id="nonlinear_loop",
            depends_on=None,
            value_kind="sol106_loop",
        )

    # -------------------------------------------------------------------------
    # 四、物理量恢复、事务提交、应力磨平与导出阶段
    # -------------------------------------------------------------------------

    def recover_physical_displacements(
        self,
        *,
        algebraic_slot: str = "algebraic",
        solution_slot: str = "solution",
        output_slot: str = "u_phys",
        node_id: str = "recover_passes",
        after_node: str = "solve_linear",
    ) -> Any:
        """按逆序（LIFO）回放全部 Pass 的逆变换，将约减解 u_red 还原为全局物理位移 u_phys。"""
        return self.invoke(
            "pass.recover",
            inputs={"algebraic": algebraic_slot, "solution": solution_slot},
            params={"mode": "displacement"},
            outputs={"u_phys": output_slot},
            node_id=node_id,
            depends_on=[after_node],
        )

    def recover_physical_eigenmodes(
        self,
        *,
        mode: str,                           # 恢复类型："eigenmodes"（SOL 103）或 "buckling_modes"（SOL 105）
        preload_result_slot: str | None = None,  # SOL 105 关联的预应力静力工况结果槽位
        after_node: str = "solve_eigen",
    ) -> Any:
        """将约减空间特征向量 φ_red 逆变换还原为全局物理自由度振型 / 屈曲模态。"""
        inputs = {"algebraic": "algebraic", "eigen_solution": "eigen_solution", "physical": "physical"}
        if preload_result_slot is not None:
            inputs["preload_result"] = preload_result_slot
        return self.invoke(
            "pass.recover",
            inputs=inputs,
            params={"mode": mode},
            outputs={"subcase_result": "subcase_result"},
            node_id="recover_modes",
            depends_on=[after_node],
        )

    def recover_reactions_and_stresses(
        self,
        *,
        smooth_stress: bool,                 # 是否准备节点磨平所需的单元应力表
        store_as_preload: bool = False,      # 是否将本工况结果缓存为屈曲预应力基底（SOL 105 专用）
        physical_slot: str = "physical",
        algebraic_slot: str = "algebraic",
        u_phys_slot: str = "u_phys",
        output_slot: str = "subcase_result",
        node_id: str = "recover_fields",
        after_node: str = "recover_passes",
    ) -> Any:
        """由全局物理位移恢复支座反力、单元高斯点应力/应变、约束残差 ||Cu - g|| 与整体力平衡误差。"""
        return self.invoke(
            "fem.recover_fields",
            inputs={"algebraic": algebraic_slot, "physical": physical_slot, "u_phys": u_phys_slot},
            params={"smooth_stress": smooth_stress, "store_as_preload": store_as_preload},
            outputs={"subcase_result": output_slot},
            node_id=node_id,
            depends_on=[after_node],
        )

    def commit_subcases(
        self,
        subcase_body: Callable[[int | None, int | None], Any],  # 单工况计算体函数
        *,
        sol_type: str,                       # 求解序列名（如 "sol_101"、"sol_103"）
        value_kind: str,                     # 追踪结果节点类型名（如 "sol101_result"）
        subcases: list[int] | None,          # 指定要运行的工况 ID 列表（None=全部工况）
        selection: str = "all",              # 工况筛选模式（"all" 或 "buckling"）
        attempt_id: int = 0,                 # 单调递增事务提交编号（SOL 101 事务隔离用）
    ) -> Any:
        """遍历全部目标工况执行求解体（自动跨工况复用分解缓存），并将校验通过的结果原子提交至会话快照。"""
        loop_handle = ops.for_each_subcase(
            self.session,
            subcase_body,
            state_bag=self.state_bag,
            subcases=subcases,
            selection=selection,
            attempt_id=attempt_id,
            node_id="for_each_subcase",
        )
        return self.invoke(
            "control.commit_attempt",
            inputs={"accumulator": "accumulator"},
            params={"sol_type": sol_type},
            outputs={"result": "result"},
            node_id="commit_attempt",
            depends_on=[loop_handle.node_id] if isinstance(loop_handle, TracedValue) else None,
            value_kind=value_kind,
        )

    def commit_single_result(
        self,
        *,
        sol_type: str,                       # 求解序列名（如 "sol_106"）
        value_kind: str,                     # 追踪结果节点类型名
        after_handle: Any,                   # 前置算子返回的句柄（用于 Trace 模式串联依赖）
    ) -> Any:
        """将单个已求解结果原子提交至会话快照（用于无多工况循环的 SOL 106）。"""
        return self.invoke(
            "control.commit_attempt",
            inputs={"result": "result"},
            params={"sol_type": sol_type},
            outputs={"result": "result"},
            node_id="commit_attempt",
            depends_on=[after_handle.node_id] if isinstance(after_handle, TracedValue) else None,
            value_kind=value_kind,
        )

    def smooth_nodal_stresses(
        self,
        *,
        method: str,                         # 应力节点磨平算法（默认 "element_property"）
        per_property_group: bool,            # 是否按属性/材料分组独立磨平（避免跨材料界面虚假平均）
        after_handle: Any,                   # 前置提交句柄
    ) -> Any:
        """按属性组将单元高斯点应力磨平外推至节点，便于云图显示与 VTU 导出。"""
        return self.invoke(
            "io.smooth_stresses",
            inputs={"result": "result"},
            params={"method": method, "per_property_group": per_property_group},
            outputs={"smoothed": "smoothed"},
            node_id="smooth_stresses",
            depends_on=[after_handle.node_id] if isinstance(after_handle, TracedValue) else None,
            value_kind="smoothed_stresses",
        )

    def export_vtu_results(
        self,
        *,
        output_dir: str,                     # VTU / PVD 导出目录路径
        branch_id: str,                      # 导出记录所属快照分支名
        include_smoothed: bool,              # 是否同步导出节点磨平应力场
        after_handle: Any | None = None,     # Trace 模式下的前置依赖节点句柄
    ) -> Any:
        """将求解结果导出为 ParaView 可直接打开的二进制 Base64 VTU / PVD 序列文件。"""
        return self.invoke(
            "io.export_vtu",
            inputs={"result": "result"},
            params={
                "branch_id": branch_id,
                "include_smoothed": include_smoothed,
                "output_dir": output_dir,
                "step_id": 0,
            },
            outputs={},
            node_id="export_vtu",
            depends_on=[after_handle.node_id] if isinstance(after_handle, TracedValue) else None,
            value_kind="export_report",
        )


def apply_custom_algebraic_passes(
    state_bag: StateBag | None,              # Eager 模式共享 StateBag
    algebraic_slot: str,                     # 代数系统完整槽位名（例如 "sol101.algebraic"）
    custom_passes: Sequence[CustomAlgebraicPassHook] | None,  # 用户自定义的 (前向变换, 逆向恢复) 回调对
    *,
    after_node: str,                         # 前置 DAG 节点 ID
    reason: str,                             # 若在 Trace 模式下触发冻结，给出的不可移植诊断说明
) -> tuple[str, list[tuple[Callable[..., Any], bool, Any]]]:
    """执行或记录用户自定义 Python 代数变换回调（仅 Eager 可执行；Trace 冻结时自动报错定位）。"""
    if not custom_passes:
        return after_node, []
    tracer = get_active_tracer()
    if tracer is not None:
        caller_location = capture_source_location()
        last_node_id = after_node
        for index, hook in enumerate(custom_passes):
            callback_name = getattr(hook[0], "__name__", f"custom_pass_{index}")
            recorded = tracer.record_python_callback(
                callable_name=callback_name,
                reason=reason,
                depends_on=[last_node_id],
                source_location=caller_location,
            )
            last_node_id = recorded.node_id
        return last_node_id, []

    assert state_bag is not None
    current_algebraic = state_bag.get_algebraic_system(algebraic_slot)
    unwind_stack: list[tuple[Callable[..., Any], bool, Any]] = []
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
    state_bag.set_algebraic_system(algebraic_slot, current_algebraic)
    return after_node, unwind_stack


def unwind_custom_algebraic_passes(
    state_bag: StateBag | None,              # Eager 模式共享 StateBag
    solution_slot: str,                      # 约减解完整槽位名（例如 "sol101.solution"）
    unwind_stack: Sequence[tuple[Callable[..., Any], bool, Any]],  # 前向变换阶段压栈的逆向恢复列表
) -> None:
    """按严格后进先出（LIFO）顺序回放用户自定义 Python 代数 Pass 的逆向恢复回调。"""
    if not unwind_stack:
        return
    assert state_bag is not None
    solution_buffer = state_bag.get_linear_solution(solution_slot)
    solution_array = solution_buffer.as_numpy()
    for recover_fn, has_token, user_token in reversed(unwind_stack):
        recovered_array = recover_fn(solution_array, user_token) if has_token else recover_fn(solution_array)
        solution_buffer = FieldBuffer("u_red", recovered_array, location="Dof")
        solution_array = solution_buffer.as_numpy()
    state_bag.set_linear_solution(solution_slot, solution_buffer)


def finalize_traced_post_ops(
    committed_handle: Any,                   # 已提交结果的 TracedValue 句柄
    post_ops: Sequence[PostProcessHook] | None,  # 用户自定义后处理回调列表
    *,
    reason: str,                             # 不可移植错误提示语
) -> TracedValue:
    """在 Trace 模式下记录自定义 Python 后处理回调，以便冻结校验能精确定位调用行号。"""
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


def run_post_ops(
    subcase_result: Any,                     # 单个工况的求解结果对象
    post_ops: Sequence[PostProcessHook] | None,  # 用户自定义后处理函数列表
) -> list[FieldBuffer]:
    """在 Eager 模式下依次执行用户自定义后处理算子，收集生成的自定义 FieldBuffer 场。"""
    if not post_ops:
        return []
    produced_fields: list[FieldBuffer] = []
    for hook_fn in post_ops:
        output = hook_fn(subcase_result)
        if output is None:
            continue
        if isinstance(output, FieldBuffer):
            produced_fields.append(output)
        else:
            produced_fields.extend(output)
    return produced_fields


def trace_canonical_sequence(
    sol_type: str,                           # 标准求解序列名（如 "sol_101"）
    sequence_runner: Callable[[TracedValue], Any],  # 对应的 `run_sol_XXX` 函数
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
