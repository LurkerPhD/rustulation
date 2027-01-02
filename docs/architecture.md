# 仿真锈（Rustulation）架构与核心协议设计书

> 版本：v2.1（物理 5 层 18-Crate 微算子架构蓝图 · 同步基线 `master`）
> 定位：面向现代工程计算与外部 AI Agent 的**白盒、微内核、多数值方法解耦、可组合、可回滚** CAE 数值仿真框架（Apache-2.0）

---

## 1. 项目愿景、核心定位与不可违背的架构铁律

**仿真锈（Rustulation）** 是一个采用 Rust 编写、以 Python 为一等白盒前端的高性能**5 层微算子 CAE 仿真框架**，融合三类成熟架构之长：

- **PyTorch 式白盒前端与多数值方法体验**：统一 Python 入口（`rl.F` / `rl.fem` / `rl.fvm` / `rl.fdm` / `rl.geo` / `rl.sol_101..sol_112`），求解序列全貌可读可改；Eager 步进、受限 Symbolic Trace 冻结与无 Python `PortableExecutor` 重放三者共用唯一源码；
- **LLVM 式系统级 Pass 与微算子总线**：全局稀疏代数系统采用双向 `SystemPass (Forward + RecoveryStack)` + `VersionChain` 6 级失效链 + 3 阶段因子缓存（`analyze / factorize / solve`）+ `StateBag` 不可变 `Arc` 槽位与无宿主 `MicroPipeline`；
- **原生面向 AI Agent 的细粒度只读诊断与事务控制面**：底层 `control` + 薄协议壳 `mcp`（JSON-RPC 2.0）提供命名实体目录、强类型变更预览、共享 `Arc<MeshIR>` 的 Git 式快照树回滚、预算受控的**只读失败试算诊断**（`diagnosis.rs`）与结构化 `next_tools` 自愈建议。

### 六条不可违背的架构铁律（机械门禁强制执行）

1. **严格目录强化的 5 层编译期依赖防火墙（`L1 → L5`）**：
   - `crates/l{k}-*/` 内任意 crate 仅允许依赖 `crates/l1-*/` .. `crates/l{k}-*/`（`layer(dep) <= layer(crate)`），由 5 份每层独立的 `AGENTS.md` + `gate.py` 与顶层 `scripts/check_arch_invariants.py`、`m0_gates` 和 `.githooks/` 强制拦截；
   - **L1 (`l1-foundation`)**：零 workspace 依赖，外部依赖硬封顶 `{serde, serde_json, rayon, thiserror}`，零物理/网格/FEM/领域 IO 概念；
   - **L2 (`l2-math`)**：纯稀疏代数、求解器、优化器、表达式、时间积分、空间检索与跨网格传场——**零 `continuum`、零 `fem-ir`**；
   - **L3 (`l3-physics`)**：无网格点态/批量连续介质张量、本构模型与接触/摩擦/内聚界面律（`continuum::interface`）——**零 `fem-ir`、零网格/单元/DOF 概念**；
   - **L4 (`l4-methods`)**：`plugin-fem`、`plugin-fvm`、`plugin-fdm`、`plugin-mpm`、`plugin-xfem` **五向水平严格零互引**（直接及传递依赖均为零）；非 FEM 方法严禁依赖 `fem-ir`、`deck`、`plugin-io` 或 `control`；`control/src/lib.rs` 严禁直接 `pub use plugin_*::`；
   - **L5 (`l5-apps`)**：`mcp` 仅允许依赖 `{kernel, kits, fem-ir, deck, control}`（零 `plugin_*` 符号）；`plugin-tui` 与 `plugin-viz` 仅依赖 `kernel`；Python SDK 维护严格无环导入 DAG。
2. **单一真相源白盒 SOL 管线与零 SOL 编号 Rust 引擎**：
   - 全部 NASTRAN 求解序列（`SOL 101 / 103 / 105 / 106 / 108 / 109 / 111 / 112`）均以白盒 Python 流程定义在 `crates/l5-apps/py-sdk/python/rustulation/sol_<nnn>.py`，冻结为 `crates/l4-methods/control/workflows/sol_<nnn>.workflow.json`，经 `OperatorRegistry` + `StateBag` + `PortableExecutor` 执行；**严禁创建 `sol10*.rs` / `sol11*.rs` 风格的 Rust 引擎模块**。
3. **控制面与数据面严格分离**：
   - 控制面（插件清单、能力契约、冻结 `WorkflowSpec`、事件流、诊断与变更指令）统一使用 **JSON + JSON Schema**（不引入 YAML，不造第二套补丁 DSL）；
   - 数据面（稠密场 `FieldBuffer`、稀疏矩阵 `CscMatrix`/`CsrMatrix`、不可变集合 `EntitySet`、状态数组）采用零拷贝平坦缓冲区，热循环零序列化。
4. **零拷贝、结构共享与只读安全不变量**：
   - 直接法 3 阶段因子与迭代预条件器在 `StateBag` 中以不可变 `Arc` 句柄跨工况共享，按 `VersionChain` 精准失效；
   - `SnapshotTree` 跨分支共享只读 `Arc<MeshIR>`；`mcp` 失败试算诊断严格只读且有预算上限；`kernel::profiler` 自采样默认关闭（单原子读零开销）。
5. **Apache-2.0 与求解器/硬件中立**：
   - 核心 workspace 保持 Apache-2.0 纯净，`plugin-solvers` 须在 `--no-default-features` 下零告警编译；重型商业/MPI/GPU 后端以可选 feature 或运行时 `dlopen` 薄适配层隔离。
6. **协议、数学、物理、工程四类分层硬门禁**：
   - 全部 crate 在 `RUSTFLAGS="-D warnings"` + `--locked` 下零告警通过；所有物理能力须以解析解、公开文献基准或商业软件 Golden 对照闭环验证。

---

## 2. 物理 5 层 18-Crate Workspace 拓扑与硬门禁矩阵

### 2.1 仓库物理目录映射（18 个分层 Crate + `benchmarks`）

```text
rustulation/
├── Cargo.toml                                # Workspace 根配置 (Rust 2021+, 全库统一 f64, Apache-2.0)
├── AGENTS.md                                 # 顶层架构与验证宪法
├── scripts/
│   ├── check_arch_invariants.py              # 顶层门禁编排 (<0.2s, 汇总 5 份 gate.py + PLUGIN_INDEX 零漂移校验)
│   ├── gen_plugin_index.py                   # 自动生成并校验 docs/PLUGIN_INDEX.md 能力与微算子索引表
│   ├── _layer_gate_common.py                 # 公共依赖拓扑/标识符扫描器
│   └── run_mpi_verify.sh                     # 持久化 MPICH (/home/lurker/.local/mpi) 4 进程验证脚本
├── docs/
│   ├── architecture.md                       # 本架构设计书 (v2.1 · 18 Crates)
│   ├── PLUGIN_INDEX.md                       # 自动生成的全仓 18-Crate / 49 微算子复用索引表
│   ├── architecture-diagram.png              # 5 层 18-Crate 架构全景图
│   ├── viz/                                  # 零构建交互式 2D/3D/瞬态 WebGL 结果查看器 (静态 Pages 在线)
│   └── solver-plugins.md                     # 求解器插件与外部后端接入指南
└── crates/
    ├── l1-foundation/                        # [L1 通用微内核底座 · 1 Crate] AGENTS.md + gate.py
    │   └── kernel/                           # FieldBuffer/CscMatrix/EntitySet/StateBag/OperatorRegistry/MicroPipeline/VersionChain/DomainAdapter/Profiler/Comm/ABI
    ├── l2-math/                              # [L2 纯数学算法与求解器层 · 2 Crates] AGENTS.md + gate.py
    │   ├── kits/                             # algebra (LinearSolver/PrecondChoice/ReducedSystem/SystemPass/RecoveryStack) · expr (ExprIR) · time (TimeStepper) · spatial (KdTree3D) · transfer
    │   └── plugin-solvers/                   # Direct (Faer/MUMPS/PARDISO/SuperLU/UMFPACK) · Krylov & SA-AMG · Vulkan GPU (Poly/Mixed-Prec) · MPI · Eigen · Nonlinear · optim (L-BFGS-B/MMA/NM/Powell) · 纯 L2 微算子
    ├── l3-physics/                           # [L3 无网格连续介质物理、本构与界面律 · 2 Crates] AGENTS.md + gate.py
    │   ├── continuum/                        # Stress / EngineeringStrain / DeformationGradient / symmetric_eigen_3x3 / MaterialSpec / Stateful FiniteStrainConstitutiveModel / interface (Signorini·Coulomb·Uzawa·CZM)
    │   └── plugin-materials/                 # Elastic / Anisotropic / J2Plastic (小应变 + Simo 1992 有限应变乘法分解 F=Fe·Fp) / DruckerPrager / NeoHookean / MooneyRivlin / Yeoh / Ogden / PronyViscoelastic / NortonBaileyCreep / C-ABI UMAT
    ├── l4-methods/                           # [L4 数值方法、领域 IR 与领域 IO 层 · 9 Crates] AGENTS.md + gate.py
    │   ├── fem-ir/                           # MeshIR / CaseIR / DofLayout / PhysicalSystem / SUPORT / *TIE / PBEAM 偏移 / EntitySet 子域积分
    │   ├── plugin-fem/                       # 全族实体 TL 大变形 (含 Wedge6/15/Pyramid5) / SO(3) 共旋梁壳 (corotational) / SOL 400 非线性隐式动力学 (Generalized-α + 断点续算) / 热-力双向耦合 / 曲面 CQUAD8/CTRIA6 / 双 Mortar 接触与 *TIE / Riks 弧长 / CMS
    │   ├── plugin-xfem/                      # [水平隔离] 任意非结构 2D (Tri3/Quad4) & 3D (Tet4/Hex8) XFEM 断裂 / M-积分 SIF / 增量裂纹扩展 / Uzawa 增广拉格朗日裂纹面摩擦接触与压剪翼裂纹
    │   ├── plugin-fvm/                       # [水平隔离] 单元中心非结构 FVM / TVD & LeastSquares / SIMPLE & PISO Rhie-Chow Navier-Stokes / OpenFOAM 算例目录解析
    │   ├── plugin-fdm/                       # [水平隔离] PETSc DMDA & Clawpack 结构网格 / WENO5-JS + HLL + SSPRK3 / Euler & Burgers / 4 阶模板 / 隐式 Poisson & Crank-Nicolson 热传导
    │   ├── plugin-mpm/                       # [水平隔离] 2D/3D Hu-2018 MLS-MPM & APIC / CAD 三角网格体素化 / 复用 L3 有限变形本构 / Coulomb 摩擦边界
    │   ├── deck/                             # 独立双向卡片互转与体检 CLI (`rdeck`): NASTRAN .bdf ↔ Abaqus .inp (含 BCONTACT/BCTABLE/SOL 601/S8R/PBEAM 偏移/SUPORT/*TIE)
    │   ├── plugin-io/                        # Binary VTU+PVD / HDF5+XDMF / NASTRAN .f06 & 二进制 .op2 / CSV / MemoryProbe / SQLite 审计与快照库
    │   └── control/                          # SnapshotTree (共享 Arc<MeshIR>) / 3 阶段 SolverCache / PortableExecutor / 冻结 workflows/sol_101..112.workflow.json / 细粒度控制面
    ├── l5-apps/                              # [L5 应用、可视化与交互层 · 4 Crates] AGENTS.md + gate.py
    │   ├── py-sdk/                           # PyO3 主前端 (独立构建, 无环 DAG): rl.F / rl.fem / rl.fvm / rl.fdm / rl.mpm / rl.optim / rl.geo / 白盒 sol_101..sol_112
    │   ├── mcp/                              # JSON-RPC 2.0 AI 控制面 + 只读有界失败试算诊断 (diagnosis.rs) + next_tools 自愈指令
    │   ├── plugin-viz/                       # 领域无关 2D/3D/瞬态 WebGL & VTK/ParaView 可视化导出插件 (含 3D 荷载箭头与约束标识, 仅依赖 L1 kernel)
    │   └── plugin-tui/                       # ratatui 终端实时监控看板 (仅依赖 L1 kernel)
    └── benchmarks/                           # [跨层验证护栏] m0_gates · M1–M6 · BDF-1..7 · EX01–EX29 全功能解析/工业基准与可视化套件
```

### 2.2 编译期单向依赖与水平隔离规则

```text
L5 (py-sdk, mcp, plugin-viz, plugin-tui)
   ↓   [mcp 仅依赖 {kernel, kits, fem-ir, deck, control}; plugin-viz & plugin-tui 仅依赖 kernel]
L4 ( {fem-ir, plugin-fem, deck, plugin-io, control} ┃ plugin-xfem ┃ plugin-fvm ┃ plugin-fdm ┃ plugin-mpm )
   ↓                                                ┃  ← 五向水平严格零互引，非 FEM 零 fem-ir/deck/io/control
L3 (continuum, plugin-materials)                    [零 fem-ir / 零网格与单元概念]
   ↓
L2 (kits, plugin-solvers)                           [零 continuum / 零 fem-ir; --no-default-features 清洁]
   ↓
L1 (kernel)                                         [0 workspace 依赖; 外部依赖上限 4 个]
```

### 2.3 五层独立宪法与硬门禁矩阵

| 层级 | 宪法与门禁脚本 | 核心机械检查规则 |
|---|---|---|
| **L1** | `crates/l1-foundation/{AGENTS.md, gate.py}` | 0 workspace 依赖；外部依赖硬封顶 `{serde, serde_json, rayon, thiserror}`；源码禁止 `Stress`/`MeshIR`/`CaseIR`/`GaussPoint`/`DofOwner` 等领域符号 |
| **L2** | `crates/l2-math/{AGENTS.md, gate.py}` | `layer(dep) <= 2`；禁止依赖或引用 `continuum`/`plugin-materials`/`fem-ir`/`MeshIR`/`CaseIR`/`ConstitutiveModel`；`plugin-solvers --no-default-features` 清洁编译 |
| **L3** | `crates/l3-physics/{AGENTS.md, gate.py}` | `layer(dep) <= 3`；禁止依赖 `l4-methods`/`l5-apps`，源码零网格/单元/DOF 符号 |
| **L4** | `crates/l4-methods/{AGENTS.md, gate.py}` | `layer(dep) <= 4`；`plugin-fem`/`plugin-fvm`/`plugin-fdm`/`plugin-mpm`/`plugin-xfem` 五向水平零互引；非 FEM 插件禁碰 `fem-ir`/`deck`/`plugin-io`/`control`；`control/src/lib.rs` 禁止 `pub use plugin_*::`；禁止 `sol10*.rs`/`sol11*.rs` |
| **L5** | `crates/l5-apps/{AGENTS.md, gate.py}` | `mcp` 依赖严格白名单且源码零 `plugin_*`；`plugin-tui` 与 `plugin-viz` 仅依赖 `kernel`；Python SDK 导入 DAG 严格无环（`_native ← trace ← ops ← sol_* ← __init__`） |
| **全仓** | `scripts/check_arch_invariants.py` + `.githooks/{pre-commit,pre-push}` + `m0_gates` | `<0.2s` 执行全部 5 份 `gate.py` + 暂存区垃圾产物拦截（`demos/out/*`, `*.sqlite`, `*.folded`, `*.delivery.json`）；推送前强制跑 `m0_gates`、`mcp`、`py-sdk` pytest |

---

## 3. L1 通用微内核底座（`crates/l1-foundation/kernel`）

`kernel` 仅承载 100% 领域无关的底层契约，确保 FEM、FVM、FDM、MPM 与优化器共享同一运行底座。

### 3.1 插件注册与能力协商（`kernel::plugin`）
- `PluginDescriptor` 声明 `id / slot / version / protocol_version`、参数 Schema、`provides / requires`、`deterministic`、读写槽位集、通信副作用、线程安全等级及生命周期。
- 能力协商分三步：**静态结构前提**（`Symmetry`、`ExpectedDefiniteness`、`NeedsPivoting`、`PrecondRequirement`，不设静态 `Rank`）→ **运行前校验**（拒绝非法组合并返回 `CAPABILITY_MISMATCH` 与兼容替代，如对称拉格朗日鞍点系统拒绝 PCG/LLT、转用带主元 `solver.faer_lu`）→ **运行时诊断**（数值分解报告零主元/秩亏/停滞与可恢复实体映射）。

### 3.2 零拷贝数据面与集合（`kernel::data_plane`、`kernel::selection`）
- 严守纯数学载体：`FieldBuffer`（稠密 N 维场数组，携带 `name / dtype / shape / device / LocationTag / units` 与共享 `Arc<[f64]>` 句柄）、`CscMatrix` / `CsrMatrix`（零基压缩稀疏矩阵，显式记录 `MatrixStorage::{General, SymmetricUpper, SymmetricLower}` 与 `DeviceKind::{Cpu, Cuda, Wgpu}`，半边转通用须经显式 `ExpandSymmetryPass`）、`SparsityPattern` 与不可变索引集合 `EntitySet`（支撑跨方法的几何圈选与子域积分）。

### 3.3 微算子总线与 `StateBag`（`kernel::state_bag`、`kernel::operator`）
- `StateBag` 为按 `SlotId` 索引的不可变共享句柄表（`BTreeMap<SlotId, Arc<dyn StateArtifact>>`），各 artifact 自报 `type_tag` 与内存占用，支撑 3 阶段矩阵因子、预条件器与跨方法场句柄的零拷贝复用。
- `OperatorRegistry` + `WorkflowOperator` + 无宿主 `MicroPipeline` 允许 L2 数学算子、L4 FVM/FDM/MPM/FEM 算子在无需引入 `control` 的情况下自由注册、编排与执行。

### 3.4 版本链、事务与会话（`kernel::pass`、`kernel::domain`、`kernel::session`）
- 不可变版本链：`TopologyVersion → DofLayoutVersion → PatternVersion → NumericVersion → SolverConfigVersion`（及独立 RHS 更新），从最早受影响层向下游传播失效，`VerifierPass` 校验声明与实际写操作一致性：
  - 仅右端项变化 → 共用数值分解，仅重解与恢复；
  - 模式不变、刚度/切线/约束系数变化 → 复用符号分析，数值分解失效；
  - 非零结构或排序变化 → 重做符号分析与数值分解；
  - 激活 DOF 或消元映射变化 → 重建布局与模式。
- `DomainAdapter` 与 `DomainTransactionSession` 将“目录查询 → 变更预览 → 事务提交 → 快照差分 → 回滚”抽象为领域无关协议，由各数值方法按需实现。
- `Budget`（`max_wall_ms / max_memory_mb / max_iters / max_cutbacks / divergence_streak_limit`）配合 `CancellationToken` 在算子/迭代边界执行协作式取消，多线程预算在分支与内部线程池间共享。

### 3.5 遥测、Opt-in 自 Profiling、通信与 ABI（`kernel::telemetry`、`profiler`、`comm`、`abi`）
- `EventSink` 与开放 `DiagnosticError`（`ErrorDomain + Code` + 因果链 + 机读建议）供 `events.jsonl`、`plugin-tui` 与 `mcp` 消费。
- `kernel::profiler` 采用单原子指针开关的 Opt-in 自采样架构：默认关闭接近零开销，开启后支持导出 Chrome / Perfetto JSON 时间线、Folded 火焰图与 RSS 内存采集（实测开启开销 `+0.2%`）。
- `CommBackend` + `PartitionedIndexMap` 区分 `owned`/`ghost`，所有全局范数与归约统一走 `comm.all_reduce_*`，集合通信节点在 DAG 中强制全分区一致顺序。
- `kernel::abi` 稳定 C-ABI 头文件支撑 L3 本构与未来原生 `.so` 插件热插拔。

---

## 4. L2 纯数学算法与求解器层（`crates/l2-math/`）

L2 完全独立于物理本构与网格拓扑（零 `continuum`、零 `fem-ir`），被 FEM、FVM、FDM、MPM 与优化工作流共同复用。

### 4.1 纯数学协议套件（`crates/l2-math/kits`）
- **`kits::algebra`**：三段式 `LinearSolver`（`analyze(&SparsityPattern)` → `factorize(&CscMatrix)` → `solve` / `solve_multi`）、独立 `IterativeLinearSolver` / `Preconditioner` / `PrecondChoice`（`Identity / Jacobi / Ic0 / Ilu0 / Amg`）、抽象 `LinearOperator`（$y=Ax$，兼容无矩阵与 GPU 后端）、`ReducedSystem`、`SystemPass` 与严格逆序还原的 `RecoveryStack`。
- **`kits::expr` (`ExprIR`)**：轻量时空/状态解析表达式字节码，支持 0 FFI / 0 GIL / 可哈希审计并随 `workflow.json` 冻结。
- **`kits::time` (`TimeStepper` / `run_step_chunk`)**：通用显式/隐式批步进与事件停机守卫（`StopCondition::EnergyBlowup` 等），服务 MPM 与瞬态动力学。
- **`kits::spatial`**：三维 `KdTree3D` 与组合式 `GeometryPredicate`（`Box / Sphere / Cylinder / HalfSpace / Expr`），支撑 FEM/FVM 几何圈选、`*TIE` 异构面投影与空间近邻搜索。
- **`kits::transfer`**：$O(N\log N)$ 最近邻 / IDW / 径向基点云跨网格零文件传场（`FieldTransferPlan`），实现 FVM×FEM 同进程内存耦合。

### 4.2 多后端求解器、优化器与硬件加速（`crates/l2-math/plugin-solvers`）
- **直接法 3 阶段后端**：纯 Rust 默认 **`Faer` (`faer_llt`, `faer_lu`)**，以及按 feature / 运行时 `dlopen` 接入的 **MUMPS、Intel MKL PARDISO（含 OOC 核外模式）、BSD SuperLU、UMFPACK**。
- **迭代、代数多重网格与自适应选择**：`PCG / GMRES / BiCGSTAB`、`SA-AMG`（Smoothed Aggregation AMG，预条件句柄以 `Arc` 存入 `StateBag` 跨步复用）、Lanczos 特征值（`eigen.rs`）、复数频响求解器（`complex_solver.rs`）、基于稀疏结构特征提取的自适应求解器选择器（`solver.auto` / `selector.rs`）。
- **方法无关代数 Pass 与非线性驱动**：`SpcEliminationPass`、`EliminationConstraintPass`（稀疏连通分量 RREF）、罚函数 / 拉格朗日乘子 / `AutoSpc` / `EquilibrationScaling` / 重排 Pass（`passes.rs`、`spc.rs`），以及解耦的通用牛顿/线搜索/减步框架（`nonlinear.rs`）。
- **纯 L2 数学优化库（`optim.rs`）**：
  - **梯度优化**：**`L-BFGS-B`**（Byrd-Lu-Nocedal-Zhu 紧凑表示、广义 Cauchy 点、Woodbury 子空间极小化与 Strong Wolfe 线搜索）与 **Svanberg (1987) `MMA`**（移动渐近线、任意 $m\ge 1$ 不等式约束 + 盒约束、对偶 L-BFGS-B + 投影牛顿精修，直接驱动 SIMP 拓扑优化）；
  - **无导数优化**：**`Nelder-Mead`**（Gao-Han 自适应单纯形 + 盒投影）与 **`Powell`**（改进共轭方向集 + 有界 Brent 一维搜索），面向低维（$n\le 20$）黑盒模型标定与参数反演。
- **Vulkan Compute GPU 求解器（`vulkan_gpu.rs`）**：
  - 零外部 GPU 框架依赖、纯 Rust 生成 SPIR-V 1.0 计算着色器，统一覆盖 `f32` 与 `f64`；
  - 支持 `GpuPrecondKind::{Jacobi, Polynomial { degree }}`（在单次命令缓冲内完成全 $d$ 阶 GPU 驻留 Chebyshev 多项式预处理，零逐阶 CPU 往返）与 `GpuPrecisionMode::{Fp64, MixedFp32Fp64}`（显存驻留对角归一化 FP32 GPU PCG + 精确 FP64 残差缺陷修正至 `< 1e-12` 精度）；无 Vulkan 设备时优雅降级跳过。
- **真实多进程 MPI 分布式求解（`mpi_comm.rs`, `partition.rs`）**：
  - 零全局矩阵拼装的 `DistributedCscMatrix::from_local_triplets` 与分布式 PCG；配套持久化 MPICH 工具链（`/home/lurker/.local/mpi`）与可执行验收脚本 `scripts/run_mpi_verify.sh`。
- **10 个纯 L2 微算子（`ops.rs`）**：
  - `solver.analyze`、`solver.factorize`、`solver.solve`、`precond.setup`、`solver.iterative`、`solver.select`、`solver.auto`、`transfer.map_field`、`optim.lbfgsb`、`optim.mma`，全部直接读写 L1 `StateBag`，零 `control`/`fem-ir` 依赖。

---

## 5. L3 无网格连续介质物理与本构层（`crates/l3-physics/`）

L3 严守无网格边界（零 `fem-ir`、零单元与 DOF 概念），同一套本构算子同时服务 L4 `plugin-fem`（高斯点）与 `plugin-mpm`（物质点）。

### 5.1 连续介质力学协议（`crates/l3-physics/continuum`）
- **统一符号与 Voigt 约定**：连续介质力学惯例（拉为正、压为负），孔隙水压力压为正；3D 对称 6 分量 $[xx, yy, zz, xy, yz, zx]$，编译期区分为 `Stress([f64; 6])` 与 `EngineeringStrain([f64; 6])`（$\gamma_{ij}=2\varepsilon_{ij}$），平面应变自动保留真实 $\sigma_{33}$。
- **有限变形与张量原语**：`DeformationGradient`（含 `first_piola_kirchhoff_from_pk2` $P=FS$、`isochoric_invariants` $(J,\bar{I}_1,\bar{I}_2)$、右 Cauchy-Green 张量）、稳健对称 $3\times 3$ 特征分解 `symmetric_eigen_3x3` 与解析不变量导数。
- **批量本构接口与事务状态**：`ConstitutiveModel`（小应变）与 `FiniteStrainConstitutiveModel`（大变形）面向 SoA 分桶切片批量求值（Rayon 友好）；非线性内循环强制采用 `committed / trial` 事务双缓冲——每次 Newton/LineSearch 均从固定已提交起点重算 `trial`，整步收敛才原子提交，发散/Cutback 零污染回退。

### 5.2 工业级本构模型插件与 C-ABI 热插拔（`crates/l3-physics/plugin-materials`）
- **基础弹性与弹塑性**：各向同性线弹性（`Elastic`）、正交各向异性弹性（`Anisotropic`）、`J2Plastic`（von Mises 各向同性/随动硬化）、`DruckerPrager`（岩土摩擦-剪胀本构）、`NeoHookean` 超弹性。
- **工业超弹、粘弹与蠕变家族**（覆盖 `Solid3D` / `PlaneStrain` / 精确牛顿凝聚 `PlaneStress`，全 36 分量解析一致切线）：
  - **可压缩 `MooneyRivlin`**：$W = C_{10}(\bar{I}_1 - 3) + C_{01}(\bar{I}_2 - 3) + \frac{1}{D_1}(J-1)^2$；
  - **可压缩 3 阶 `Yeoh`**：$W = \sum_{i=1}^3 C_{i0}(\bar{I}_1-3)^i + \sum_{i=1}^3 \frac{1}{D_i}(J-1)^{2i}$；
  - **可压缩 N 项 `Ogden`**：$W = \sum_{p=1}^N \frac{\mu_p}{\alpha_p}(\bar{\lambda}_1^{\alpha_p}+\bar{\lambda}_2^{\alpha_p}+\bar{\lambda}_3^{\alpha_p}-3) + \frac{K}{2}(J-1)^2$，采用中点对称 L'Hôpital 重特征值极限，在参考态 $F=I$、单轴/等双轴及近重根态下零 `0/0` NaN；
  - **Prony 级数线性粘弹性（`PronyViscoelastic`）**：任意 $N$ 支剪/体耦合 Maxwell 支路 $(g_k, k_k, \tau_k)$，无抵消误差的精确递推遗传积分与算法一致切线；
  - **Norton-Bailey 幂律蠕变（`NortonBaileyCreep`）**：$\dot{\varepsilon}_{cr} = A \sigma_{\text{eq}}^n t^m$，支持时间硬化与应变硬化隐式后向欧拉径向返回与对称一致弹粘塑性切线。
- **C-ABI 动态热插拔（`c_abi.rs`, `dynamic_loader.rs`）**：允许外部 C/C++/Fortran 用户本构（UMAT）以 `.so` 动态加载并无缝挂入同一本构槽位。

---

## 6. L4 数值方法、领域 IR 与领域 IO 层（`crates/l4-methods/`）

L4 共包含 **9 个 Crate**，按物理方法严格拆分为 **FEM 家族（5 Crates）** 与 **四个独立水平隔离的数值方法对等插件（`plugin-xfem` / `plugin-fvm` / `plugin-fdm` / `plugin-mpm`）**。跨方法耦合仅通过 L2 `kits::transfer` + L1 `StateBag` 在进程内零文件完成。

### 6.1 FEM 有限元体系与编排控制（5 Crates）

1. **`fem-ir`（FEM 中间表示与子域模型）**：
   - 规范 `CaseIR` / `MeshIR`（`Element → Property/Section → Material` 三级引用、局部坐标系 `CORD2R/C/S`、双向 `ExternalIdMap`、`IndependentLoadCase` 与 `SequentialStep` 严格隔离）；
   - 异构 `DofLayout`（`Node` / `Constraint` / `Element` 三类自由度归属）与一般线性约束 $Cu=g$（SPC/MPC/RBE2/RBE3/周期/`*TIE`）；
   - 覆盖完整实体/壳/梁单元族（`Tri3/Tri6/Quad4/Quad8/Tet4/Tet10/Hex8/Hex20/Wedge6/Wedge15/Pyramid5/Line2`）、`SectionSpec::Beam`（含非零中性轴/剪心偏移 `N1/N2`）、`SUPORT`/`SUPORT1` 惯性释放元数据、`TieConstraintSpec` 及基于 `EntitySet` 的子域几何圈选与体/面积分。
2. **`plugin-fem`（有限元装配、开放单元核与高级结构力学）**：
   - **开放单元核扩展（`element_kernel.rs`）**：`ElementKernel` trait + `ElementRegistry`，允许用户在不修改框架内核的前提下注册自定义线性/非线性单元；
   - **全空间与求解空间分离及反力口径**：在原始空间计算 $r = f_{\rm int}(u)-f_{\rm ext}$，以 $f_{\rm int}-f_{\rm ext}+C^T\lambda=0$ 还原内部约束力 $q_m=-C_m^T\lambda_m$ 与支反力 $R_s=r-q_m$，严禁用消元/缩放后矩阵回算反力；
   - **高阶壳、梁与固体单元**：`Quad4`/`Hex8`/`Wedge6`（B-bar / Incompatible Bubble / EAS 增强模式防自锁）、`MITC4` / `MITC4+` 壳、Whitney-Pagano `PCOMP` 层合板横向剪切、**曲面 6-DOF `CQUAD8`/`CTRIA6` 退化壳（`shell/curved.rs`：精确节点法向导矢、2×2 减缩积分+秩稳定、`Tri6` 7 点 Kim-Bathe MITC6 假定剪切）**、**非零中性轴偏移 `PBEAM`（`beam.rs`：精确刚臂变换 $T_{\text{off}}^T K_e T_{\text{off}}$）**；
   - **高级结构边界与非线性求解**：
     - **`SUPORT` / `SUPORT1` 惯性释放（`inertia_relief.rs`）**：构造刚体模态矩阵 $R$、单次分解 $K_{ll}$ + Schur 静定校核、求广义刚体加速度 $a_r=(R^TMR)^{-1}R^Tf$ 与自平衡载荷 $f_{\text{eq}}=f-MRa_r$，验证 `SUPORT` 支反力 `< 1e-10`；
     - **异构网格表面绑定 `*TIE`（`tie.rs`）**：基于 L2 `KdTree3D` 与 Wohlmuth 双 Mortar 多边形裁剪积分（$W=D^{-1}M$），生成局部坐标系感知的精确线性 MPC，异构网格恒定应力补片误差达机器精度；
     - **Crisfield 球面/柱面 Riks 弧长法（`arc_length.rs`）**：自动跨越屈曲/跃迁极值点（snap-through / snap-back），追踪不稳定软化段与第二稳定分支；
     - **大变形与接触（`nlgeom.rs`, `contact.rs`）**：Total Lagrangian 几何非线性与罚函数 / 增强拉格朗日 / Coulomb 摩擦接触；
     - **力学后处理口径**：原始高斯点结果与平滑节点结果分离，默认按属性/材料组（`per_property_group = true`）独立平滑，内置外力与支反力静力平衡自检。
3. **`deck`（独立双向 CAE 卡片转换子系统 / `rdeck` CLI）**：
   - 零依赖任何求解器/本构/FEM 插件，可独立编译发版为 `rdeck convert` / `rdeck inspect`；
   - 双向支持 **NASTRAN `.bdf/.dat`**（Free/Small/Large 定宽、省略 `E` 指数、`INCLUDE`、`$ HMNAME` 语义提取、`CQUAD8`/`CTRIA6`/`PBEAM` 偏移/`SUPORT`/`SUPORT1`，遇到 `ALTER` 强制 Fail-Closed 报 `UnsupportedAlterCard`）与 **Abaqus `.inp`**（含 `S8R`/`STRI65`/`*SHELL SECTION`/`*TIE`/`*BOUNDARY`/`*EQUATION`/`*STEP` 等）；
   - `ImportReport` / `ExportReport` 按 `Exact / Equivalent / Approximate / UnsupportedPhysics (Fail-Closed) / IgnoredNonPhysical` 分流，原值透传单位制不隐式换算。
4. **`plugin-io`（插件化输出与审计库）**：
   - 淘汰传统 `.f06` 文本墙，提供纯 Rust 零 C 依赖 **Binary Base64 VTU + PVD**、**HDF5 + XDMF**（静态网格单存 + 保留 `external_ids` + 分支/分步分层 Schema）、**CSV**、零落盘 **`MemoryProbe`** 与 **SQLite 审计/快照数据库**（替代 NASTRAN MASTER/DBALL）。
5. **`control`（统一控制面引擎与工作流执行器）**：
   - 持有共享只读 `Arc<MeshIR>` 的 `SnapshotTree`、按 `VersionChain` 索引的 3 阶段 `SolverCache`、无 Python 执行器 `PortableExecutor` 及 8 份内嵌冻结工作流 `workflows/sol_{101,103,105,106,108,109,111,112}.workflow.json`；
   - 提供 `EntityRegistry`、`model.catalog()`、`ModelMutation` + `preview_mutation`、`evaluate_target`（强制对齐单位/坐标系/位置/分量序/平滑口径）、`diff_snapshots` 与线程预算受控的批量评估；
   - 严格通过自有 facade 暴露接口，`control/src/lib.rs` 严禁 `pub use plugin_*::`。

### 6.2 水平隔离对等数值方法插件（3 Crates）

| Crate | Workspace 依赖 | 核心数值能力 | 隔离红线 |
|---|---|---|---|
| **`plugin-fvm`** | `kernel`, `kits`, `plugin-solvers` | 单元中心 2D/3D 非结构 FVM；`Upwind` / `Central` / `LinearUpwind` / Sweby TVD（`Minmod` / `VanLeer` / `Superbee`）延迟修正；`GreenGauss` & `LeastSquares` 梯度与过松弛非正交扩散修正；**同位网格 Rhie-Chow SIMPLE（稳态）与 PISO（瞬态 2 步修正）不可压缩 Navier-Stokes**；**OpenFOAM 算例目录解析器**（`0/U, 0/p, constant/transportProperties, system/{fvSchemes,fvSolution,controlDict}`）；L1 微算子 `fvm.solve_navier_stokes` 与通过 `kits::transfer` 实现的 FVM×FEM 零文件耦合 | 零 `fem-ir`/`deck`/`plugin-io`/`control`；零 `plugin-fem`/`plugin-fdm`/`plugin-mpm` |
| **`plugin-fdm`** | `kernel`, `kits`, `plugin-solvers` | PETSc DMDA / Clawpack 标准 1D/2D/3D 结构网格与幽灵层（`Periodic / Dirichlet / Neumann / ZeroGradient`）；2 阶与 4 阶中心/紧致差分模板（`stencil.rs`）；**特征空间 5 阶 WENO5-JS 重构 + HLL / Rusanov 通量 + SSPRK3**（`weno.rs`, `euler.rs`）；1D 可压缩 Euler（Sod 激波管与精确 Toro Riemann 基准）与 1D/2D 粘性 Burgers；隐式 Poisson & Crank-Nicolson / Backward Euler 热传导（复用 L2 `faer_llt`/`faer_lu`/`PCG + SA-AMG`）；注册 3 个 L1 微算子（`fdm.poisson`, `fdm.heat_cn`, `fdm.euler_weno5`） | 零 `fem-ir`/`deck`/`plugin-io`/`control`；零 `plugin-fem`/`plugin-fvm`/`plugin-mpm` |
| **`plugin-mpm`** | `kernel`, `kits`, `continuum`, `plugin-materials` | **Hu et al. (2018) 二次 B 样条 MLS-MPM 与 APIC**（融合动量与 Kirchhoff 应力 P2G、确定性 `std::thread::scope` 并行）；直接复用 L3 有限变形本构（`NeoHookean`、Hencky `FiniteDruckerPrager` 岩土屈服与拉断、乘法 Simo `FiniteJ2Plastic` + 闭式 2×2 符号 SVD）；**Coulomb 摩擦壁面与解析刚体障碍物**（`HalfSpace / Disk / Box2D`）；P 波 CFL 步长估计与 L2 `TimeStepper` 批步进 | 零 `fem-ir`/`deck`/`plugin-io`/`control`；零 `plugin-fem`/`plugin-fvm`/`plugin-fdm` |

---

## 7. L5 应用与交互层（`crates/l5-apps/`）

1. **白盒 Python SDK（`crates/l5-apps/py-sdk`，CAE 版 PyTorch）**：
   - 统一功能与领域命名空间：`rl.F`（`factorize / precond / solve / map_field`）、`rl.fem`、`rl.fvm`、`rl.fdm`、`rl.geo`（几何圈选与子域积分）、`rl.profile()`（Opt-in 自采样）；
   - 严格无环模块导入 DAG：`_native`（叶）← `trace` ← `ops` ← `sol_*` ← `__init__`，由 `crates/l5-apps/gate.py` 机械检查；
   - **单一真相源 SOL 铁律**：`sol_101.py` .. `sol_112.py` 唯一定义白盒编排，Eager 模式实时步进与自定义回调，Trace 模式不改源码冻结为 `control/workflows/sol_<nnn>.workflow.json`，CI 实时比对防漂移（8/8 SOL 漂移门禁）；
   - **四层渐进二次开发契约**：（1）白盒流程编排 + `step_chunk` 批步进（重算子释放 GIL）；（2）整桶 SoA 零拷贝只读 NumPy 视图与 Batch 回调（禁止按点标量跨界）；（3）`ExprIR` 解析公式字节码（0 FFI / 可冻结）；（4）同槽位版本化 C-ABI `.so` 与 Rust `ElementKernel` 插件。
2. **AI 原生 MCP 控制面（`crates/l5-apps/mcp`）**：
   - 薄 JSON-RPC 2.0 协议壳，严格依赖防火墙 `{kernel, kits, fem-ir, deck, control}`（源码零 `plugin_*`）；
   - 面向外层 Agent 的**单线顺序试错 + 轻量回滚 + 预检菜单 + 只读有界失败试算诊断（`diagnosis.rs`）**：求解失败时在不脏写快照树的约束下自动执行有界诊断试算，返回带具体参数建议的 `next_tools` 自愈指令。
3. **终端实时看板（`crates/l5-apps/plugin-tui`）**：
   - 基于 `ratatui`，仅依赖 L1 `kernel` 订阅结构化 `EventSink`（实时进度、残差曲线、分支树与静力平衡灯），无头/CI/Agent 场景下零成本卸载。

---

## 8. 数学验收口径与全量实测 Golden 基线（`master @ 65fb2ac`）

### 8.1 固定数学定义与三级容差规范

- **补片误差**：对节点位移与积分点应力分别计算 $e_q = \max_i \|q_i - q_i^*\|_2 / \max(\max_i \|q_i^*\|_2, q_0)$，良态直接法补片目标 $e_q < 10^{-12}$。
- **静力平衡自检**：在统一全局坐标系取固定矩心 $O$，校验外力与恢复支反力的合力/合力矩残差
  $$e_F = \frac{\|\sum_i F_i\|_2}{\max(F_0, \sum_i \|F_i\|_2)}, \qquad e_M = \frac{\|\sum_i m_i\|_2}{\max(F_0 L_0, \sum_i (\|(x_i-O)\times F_i\|_2 + \|M_i\|_2))},$$
  良态补片目标 $\max(e_F, e_M) < 10^{-11}$，并独立报告线性求解后向误差 $\|Ax-b\|_\infty / (\|A\|_\infty\|x\|_\infty + \|b\|_\infty)$。
- **一致切线与 Newton 阶**：中心差分步长 $h_i = \epsilon_{\rm mach}^{1/3}\max(1,|x_i|)$ 校验全 36 分量切线相对 Frobenius 误差（目标 $<10^{-6}$）；光滑区完整步 Full Newton 验证局部二次收敛阶 $p_k \ge 1.8$。
- **三级 Golden 容差（`crates/benchmarks/`）**：**L1 数学精确层**（解析/补片 `< 10^{-11}`）；**L2 同公式求解器对照层**（MYSTRAN / CalculiX 同公式位移与反力 $10^{-6}\text{–}10^{-4}$）；**L3 NAFEMS / 商业工程参考层**（按文献输出口径 $1\%\text{–}5\%$ 并验证加密收敛趋势，不放宽物理平衡与残差门槛）。

### 8.2 全量实测 Golden 基准汇总（均在 `master @ 65fb2ac` 验证通过）

| 领域 / 套件 | 基准算例与标准 | 实测指标（`master @ 65fb2ac`） | 门禁要求 |
|---|---|---|---|
| **L4 FVM** (`fvm_openfoam_golden`) | Ghia, Ghia & Shin (1982) 2D 顶盖驱动方腔 `Re=100` (`32×32`, SIMPLE + Rhie-Chow) | 17 点 `u(0.5,y) L2 = 0.35%` (`0.3453%`), `v L2 = 3.04%`, `cont_res = 5.27e-11` | `< 3.5%`, `< 1e-6` |
| **L4 FVM** (`fvm_openfoam_golden`) | 2D Plane Poiseuille (SIMPLE) & 瞬态 PISO 启动 (2 correctors) | 稳态 `u L2 = 0.24%`, `p L2 = 0.00%`; PISO `u L2 = 0.24%`, `max_cont = 1.51e-17` | `< 1.5%` |
| **L4 FVM** (`fvm_openfoam_golden`) | OpenFOAM 目录 E2E (`simpleFoam` + `vanLeer`) & 非正交扭曲网格 | E2E `u L2 = 0.53%`; 非正交过松弛+LeastSquares 补片误差 `4.15e-1 → 2.95e-13` | 单调 TVD / 精确补片 |
| **L4 FDM** (`fdm_standards_golden`) | 1D Sod 激波管（Toro 精确 Riemann 解，特征 WENO5-JS + HLL + SSPRK3） | `N=400` 相对 $L_1(\rho) = 0.26\%$ (`0.2592%`), `N=200` `0.50%`, 零 NaN/负压 | `< 1.5%` |
| **L4 FDM** (`fdm_standards_golden`) | 2D Poisson 4 阶 vs 2 阶 & 2D Heat Crank-Nicolson & 1D 粘性 Burgers | Poisson 4 阶率 `3.90 / 3.93` ($L_\infty = 1.61\times 10^{-7}$); Heat 联合率 `2.00` (`berr = 8.25e-16`); Burgers `L2 = 8.65e-5` | `>= 3.8`, `>= 1.9`, `< 1e-3` |
| **L4 MPM** (`mpm_standards_golden`) | Bui et al. (2008) 2D 干砂颗粒柱坍塌（`φ=19.8°`, MLS-MPM + Hencky DP） | `L_inf/L0 = 2.13` (`2.133`), `H_inf/H0 = 0.981`, `KE_f/KE_peak = 0.0002%`, `mass_err = 0` | `[2.0, 2.9]`, `[0.75, 1.05]` |
| **L4 MPM** (`mpm_standards_golden`) | Sulsky/Hu 碰撞圆盘 · 1D 弹性杆 · J2 Taylor 撞击 · Coulomb 摩擦滑块 | 动量 `2.22e-13` 零穿透; 杆周期 `0.36%` / 峰值 `0.05%`; Taylor 能量零上跳; 停距 `0.11%` | `< 1e-11`, `< 3%` |
| **L4 FEM** (`fem_standards_golden`) | `CQUAD8` Scordelis-Lo 筒壳屋顶 (`8×8` + `S8R` 往返) & `CTRIA6` Navier 板 | Scordelis-Lo `0.3015` vs `0.3024`（**`0.29%`**）；`CTRIA6` MITC6 **`1.09%`** | `< 3%`, `< 2%` |
| **L4 FEM** (`fem_standards_golden`) | 偏移 `PBEAM` · `SUPORT` 惯性释放 · 异构网格 `*TIE` · Crisfield Riks 跃迁 | 偏移 `PBEAM` `3.13e-15`; `SUPORT` 支反力 `9.13e-12` / 弯矩 `3.02e-14`; `*TIE` `1.9e-18..4.3e-18` (应力 `3.7e-15`); Riks 2 极值点解析误差 **`2.7e-11`** (`2.725e-11`) | `< 1e-10`, `< 1e-11`, `< 1e-6` |
| **L4 FEM** (`large_scale_analytic_golden`) | Lamé 厚壁圆筒 (`Quad8`) & Kirsch 无限板圆孔 ($K_t = 3.0$) | Lamé `u_r` `0.0005%`, $\sigma_\theta$ `0.20%`; Kirsch $K_t = 3.0049$（**`0.16%`**） | `< 1%`, `< 0.5%` |
| **L3 本构** (`l3_constitutive_golden`) | Mooney-Rivlin · Yeoh · N 项 Ogden · Prony 粘弹 · Norton-Bailey 蠕变 | 解析应力 `3.15e-14..3.19e-14`; Ogden 重根 FD 切线 `6.42e-10` 零 NaN; Prony 松弛 **`3.73e-16`**; Creep 时间/应变硬化 **`4.58e-13..6.21e-13`**; 全部 36 分量切线 `1.6e-11..1.9e-8` | `< 1e-10`, `< 1e-6`, `< 1e-4` |
| **L2 优化** (`l2_optim_golden` & `large_scale`) | 2D MBB 梁 SIMP (MMA + FEM) · Svanberg 5 杆 · 100D Rosenbrock · NM/Powell | MBB SIMP 柔度 `984.55 → 248.73`（**`-74.7%`**），`volfrac = 0.500000`; 5 杆 `6.27e-11`; 100D L-BFGS-B `f = 1.29e-22`; NM/Powell `1e-19..1e-26` | 解析 KKT / 体积精确 |
| **L2 GPU & MPI** (`large_scale` & `demos`) | 103,823 DOFs (`47³`) 3D SPD (RX 9070) · 512k DOFs GPU · 持久化 4 进程 MPI | Vulkan Poly(d=3) **`18.6 ms`** (`39 iters`, 较 Jacobi `2.95x`); Mixed-Prec 真残差 **`1.06e-13`** (`sol_err = 7.73e-15`); 512k GPU **`10.16x`**; 4 进程 MPI 组装 **`3.37x`** / 求解 **`1.86x`** (`24³` 残差 `5.40e-11`) | `< 1e-12` (Mixed-Prec) |
| **架构红利** (`demos/run_all.py`) | 3 阶段因子缓存 · FVM×FEM 零文件传场 · Opt-in 自 Profile | 20 工况因子缓存 **`9.15x`**；FVM×FEM 内存传场 **`3.47 ms`**；自 Profile 开启开销 **`+0.2%`** | 7/7 优势场景全绿 |

---

## 9. 核心验证命令速查

```bash
# 1. 快速目录拓扑与 5 层硬门禁 (<0.2s)
python3 scripts/check_arch_invariants.py

# 2. 编译期防火墙与 M0 门禁 + MCP 只读诊断门禁
RUSTFLAGS="-D warnings" cargo test --locked -p benchmarks --test m0_gates
RUSTFLAGS="-D warnings" cargo test --locked -p mcp

# 3. 零第三方求解器 Apache-2.0 纯净编译检查
RUSTFLAGS="-D warnings" cargo check --locked -p plugin-solvers --no-default-features

# 4. 全量 Golden 基准与工作区回归
RUSTFLAGS="-D warnings" cargo test --locked --workspace

# 5. Python SDK 与 8/8 SOL 工作流漂移门禁
pytest -q crates/l5-apps/py-sdk/tests

# 6. 持久化 4 进程 MPI 分布式求解验证 & 7 大优势实测
bash scripts/run_mpi_verify.sh
python3 demos/run_all.py
```
