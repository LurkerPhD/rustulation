# 仿真锈（Rustulation）架构与核心协议设计书

> 版本：v1.0（需求与架构讨论定稿版，待总览签字）  
> 定位：面向外部 AI Agent 亲和的**微内核、插件化、可组合、可回滚**现代 CAE 数值计算框架

---

## 1. 项目愿景与核心定位

**仿真锈（Rustulation）** 是一个采用 Rust 编写的高性能**微内核 CAE 求解框架**，融合了三类成熟架构之长：
- **PyTorch 式前端与二次开发体验**：白盒 Python 求解序列（`sol_101`、`sol_106` 全貌可读可改）、Eager 步进 + Symbolic Trace 构图、零拷贝 NumPy 视图与 Python 自定义算子挂钩；
- **LLVM 式系统级 Pass 引擎**：全局代数系统（刚度矩阵前后处理）采用双向 `SystemPass (Forward + RecoveryStack)` + `AnalysisManager / PreservedAnalyses` 缓存复用 + `VerifierPass`；
- **面向外层 Agent 的完备支撑能力**：框架本身不内置 LLM 或自然语言交互逻辑，而是在底层提供完备的确定性支撑原语（命名实体寻址、模型摘要目录、强类型模型变更与影响预览、Git 式快照树回滚、对标评估与批量并行试算），使外层 Agent 能够可靠地实现**自然语言控模型**、**调模型对标**与**参数/设计优化**。

### 六条不可违背的架构铁律

1. **编译期依赖防火墙**：`kernel` 严禁包含任何物理/力学概念，严禁依赖任何第三方求解器、网格库、图形库、TUI/Web 或 CPython；所有具体三方库全部藏在对应 `plugin-*` / `deck` crate（受 Cargo feature 隔离）。
2. **控制面与数据面严格分离**：
   - 控制面（插件清单、能力契约、冻结 `WorkflowSpec`、Event 流、诊断、控制面指令）统一用 **JSON + JSON Schema**（**不引入 YAML**，不造第二套补丁 DSL）；
   - 数据面（网格、场变量、稀疏矩阵、状态数组）统一用**零拷贝自描述平坦缓冲区**（`FieldBuffer` / `CscMatrix`），热循环零序列化。
3. **能力契约协商（Capability Negotiation）**：同生态位插件替换（如罚函数 vs 拉格朗日乘子）必须在执行前校验矩阵性质、自由度变化与求解器兼容性，冲突时直接给出可机读替代方案。
4. **面向数据（Arena + SoA 分桶）与零 `Rc<RefCell>`**：全库统一 `f64`，网格单元与高斯点按 `(CellType, MatId)` 分桶并以 SoA（Structure-of-Arrays）连续存储，天然 `Send + Sync`，同时满足 CPU SIMD 向量化、写时复制（CoW）快照、未来 MPI 与 GPU 合并访存。
5. **不重造工业求解器轮子**：线性/迭代/特征值求解器一律复用成熟第三方库，通过薄适配器藏在内部协议之后。
6. **物理验证集作为唯一验收门禁**：每个里程碑必须通过 Patch Test、解析解收敛阶、静力平衡自检与同生态位替换矩阵测试。

---

## 2. Cargo Workspace 结构与编译期依赖防火墙

```text
rustulation/
├── Cargo.toml                     # Workspace 根配置 (Rust 2021+, 全库统一 f64)
├── docs/
│   └── architecture.md            # 本架构设计书
└── crates/
    ├── kernel/                    # [L1 纯微内核] Plugin DI、Capability、DAG/Trace、Pass/AnalysisCache、DataPlane、SnapshotTree、EventSink、Comm
    ├── kits/                      # [L2 领域协议套件] continuum (张量/本构) + variational (CaseIR/Mesh/异构DofLayout/AlgebraicSystem/生态位Trait)
    ├── deck/                      # [独立双向转换子系统, 可单独发版 CLI `rdeck`] .bdf/.inp 等商业卡片 ↔ CaseIR 双向互转 + 网格体检 + Import/ExportReport
    ├── plugin-fem/                # [插件] FEM 数值方法（2D/3D 实体、B-bar、RBE2/MPC、并行组装、按属性分区应力平滑）
    ├── plugin-materials/          # [插件] 固体/岩土本构（Elastic、DruckerPrager…）
    ├── plugin-solvers/            # [插件] 约束 Pass + 第三方求解器/预条件薄适配器 (faer / 第三方Krylov / 远期SuiteSparse/MUMPS/PETSc) + 非线性驱动
    ├── plugin-io/                 # [插件] 插件化输出 (v0.1: Binary VTU/PVD, CSV, MemoryProbe, JsonlEventSink; v0.2: HDF5+XDMF) + Checkpoint
    ├── plugin-tui/                # [插件] 终端实时监控看板 (ratatui 消费 EventSink，纯外挂、可随时卸载)
    ├── control/                   # [统一控制面引擎] 细粒度会话API、EntityRegistry、ModelCatalog、ModelMutation/Preview、精准诊断反馈、对标/批试算、Budget、CLI
    ├── py-sdk/                    # [Python 主前端] PyO3 绑定：白盒 sol_101/sol_106、Eager+Trace、零拷贝 NumPy、Python 自定义算子
    ├── mcp/                       # [可选薄协议壳, v0.2] 将 crates/control 暴露为标准 MCP 工具接口（供外部 Agent 接入）
    └── benchmarks/                # [验收护栏] Patch Test、Kirsch/悬臂梁收敛阶、算法互换矩阵、弹塑性二次收敛、细粒度控制/回滚/对标闭环
```

### 编译期单向依赖规则
`kernel` ← `kits` ← `{deck, plugin-fem, plugin-materials, plugin-solvers, plugin-io, plugin-tui}` ← `control` ← `{py-sdk, mcp, benchmarks}`  
> 注：`crates/deck` 零依赖任何求解器/本构/FEM 插件，可直接作为独立 CAE 格式互转与模型体检软件（`rdeck`）编译发版。

---

## 3. L1 微内核协议（`crates/kernel`）

### 3.1 插件注册、DI 与 Capability Dispatcher（`kernel::plugin`）
- 每个插件注册 `PluginDescriptor { id, slot, version, param_schema, provides, requires, description }`；
- 类似 PyTorch `Dispatcher` + 静态预检：当 `constraint.lagrange` 产出 `MatrixProperty::SymmetricIndefinite` 而用户/Agent 选了仅支持 `[SPD]` 的 `solver.pcg` 或 `solver.faer_llt` 时，分解前立刻拦截并返回 `CAPABILITY_MISMATCH` + 合法替代插件列表（如 `solver.faer_ldlt`、`solver.faer_lu`、`solver.minres`）。

### 3.2 双通道数据面与设备抽象（`kernel::data_plane`）
- **`DeviceKind` 设备标签**：`FieldBuffer` 与 `CscMatrix` 均显式携带 `device: DeviceKind`（`Cpu | Cuda(usize) | Wgpu(usize)`，v0.1 仅实现 `Cpu`），通过显式 `to_device(...)` 传输，**严禁静默隐式 CPU↔GPU 拷贝**；`Dispatcher` 在执行前校验算子输入设备一致。
- **`FieldBuffer`**：自描述元数据（`name`, `dtype`, `shape`, `device`, `location: Node | ElementCenter | ElementCorner | GaussPoint | Global`, `units`, `property_group?`）+ 零拷贝共享缓冲句柄（CPU 侧基于 `Arc<[f64]>` / `Arc<[usize]>` 实现 CoW 快照与零拷贝导出至 NumPy / Arrow / HDF5）。
- **`CscMatrix` / `CsrMatrix`**：纯原始三数组（`col_ptrs`, `row_indices`, `values`）+ 显式元数据 `device`、`storage: SymmetricUpper | SymmetricLower | General` 与 `property: Spd | SymmetricIndefinite | Unsymmetric`。

### 3.3 通用 Pass、AnalysisCache 与 DagGraph（`kernel::pass` & `kernel::dag`）
- **借鉴 LLVM New Pass Manager**：提供与物理无关的 `Pass` trait、`AnalysisCache`、`PreservedSet` 和 `VerifierPass` 钩子；
- **DagGraph（工作流执行与符号追踪）**：
  - 不再引入 YAML 也不引入 `AlterPatch` DSL；
  - 正常运行时支持 **Eager 逐算子执行**（白盒 Python 代码直接控制流程）；
  - 当需要全图静态预检、无依赖算子自动 `rayon` 并行、或冻结成 `workflow.json` 供无 Python 集群重放时，对同一份白盒 Python 函数执行 **Symbolic Trace** 录制出纯 Rust `DagGraph` IR。

### 3.4 会话引擎、Git 式快照树与预算熔断（`kernel::session`）
- **Git 式 `SnapshotTree`**：每个关键检查点（如 `base_model_snapshot`、每个收敛载荷步、每次模型变更）生成唯一 `SnapshotId`，附带可读 `message`；未改动的网格与大数组通过 `Arc` 零拷贝共享。
- **支持细粒度步进与分叉**：`step_op` / `step_iter` / `step_increment` / `fork(snapshot_id, overrides)` / `rollback(snapshot_id)` / `race_parallel(branches, budget)`。
- **强制计算预算熔断（`Budget`）**：每次会话带安全默认预算（`max_wall_ms`, `max_memory_mb`, `max_iters`, `max_cutbacks`, `divergence_streak_limit`），防止 Agent 调参跑死或 OOM。
- **线程预算协调**：并发试算 $B$ 条分支时，在 $N$ 核机器上自动给单分支分配 $\lfloor N/B \rfloor$ 线程，防止嵌套 `rayon` 线程超订。

### 3.5 结构化事件总线与因果诊断（`kernel::telemetry`）
- 唯一事实源：所有进度、迭代残差、静力平衡自检、耗时分布、快照分叉和失败根因均通过 `EventSink` 发射强类型事件（可落盘 `events.jsonl` + `summary.json`，也可实时推给 `TuiPlugin` 或未来 Web/3D 渲染器）。
- **`DiagnosticError`**：携带 `FailureCause`（`CapabilityMismatch`, `UnsupportedAlterCard`, `NegativeJacobian`, `ZeroPivot`, `NonPositiveDefinite`, `ReturnMappingDiverged`, `BudgetExhausted`）、精确原外部定位（`external_node_id`, `external_elem_id`, `dof`）及可机读修复建议。

### 3.6 两层正交并行与 3 条 MPI 纪律（`kernel::comm`）
1. **任务级自动并行**：DAG 无依赖算子并发 + Agent 批量参数/分支试算并行；
2. **数据级 SPMD 通信协议（`CommBackend` + `PartitionedIndexMap`）**：
   - v0.1 严格守住 **3 条分布纪律**：① `CommBackend` 贯穿所有算子；② `DofLayout` 底层区分 `owned` 与 `ghost` 自由度；③ 所有全局归约（残差范数、能量范数、极值、收敛判断）**一律强制走 `comm.all_reduce_*`**；
   - v0.1 使用 `SerialComm` + 内存模拟多分区（`MockMultiRank`）单测验证 Halo 同步；v0.2/v0.3 开启 `feature = "mpi"` 接入真实 `rsmpi` + 区域分解 + 分布式求解器，上层零改动。

---

## 4. L2 领域协议套件（`crates/kits`）

### 4.1 连续介质力学协议（`kits::continuum`）
- **符号约定（全框架唯一）**：应力/应变采用**连续介质力学惯例（拉为正，压为负）**，孔隙水压力压为正；岩土本构在插件内部显式转换。
- **张量原语**：统一 3D 对称 6 分量 $[xx, yy, zz, xy, yz, zx]$，编译期拆分为两个独立新类型 `Stress([f64; 6])` 与 `EngineeringStrain([f64; 6])`（工程剪应变 $\gamma_{ij}=2\varepsilon_{ij}$）。平面应变自动保留真实 $\sigma_{33}$。内置稳健特征值分解、不变量与经数值差分校验的导数。
- **本构协议（`ConstitutiveModel`）**：提供面向 **SoA 分桶切片**的批量评估接口 `evaluate_batch`（按 `(CellType, MatId)` 连续分桶，避免 CPU 缓存抖动与未来 GPU Warp 分化），严格分离 `committed` 与 `trial` 状态，天然支持不收敛时无损回滚与自动减步。

### 4.2 变分与 CAE 核心协议（`kits::variational`）
- **规范 `CaseIR` 与 `MeshIR`**：
  - 三级拓扑引用：**`Element → Property/Section → Material`**（原生兼容实体、壳、梁、复合材料）；
  - 规范 VTK/CGNS 参考单元局部节点序与面序；
  - 节点局部坐标系 `node_frames`（支持 `.bdf` `CORD2R/C/S` 与 `CP/CD`）；
  - 保留双向原始编号映射 **`ExternalIdMap`**（报错与对标直接报原 `.bdf`/`.inp` 真实编号）；
  - 保留语义名与别名（自动提取 HyperMesh `$ HMNAME` / ANSA `$ ANSA_NAME` 等注释标签）。
- **异构 `DofLayout`**：按激活单元、约束与物理场贡献动态激活每个节点的 `DofKind` 掩码（`Tx/Ty/Tz`, `Rx/Ry/Rz`, `Temp/Pore/Phase`, `Multiplier`, `Enriched`），实体节点保持 3 DOF，壳/梁节点自动 6 DOF，绝不全局浪费内存。
- **一般线性约束协议**：统一将 `SPC`、`MPC`、`RBE2`、`RBE3`、周期性边界抽象为 $Cu = g$。
- **LLVM 式双向代数系统（`AlgebraicSystem` + `SystemPass`）**：
  - 明确区分 **`Builder/Triplet` 态**（允许 `TopologyMutatingPass` 改拓扑）与 **`Frozen CSC` 态**（仅允许 `ValueOnlyPass` 原地改数值，保护 `SparsityPattern` 缓存）；
  - 每个 `SystemPass` 成对实现 `forward(sys) -> UndoToken` 与 `backward(sol, token)`，自动维护 `RecoveryStack`；求解完调用 `sys.recover(sol)` 按严格逆序还原全空间物理位移、支反力与乘子力；
  - 每个 Pass 显式声明 `PreservedAnalyses`（如 `SparsityPattern | Ordering | SymbolicFactor | MatrixSymmetry`），非线性迭代与多 `SUBCASE` 最大化复用符号分解；
  - 典型 Pass：`LocalFrameRotationPass`、`AutoSpcPass`、`ConstraintPass (Elimination/Penalty/Lagrange)`、`StaticCondensationPass`、`EquilibrationScalingPass`、`ReorderingPass`、`VerifyMatrixPass`；
  - **严格边界**：Pass 只作用于全局 `AlgebraicSystem`，**绝不下沉到单元刚度组装内部**（单元循环保持算子融合以保护内存带宽）。
- **三段式 `LinearSolver` + 正交 `Preconditioner` + `LinearOperator` 无矩阵抽象**：
  - 直接法与组装型求解器遵循三段式接口：`analyze(&SparsityPattern)` → `factorize(&CscMatrix)` → `solve(rhs)` / `solve_multi(rhs_cols)`，支持多 `SUBCASE` 一次分解解多工况与未来模态/伴随复用；
  - 迭代求解器与预条件器拆成两个独立槽位，支持自由组合；同时迭代求解器面向抽象的 **`LinearOperator`（提供 $y = Ax$）** 设计，`CscMatrix` 实现该协议，为未来 **GPU 无矩阵 FEM（Matrix-Free）** 突破 3D 显存墙留好原生插槽。

---

## 5. 独立双向卡片转换子系统与插件化输出体系

### 5.1 独立双向 CAE 卡片转换子系统（`crates/deck` / 独立 CLI `rdeck`）
本项目不做前处理，直接面向市场主流商业求解器输入卡片；通过星型 `CaseIR` 对称实现 **`DeckImporter`（读入）+ `DeckExporter`（反转写出）**，使 `crates/deck` 既是「仿真锈」的标准前置转换层，又能**独立编译发版为跨格式 CAE 模型互转与网格体检工具**（如 `rdeck convert model.bdf -o model.inp`、`rdeck inspect model.bdf`），并支撑把内置算例一键导出为 `.bdf`/`.inp` 供商业软件自动化对标：
- **Tier 1（首批 Rust 原生双向支持）**：
  - **NASTRAN `.bdf` / `.dat`**（支持 Free / Small 8字符 / Large 16字符定宽、省略 `E` 的科学计数法如 `1.25-5`、续行、`INCLUDE`、无序声明、`$ HMNAME` 语义注释提取；**遇到原版 NASTRAN `ALTER` 卡片直接报错 `UnsupportedAlterCard`，绝不静默忽略**）；
  - **Abaqus `.inp`**（`*NODE`/`*ELEMENT`/`*NSET`/`*ELSET`/`*SURFACE`/`*MATERIAL`/`*BOUNDARY`/`*EQUATION`/`*STEP`）。
- **Tier 2（后续按同一 `DeckImporter/DeckExporter` 协议补齐）**：ANSYS `.cdb`、LS-DYNA `.k`、Gmsh `.msh`；测试辅助保留轻量 `BuiltinGenerator`。
- **绝不静默丢数据（双向透明报告）**：
  - 读入强制产出 `ImportReport`（已识别卡片统计、不支持卡片及行号、网格质量与负雅可比预检）；
  - 写出强制产出 `ExportReport`（显式标明无损映射、跨软件等效近似降级项、目标格式不支持跳过项）；
- **核心 IR 纯净性原则**：`CaseIR` 保持格式无关与求解器无关；原格式专属的审计/注释透传信息统一放进求解器完全忽略的可选元数据扩展槽，绝不反向污染求解协议。
- **单位制原则**：严格原值透传，不做隐式单位换算，仅附加元数据标签。

### 5.2 插件化输出与监控体系（`crates/plugin-io` & `crates/plugin-tui`）
**彻底淘汰 `.f06` 文本墙**，所有输出与视图均为可插拔 `ResultSink` / `EventSink`：
- **场结果导出（`ResultSink`，按 `(branch_id, step_id, location)` 统一协议）**：
  - **v0.1 标配**：纯 Rust 零 C 依赖的 **Binary Base64 VTU + PVD**、**CSV 对标表**、零落盘 **`MemoryProbe`**；
  - **平级高阶插件（v0.1 尾声 / v0.2，feature `hdf5`）**：**HDF5 + XDMF**（静态网格只存一次 + 保留 `external_ids` + 分支/分步/按载体分层 Schema + 无损 Checkpoint），供 ParaView、PyVista 及未来任意高阶 3D/Web 后处理渲染器直接消费。
- **力学后处理硬口径**：
  - 原始积分点结果与平滑节点结果分离存储，互不覆盖；
  - 应力平滑算子默认**按属性/材料分区（`per_property_group = true`）独立平滑**，禁止跨材料界面抹平真实应力跳跃；
  - `SOL 101 / 106` 默认内置**外载荷合力/合力矩 vs 支反力合力/合力矩静力平衡自检**并写入遥测事件。
- **监控看板插件（`EventSink`）**：
  - **v0.1**：`TuiPlugin`（`crates/plugin-tui`，基于 `ratatui`，实时显示进度、对数残差折线、快照分支树、静力平衡红绿灯、Pass 耗时；无头/CI/Agent 模式下可随时卸载换 `JsonlEventSink`）；
  - **外挂扩展**：单文件静态 HTML 看板渲染器 / 独立外挂监听命令 `rustulation dashboard --watch <run_dir>`，保证计算进程绝不因 UI 挂起。

---

## 6. 白盒 Python 前端与外部控制面底层支撑

### 6.1 白盒 Python 编排与二次开发（`crates/py-sdk`）
标准求解序列（`sol_101`、`sol_106` 等）直接以**白盒 Python 函数全貌**提供，人类工程师或外部 Agent 可直接阅读、复制、改写流程（如自由增删平滑算子、调整 SystemPass 顺序、替换约束与求解器），并支持：
- **Eager 模式 + Symbolic Trace 模式**（同一份白盒 Python 函数，按需录制为静态 DAG 并行或冻结为 `workflow.json`）；
- **零拷贝 NumPy 视图 + Python 自定义算子挂钩**（粗/中粒度后处理、滤波、优化器无缝接入；百万级逐点内循环仍留在 Rust 或批量向量化中执行）。

### 6.2 细粒度底层控制面与精准反馈协议（`crates/control` → `py-sdk` & 可选 `mcp`）
外层 Agent 本身**不属于本项目职责**；本项目只负责在 `crates/control` 中提供完备、确定、细粒度的底层控制 API、回滚机制与精准结构化反馈，供任意外部调用方（外层 Agent、优化器、GUI、自动化脚本）安全接入：

1. **实体命名与寻址表（`EntityRegistry`）**：所有关键对象（材料、属性、区域、边界条件、载荷、工况）统一维护 `(internal_id, external_id, name, aliases, tags)`，自动保留 `.bdf` 中的 `$ HMNAME/$ ANSA_NAME` 名称，并支持外部注册业务别名（如 `"边界条件A"`）。
2. **低 Token 模型目录查询（`model.catalog()`）**：导入模型后直接产出精简结构化目录（各命名边界/载荷/材料的作用节点数、空间包围盒、当前参数与合力方向），外层 Agent 无需读取海量坐标即可精准定位目标实体。
3. **声明式强类型模型变更 + 影响预览 + 事务回退（`ModelMutation` + `preview_mutation`）**：
   - 外层 Agent 将决策翻译为强类型 `ModelMutation`（如更新某命名边界的 DOF/数值、缩放某载荷集、替换某区域材料）；
   - `preview_mutation` 返回精确变更 Diff、影响范围、是否使 `SparsityPattern` 失效及欠约束预警；执行后自动落入 `SnapshotTree`（附变更说明），支持任意版本一键回滚。
4. **对标评估与快照差异对比（`evaluate_target` + `diff_snapshots`）**：
   - 导入实验测点或 NASTRAN/Abaqus 参考结果（按 `ExternalIdMap` 自动对齐），输出总误差（RMSE / MaxRelErr）及偏差最大 Top-K 点位与偏差方向；
   - `diff_snapshots(snap_a, snap_b)` 输出两次快照间的关键指标增量与极值迁移，供外层 Agent 量化评估每次修改效果。
5. **基础快照热重算 + 批量并行试算（`fork` + `batch_evaluate`）**：
   - 从 `base_model_snapshot` 直接热覆盖参数并跳过读盘/建网/符号分解；
   - 一次提交 $K$ 组候选参数按线程预算并行跑完，零落盘返回 `TrialTable`（同时服务 Python 优化脚本与 MCP 热会话）。

---

## 7. 分阶段路线图与硬性物理验收标准

### 总体分期（单元族、SOL 族与硬件加速）
- **v0.1**：2D/3D 实体单元（`Tri3/Quad4/Quad8/Tet4/Tet10/Hex8/Hex20` + B-bar 防自锁，按 `(CellType, MatId)` 分桶与 SoA 状态排布）+ `RBE2/MPC`；**`SOL 101`（线性静力+多 Subcase）+ `SOL 106`（材料非线性静力）**；独立双向 `crates/deck`（`.bdf` ↔ `.inp` 互转与 `rdeck` CLI）；纯 CPU 跑通 `faer` 直接法 + 第三方 Krylov/预条件适配器；`VTU/PVD` + `TuiPlugin`；`control` 细粒度控制/回滚/对标引擎 + `py-sdk` 白盒 Python 前端（全库守住 `DeviceKind` / SoA / `LinearOperator` / 3 条 MPI 纪律）。
- **v0.2**：**`SOL 103`（正则模态特征值）** + 壳单元（`CQUAD4/CTRIA3` MITC4）与梁杆单元（`CROD/CBAR/CBEAM`，过 MacNeal-Harder 基准）+ 几何非线性大变形 + `Hdf5XdmfSink` + 薄 `crates/mcp` Server + 真实分布式 `feature = "mpi"` + **首批 GPU 线性求解器适配器**（如 `cuDSS` / `cuSPARSE` / `PETSc-GPU`，按 feature 隔离）。
- **v0.3**：接触非线性 / 瞬态动力学（`SOL 109/129`）/ 岩土多场耦合（Biot `u-p`、`MohrCoulomb`/`DuncanChang`/`CamClay`）与断裂（XFEM / 相场法）+ 伴随法灵敏度分析 + **GPU Matrix-Free 算子 / 显式粒子法 GPU 后端**。

### v0.1 实施阶段与验收门禁

- **Phase 0（归档与骨架）**：
  - 在当前 `master` 打 `legacy-2020` tag 并建 `archive/legacy-2020` 分支完整归档旧代码；
  - 清理主干并建立完整 Cargo Workspace 与 `.gitignore`；
  - **验收**：`cargo check --workspace` 全绿，核验 `kernel` 与 `kits` 依赖纯净。
- **Phase 1（微内核 + 领域协议：`kernel` + `kits`）**：
  - 交付 Plugin DI/Capability、`DataBag`/`CscMatrix`、`Pass`/`AnalysisCache`/`PreservedSet`、`DagGraph`、`SnapshotTree`、`EventSink`、`Budget`、`CommBackend`（含 `MockMultiRank`）；
  - 交付 `kits::continuum`（6 分量张量、特征值与导数）与 `kits::variational`（`CaseIR`、`MeshIR`、异构 `DofLayout`、`AlgebraicSystem` + `RecoveryStack`、生态位 Trait）；
  - **验收**：张量不变量与解析导数同中心差分误差 $< 10^{-8}$；独立验证 Capability 冲突拦截、DAG 自动并行、快照 CoW 分叉回滚、多分区 Halo 归约。
- **Phase 2（`SOL 101` 线性静力全闭环 + 双向 `deck` + 求解器 + TUI/VTU）**：
  - 交付 `crates/deck`（`.bdf` 含 `ALTER` 报错与 `$ HMNAME` 提取、`.inp`、双向 `DeckImporter/DeckExporter` 与 `rdeck` CLI）、`plugin-fem`（2D/3D 实体 + B-bar + `RBE2/MPC` + 按属性分区平滑）、`plugin-materials`（`Elastic`）、`plugin-solvers`（`Elimination/Penalty/Lagrange` + `AutoSpc/Equilibration/Verify` Pass + `faer` + 第三方 Krylov）、`plugin-io`（VTU/PVD/CSV/MemoryProbe）、`plugin-tui`（`ratatui` 看板）；
  - **物理验收（`benchmarks`）**：
    1. 扭曲 2D/3D 单元 **Patch Test** 误差 $< 10^{-12}$ 且静力平衡残差 $< 10^{-11}$；
    2. **悬臂梁 & 圆孔板 Kirsch 解析解**加密网格验证 $L^2$/能量范数收敛阶；
    3. **同生态位替换矩阵**：`Elimination`/`Penalty`/`Lagrange` × `faer(LLT/LDLT/LU)`/第三方迭代合法组合结果一致，`Lagrange + PCG/LLT` 精准拦截；
    4. 真实 `.bdf`（含多 `SUBCASE`、`MPC`/`RBE2`、`CORD2R`）端到端导入求解，且含 `ALTER` 的 `.bdf` 精准报错；验证 `.bdf ↔ CaseIR ↔ .inp` 双向互转与 Round-Trip 求解结果一致。
- **Phase 3（`SOL 106` 非线性弹塑性 + 细粒度控制面/回滚/对标 + Python 白盒前端）**：
  - 交付 `DruckerPrager`（隐式返回映射 + 一致切线刚度）、`FullNewton`/`ModifiedNewton` + `LineSearch` + 自动减步 `Cutback`；
  - 交付 `crates/control`（`EntityRegistry`、`ModelCatalog`、`ModelMutation` + `preview_mutation`、`diff_snapshots`、`evaluate_target`、`batch_evaluate`）与 `crates/py-sdk`（白盒 `sol_101`/`sol_106`、Eager + Trace、零拷贝 NumPy 与自定义算子）；
  - **验收（`benchmarks`）**：
    1. 一致切线刚度数值差分误差 $< 10^{-7}$，单轴/三轴加卸载验证 Newton 二次收敛与平面应变 $\sigma_{33}$；
    2. **细粒度模型操控与回滚闭环**：按命名实体修改边界条件 → `preview_mutation` Diff 校验 → 重算 → `diff_snapshots` 对比应力变化 → 一键回滚；
    3. **对标调参 + 发散自愈闭环**：基于 `base_model_snapshot` 热重算与 `batch_evaluate` 反演标定未知材料参数 $E, \nu$ 收敛至目标误差 $< 10^{-4}$；故意触发发散 → 精准诊断反馈 → `SnapshotTree` 分叉并行救援收敛。
