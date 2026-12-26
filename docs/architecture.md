# 仿真锈（Rustulation）架构与核心协议设计书

> 版本：v1.1（定稿：M0/M1 冻结，M2–M6 渐进冻结）
> 定位：面向外部 AI Agent 亲和的**微内核、插件化、可组合、可回滚**现代 CAE 数值计算框架

---

## 1. 项目愿景与核心定位

**冻结范围**：本版确定 M0/M1 的依赖边界、静态插件描述、稀疏存储、能力模型、版本失效规则、自由度归属和物理量恢复骨架，以及第 7 节的路线与门禁。先用 `Quad4 + Elastic + SPC Elimination + faer_llt` 跑通 SOL 101。M2–M6 的条款给出设计约束和验收目标，各阶段开工前再冻结本阶段接口、数据格式和测试样例，用该阶段端到端结果验证。文中的目标能力不代表当前实现进度。

**仿真锈（Rustulation）** 是一个采用 Rust 编写的高性能**微内核 CAE 求解框架**，融合了三类成熟架构之长：
- **PyTorch 式前端与二次开发体验**：白盒 Python 求解序列（`sol_101`、`sol_106` 全貌可读可改）、Eager 步进、受限 Symbolic Trace 构图、只读零拷贝 NumPy 视图与 Python 自定义算子挂钩；
- **LLVM 式系统级 Pass 引擎**：全局代数系统（刚度矩阵前后处理）采用双向 `SystemPass (Forward + RecoveryStack)` + `AnalysisManager / PreservedAnalyses` 缓存复用 + `VerifierPass`；
- **面向外层 Agent 的完备支撑能力**：框架本身不内置 LLM 或自然语言交互逻辑，而是在底层提供可验证的控制原语（命名实体寻址、模型摘要目录、强类型模型变更与影响预览、Git 式快照树回滚、对标评估与批量并行试算），使外层 Agent 能够可靠地实现**自然语言控模型**、**调模型对标**与**参数/设计优化**。

### 六条不可违背的架构铁律

1. **编译期依赖防火墙**：`kernel` 严禁包含任何物理/力学概念，严禁依赖任何第三方求解器、网格库、图形库、TUI/Web 或 CPython；具体领域与平台依赖分别隔离在 `plugin-*`、`deck`、`py-sdk` 等适配层。
2. **控制面与数据面严格分离**：
   - 控制面（插件清单、能力契约、冻结 `WorkflowSpec`、Event 流、诊断、控制面指令）统一用 **JSON + JSON Schema**（**不引入 YAML**，不造第二套补丁 DSL）；
   - 数据面（网格、场变量、稀疏矩阵、状态数组）统一用**零拷贝自描述平坦缓冲区**（`FieldBuffer` / `CscMatrix`），热循环零序列化。
3. **能力契约协商（Capability Negotiation）**：同生态位插件替换（如罚函数 vs 拉格朗日乘子）执行前检查结构前提、自由度变化及求解器和预条件器兼容性，冲突时给出可机读替代方案。数值秩亏由运行时诊断。
4. **面向数据（Arena + SoA 分桶）与零 `Rc<RefCell>`**：实数计算统一 `f64`，网格单元与高斯点按 `(CellType, MatId)` 分桶并以 SoA（Structure-of-Arrays）连续存储，并行共享对象须满足 `Send + Sync`，同时满足 CPU SIMD 向量化、写时复制（CoW）快照、未来 MPI 与 GPU 合并访存。
5. **不重造工业求解器轮子**：线性/迭代/特征值求解器一律复用成熟第三方库，通过薄适配器藏在内部协议之后。
6. **协议、数学、物理、工程四类分层门禁**：按第 7 节逐阶段启用，已启用项目持续回归。M0 验证骨架，M1 起必须用实际物理闭环验证。

---

## 2. Cargo Workspace 目标结构与编译期依赖防火墙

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

箭头指向被依赖层，允许直接使用更低层。M1 的 `benchmarks` 可直接组合数值插件和 `kits`，无需提前实现 `control`。
> 注：`crates/deck` 零依赖任何求解器/本构/FEM 插件，可直接作为独立 CAE 格式互转与模型体检软件（`rdeck`）编译发版。

---

## 3. L1 微内核协议（`crates/kernel`）

### 3.1 插件注册与能力协商（`kernel::plugin`）

v0.1 采用编译期链接、启动期静态注册。`PluginDescriptor` 声明 `id / slot / version / protocol_version`、参数 Schema、`provides / requires`、说明、`deterministic`、读写槽位集、通信副作用、线程安全等级及生命周期（进程、会话或单次调用）。注册时检查协议版本和重复标识。可变会话状态不能在分支间隐式共享。

能力协商分三步。`kernel` 只解释通用属性和约束，领域插件在变换后更新属性。

1. **静态结构前提**。独立描述 `Symmetry`、`ExpectedDefiniteness`、`NeedsPivoting` 和 `PrecondRequirement`，均允许 `Unknown`。预期正定性只表达算法前提。静态模型不设 `Rank` 字段。
2. **运行前校验**。检查实际维数、布局、设备、存储、预条件器及后端能力。未知属性不能充当已验证的保证。拒绝已知冲突，返回 `CAPABILITY_MISMATCH` 和当前可用的兼容组合。对称拉格朗日鞍点系统拒绝 PCG/LLT，默认直接法为带部分选主元的 `solver.faer_lu`。只有显式验证支持 $2\times2$ 块选主元的后端才可声明通用对称不定分解能力。`solver.minres` 要求算子对称，预条件器为 SPD（无预条件时取恒等）。
3. **运行时诊断**。由数值分解报告零主元、秩亏迹象、非正定等失败，迭代法报告失效或停滞。记录后端、主元或迭代位置及可恢复的原始实体映射。零主元本身不能证明原矩阵秩亏。

### 3.2 数据面与设备（`kernel::data_plane`）

- `FieldBuffer` 携带 `name / dtype / shape / device / LocationTag(String) / units` 和共享句柄。CPU 以 `Arc<[f64]>` 或索引缓冲区持有数据。外部视图只读且保持底层所有权，受控写入执行 CoW 并更新关联版本。
- `DeviceKind` 预留 `Cpu | Cuda(usize) | Wgpu(usize)`，v0.1 仅实现 CPU。所有缓冲区和矩阵显式标注设备，调用 `to_device(...)` 才允许传输。调度前校验设备一致性。

| 矩阵 | 压缩指针及长度 | 内层索引 | 数值 |
|---|---|---|---|
| `CscMatrix` | `col_ptrs`，`ncols + 1` | `row_indices` | `values` |
| `CsrMatrix` | `row_ptrs`，`nrows + 1` | `col_indices` | `values` |

两者均记录 `nrows / ncols / device / storage`。CPU 内部指针和索引采用零基 `usize`，后端转换必须检查溢出。指针从 0 开始，单调不减，末项为 `nnz`，与索引和数值数组长度一致。冻结前累加合并重复项，段内索引严格递增且不越界。`General` 存储所有显式项，`SymmetricUpper / SymmetricLower` 只允许方阵并唯一存储指定半边，对角只计一次。存储约定不推导正定性。当半边对称存储输入仅接受 `General` 的后端（如 `faer_lu`）时，必须通过显式 `ExpandSymmetryPass`（或适配器显式展开）转为 `General` 并同步缓存版本，严禁隐式猜测或静默丢弃对称半边。

### 3.3 Pass、版本链与调度（`kernel::pass`、`kernel::dag`）

框架托管不可变版本链 `TopologyVersion → DofLayoutVersion → PatternVersion → NumericVersion → SolverConfigVersion`。版本关联父版本，分叉后不同修改不得复用同一标识。框架从最早受影响的层向下游传播失效，`PreservedAnalyses` 只能缩小可复用集合。`VerifierPass` 检查声明和实际变化，未声明影响的写操作按保守策略失效。

| 输入变化 | 最早失效位置 | 复用规则 |
|---|---|---|
| 网格连通性变化 | `TopologyVersion` | 重建布局及后续分析 |
| 激活自由度或消元映射变化 | `DofLayoutVersion` | 重建布局，重新验证模式和排序 |
| 变换后非零结构或排序变化 | `PatternVersion` | 重新做符号分析与数值分解 |
| 模式不变，刚度、切线或约束系数变化 | `NumericVersion` | 符号分析可复用，数值分解失效 |
| 后端、主元策略等配置变化 | `SolverConfigVersion` | 失效受影响的求解器缓存，改变排序时回溯到模式层 |
| 只有右端项变化 | 独立更新 RHS 与恢复数据 | 可共用数值分解，重新求解和恢复 |

`NumericVersion` 标识变换后的系数矩阵，包含约束集、自由度映射及影响矩阵的 Pass 参数。同一后端与配置下，多 `SUBCASE` 仅在 `NumericVersion` 一致时共用数值分解。符号缓存还须匹配模式、排序、后端和分析选项。各工况独立保存右端项及 `UndoToken`。热重算与冷启动遵循同一有效性判断。

`DagGraph` 从数据依赖、读写冲突和通信副作用建边，只有互不冲突且满足线程安全契约的节点可并行。执行等级见第 6 节。M0/M1 只需顺序执行核心算子。

### 3.4 会话、快照与预算（`kernel::session`，M4）

- `SnapshotTree` 为基础模型、已收敛步和已提交变更生成带父节点、版本及说明的 `SnapshotId`。支持 `fork / rollback / race_parallel` 及 `step_op / step_iter / step_increment`。按实际分配对共享缓冲区去重计费，CoW 新副本单独计费。`Retention` 控制保留窗口，`Pinned` 锚点免驱逐。预算不足时先驱逐可重建缓存，再按策略落盘或释放未固定快照。无法恢复时显式报错，不回退到其他版本。
- `Budget` 包含 `max_wall_ms / max_memory_mb / max_iters / max_cutbacks / divergence_streak_limit`。v0.1 **仅协作式取消**。在算子、迭代、组装批次边界检查 `CancellationToken`，超限停止调度，丢弃未提交状态并报告 `BudgetExhausted`。第三方单次分解内部不可抢占，不承诺硬时限或 OOM 隔离，不引入子进程沙盒。
- 有效线程预算 $N\ge1$，空批次直接返回。对 $B>0$，活跃分支数 $A=\min(B,N)$，每个分支最多 $\max(1,\lfloor N/A\rfloor)$ 个线程，其余排队。分支、DAG、Rayon 与后端线程池共享此预算。8 核 16 分支最多同时运行 8 条，每条 1 线程。

### 3.5 事件与诊断（`kernel::telemetry`）

`EventSink` 传递进度、指标、耗时、分支和失败事件，供 `events.jsonl`、`summary.json`、TUI 或外部订阅者消费。`DiagnosticError` 仅定义开放的 `ErrorDomain + Code`、上下文、因果链和机读建议。物理位置、外部编号与领域失败码由 `kits` 和适配器提供。

### 3.6 并行、通信与复现（`kernel::comm`）

- `CommBackend` 贯穿算子，`PartitionedIndexMap` 区分 `owned` 与 `ghost`，全局范数、极值与收敛判断统一走 `comm.all_reduce_*`，避免重复计入 ghost。v0.1 使用 `SerialComm` 与 `MockMultiRank` 验证 Halo 和归约。
- 同一 `CommBackend` 上的集合通信节点按所有分区一致的顺序建立显式串行 DAG 依赖边，禁止按各分区就绪顺序独立发起。v0.1 不做 sub-communicator 调度。真实 MPI 与区域分解留待后续版本。
- 默认多线程按数值容差回归，不承诺逐位一致。`deterministic = true` 只供单线程调试与回归，固定遍历和归约顺序并限制后端线程数。逐位对照限定在相同输入、构建、平台及支持确定性执行的插件组合内。

---

## 4. L2 领域协议套件（`crates/kits`）

`kits` 定义 `Node / ElementCenter / ElementCorner / GaussPoint / Global` 等位置标签和属性分组，维护 `NegativeJacobian / ReturnMappingDiverged` 等领域码及 `external_node_id / external_elem_id / dof` 定位。`deck` 负责卡片和原文件行号诊断。

### 4.1 连续介质力学协议（`kits::continuum`）
- **符号约定（全框架唯一）**：应力/应变采用**连续介质力学惯例（拉为正，压为负）**，孔隙水压力压为正；岩土本构在插件内部显式转换。
- **张量原语**：统一 3D 对称 6 分量 $[xx, yy, zz, xy, yz, zx]$，编译期拆分为两个独立新类型 `Stress([f64; 6])` 与 `EngineeringStrain([f64; 6])`（工程剪应变 $\gamma_{ij}=2\varepsilon_{ij}$）。平面应变自动保留真实 $\sigma_{33}$。内置稳健特征值分解、不变量与经数值差分校验的导数。
- **本构协议（`ConstitutiveModel`）**：提供面向 **SoA 分桶切片**的批量评估接口 `evaluate_batch`（按 `(CellType, MatId)` 连续分桶，避免 CPU 缓存抖动与未来 GPU Warp 分化），M1 使用无历史变量的弹性模型。
- **M5 状态事务**。固定增量起点的 `committed`。同一增量内每次 Newton 与 LineSearch 都从该起点和当前候选总增量重新计算 `trial`，禁止在上一次试探的历史变量上累加。拒绝候选时丢弃其试探状态。只有整步收敛才原子提交位移、载荷步和全部材料点状态并生成快照。发散、取消或 Cutback 保持起点不变，减步后从该起点重试。

### 4.2 变分与 CAE 核心协议（`kits::variational`）
- **规范 `CaseIR` 与 `MeshIR`**：
  - 三级拓扑引用：**`Element → Property/Section → Material`**（原生兼容实体、壳、梁、复合材料）；
  - 规范 VTK/CGNS 参考单元局部节点序与面序；
  - 节点局部坐标系 `node_frames`（支持 `.bdf` `CORD2R/C/S` 与 `CP/CD`）；
  - 保留双向原始编号映射 **`ExternalIdMap`**（报错与对标直接报原 `.bdf`/`.inp` 真实编号）；
  - 保留语义名与别名（自动提取 HyperMesh `$ HMNAME` / ANSA `$ ANSA_NAME` 等注释标签）。
- `IndependentLoadCase` 从共同基础状态独立展开，工况之间不继承结果。`SequentialStep` 以指定前步的收敛状态为起点，载荷与约束分别声明 `Inherit | Replace | Clear`。导入时解析各步有效集合，禁止把独立 `SUBCASE` 直接串成继承历史的 `STEP`。
- **异构自由度**。`DofOwner` 分为 `Node(NodeId)`、`Constraint(ConstraintId)`、`Element(ElemId)`。`DofLayout` 按贡献激活 `DofKind`，平面实体通常为 Tx/Ty，三维实体为 Tx/Ty/Tz，壳、梁或刚性连接按需激活转角。乘子归属约束，单元内部自由度归属单元。布局记录分区所有权、局部顺序和全局映射。
- **一般线性约束**。将 SPC、MPC、RBE2、RBE3 与周期性边界表示为 $Cu=g$。将支座行记为 $C_s$，内部约束行记为 $C_m$。

### 4.3 全空间、求解空间与恢复

- `PhysicalSystem` 保留原始自由度、坐标系、外载及未变换的刚度或等价内力重算入口。`ReducedSystem` 承载经 Pass 消元、增广、缩放和重排后的求解系统。`Builder/Triplet` 允许拓扑变换，`Frozen CSC` 只允许受控数值更新。两者遵循第 3.3 节的失效规则。
- `SystemPass.forward(sys) -> UndoToken` 记录逆变换所需的版本、自由度映射、坐标变换、缩放、置换、规定值和乘子索引等。`RecoveryStack` 按严格逆序调用 `backward(sol, token)` 还原全空间位移和可用乘子。禁止跨版本、跨工况误用令牌。非零规定值 $u_c=g$ 消元时求解 $K_{ff}u_f=f_f-K_{fc}g$，恢复时填回 $u_c$。
- **反力约定**。取 $f_{\rm int}-f_{\rm ext}+C^T\lambda=0$。乘子是约束方程的对偶量，约束作用在结构上的力为 $-C^T\lambda$。在原始空间计算 $r=f_{\rm int}(u)-f_{\rm ext}$。线弹性使用原始 $Ku$ 或等价单元内力，非线性按收敛的已提交状态重算，不推进历史。内部约束力 $q_m=-C_m^T\lambda_m$，支座反力 $R_s=r-q_m$ 在支承方向上提取。无显式乘子时按原约束方程和残差恢复约束力，无法唯一分摊时报告诊断。罚函数取 $\lambda=\alpha(Cu-g)$。禁止用已消元或缩放的矩阵回算支反力，禁止将内部力或乘子重复加入外力平衡。

- 典型 Pass：`LocalFrameRotationPass`、`AutoSpcPass`、`ConstraintPass (Elimination/Penalty/Lagrange)`、`StaticCondensationPass`、`EquilibrationScalingPass`、`ReorderingPass`、`VerifyMatrixPass`；
- **严格边界**：Pass 只作用于全局 `AlgebraicSystem`，**绝不下沉到单元刚度组装内部**（单元循环保持算子融合以保护内存带宽）。
- **三段式 `LinearSolver` + 正交 `Preconditioner` + `LinearOperator` 无矩阵抽象**：
  - 直接法与组装型求解器遵循三段式接口：`analyze(&SparsityPattern)` → `factorize(&CscMatrix)` → `solve(rhs)` / `solve_multi(rhs_cols)`，仅对符合第 3.3 节复用条件的多 `SUBCASE` 共享分解；
  - 迭代求解器与预条件器拆成两个独立槽位，按第 3.1 节验证组合；同时迭代求解器面向抽象的 **`LinearOperator`（提供 $y = Ax$）** 设计，`CscMatrix` 实现该协议，为未来 **GPU 无矩阵 FEM（Matrix-Free）** 突破 3D 显存墙留好原生插槽。

---

## 5. 独立双向卡片转换子系统与插件化输出体系

### 5.1 独立双向 CAE 卡片转换子系统（`crates/deck` / 独立 CLI `rdeck`）
本项目不做前处理，直接面向市场主流商业求解器输入卡片；通过星型 `CaseIR` 对称实现 **`DeckImporter`（读入）+ `DeckExporter`（反转写出）**，使 `crates/deck` 既是「仿真锈」的标准前置转换层，又能**独立编译发版为跨格式 CAE 模型互转与网格体检工具**（如 `rdeck convert model.bdf -o model.inp`、`rdeck inspect model.bdf`），并支撑把内置算例一键导出为 `.bdf`/`.inp` 供商业软件自动化对标：
- **Tier 1（首批 Rust 原生双向支持）**：
  - **NASTRAN `.bdf` / `.dat`（M3 核心子集）**（支持 Free / Small 8字符 / Large 16字符定宽、省略 `E` 的科学计数法如 `1.25-5`、续行、`INCLUDE`、无序声明、`$ HMNAME` 语义注释提取；**遇到原版 NASTRAN `ALTER` 卡片直接报错 `UnsupportedAlterCard`，绝不静默忽略**）；
  - **Abaqus `.inp`（M6 双向）**（`*NODE`/`*ELEMENT`/`*NSET`/`*ELSET`/`*SURFACE`/`*MATERIAL`/`*ELASTIC`/`*SOLID SECTION`/`*BOUNDARY`/`*EQUATION`/`*STEP`/`*STATIC`/`*CLOAD`/`*END STEP`）。
- **Tier 2（后续按同一 `DeckImporter/DeckExporter` 协议补齐）**：ANSYS `.cdb`、LS-DYNA `.k`、Gmsh `.msh`。测试用的轻量参数化网格构造器（`BuiltinGenerator`）归属 `crates/kits`（或 `benchmarks` 测试固件），不耦合在 `crates/deck` 内，确保 M1 零依赖 M3 的外部文件转换器。
- **双向报告**。`ImportReport` 记录识别统计、来源行号、网格质量及负雅可比检查，`ExportReport` 列明目标实体和信息损失。逐项标记 `Exact / Equivalent / Approximate / Unsupported`，近似项须说明假设及影响。`Unsupported` 按语义分流。
  - `UnsupportedPhysics` 涵盖影响刚度、质量、载荷、约束、本构、分析历史或无法证明无物理影响的内容。默认 **Fail-Closed**，阻止求解及等价性声明。`ALTER` 保留专用错误 `UnsupportedAlterCard`。仅可在用户逐项明确确认可描述的降级后求解降级模型，并保留记录，结果不得标为无损。
  - `IgnoredNonPhysical` 限于确认只影响输出、显示或注释的内容（如 `TITLE`、`ECHO`），告警后可继续。
- **独立验证**。源格式与目标格式分别求解，逐工况比对实际生效的载荷、约束、位移与反力。至少一侧使用独立基准或独立求解路径，同一转换器自读自写的往返结果只验证读写一致性。

- **核心 IR 纯净性原则**：`CaseIR` 保持格式无关与求解器无关；原格式专属的审计/注释透传信息统一放进求解器完全忽略的可选元数据扩展槽，绝不反向污染求解协议。
- **单位制原则**：严格原值透传，不做隐式单位换算，仅附加元数据标签。

### 5.2 插件化输出与监控体系（`crates/plugin-io` & `crates/plugin-tui`）
**彻底淘汰 `.f06` 文本墙**，所有输出与视图均为可插拔 `ResultSink` / `EventSink`：
- **场结果导出（`ResultSink`，按 `(branch_id, subcase_id, step_id, location)` 统一协议）**：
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
`sol_101`、`sol_106` 提供可读写的 Python 编排。更换算子、约束或 Pass 顺序后重新校验能力、读写依赖与恢复契约。执行等级显式区分如下。

| 等级 | 支持范围 | 边界 |
|---|---|---|
| Eager（M3 起） | 任意 Python 控制流、回调与逐算子执行 | 依赖 Python，不能据此承诺离线重放 |
| Traceable（M6） | 静态无环图及已注册的复合算子 | 遇到依赖运行时值的 Python 分支或循环时报出节点与源位置，禁止只录制某次路径 |
| Portable（M6） | 所有节点均有版本兼容的纯 Rust 注册实现 | 校验参数、设备、版本与依赖后冻结为 `workflow.json`。不可移植回调须阻止冻结并定位节点 |

M5 将 Newton、LineSearch、Cutback 的运行时控制流封装在可追踪复合算子内部，同时暴露单步入口。M6 用无 Python 环境验证重放，包括触发不同迭代次数与减步的输入。v0.1 无需通用控制流 IR。

`FieldBuffer` 向 NumPy 只导出只读、持有原缓冲区生命周期的零拷贝视图。写操作必须经受控接口执行 CoW 并通知框架更新版本。已有视图继续指向原版本，不能借可写别名绕过事务。

### 6.2 细粒度底层控制面与精准反馈协议（`crates/control` → `py-sdk` & 可选 `mcp`）
外层 Agent 本身**不属于本项目职责**；本项目只负责在 `crates/control` 中提供完备、确定、细粒度的底层控制 API、回滚机制与精准结构化反馈，供任意外部调用方（外层 Agent、优化器、GUI、自动化脚本）安全接入：

1. **实体命名与寻址表（`EntityRegistry`）**：所有关键对象（材料、属性、区域、边界条件、载荷、工况）统一维护 `(internal_id, external_id, name, aliases, tags)`，自动保留 `.bdf` 中的 `$ HMNAME/$ ANSA_NAME` 名称，并支持外部注册业务别名（如 `"边界条件A"`）。
2. **低 Token 模型目录查询（`model.catalog()`）**：导入模型后直接产出精简结构化目录（各命名边界/载荷/材料的作用节点数、空间包围盒、当前参数与合力方向），外层 Agent 无需读取海量坐标即可精准定位目标实体。
3. **声明式强类型模型变更 + 影响预览 + 事务回退（`ModelMutation` + `preview_mutation`）**：
   - 外层 Agent 将决策翻译为强类型 `ModelMutation`（如更新某命名边界的 DOF/数值、缩放某载荷集、替换某区域材料）；
   - `preview_mutation` 返回精确变更 Diff、影响范围、是否使 `SparsityPattern` 失效及欠约束预警；执行后自动落入 `SnapshotTree`（附变更说明），可回滚到仍保留或可从持久化恢复的版本。
4. **对标评估与快照差异对比（`evaluate_target` + `diff_snapshots`）**：
   - `evaluate_target` 用 `ExternalIdMap` 对齐实验测点或参考结果，强制匹配 `(units_tag, coord_frame, subcase/step, location, component_order, smoothing_mode)`，分区平滑还需匹配属性组。缺失、歧义或不匹配时返回具体差异，禁止直接评分。按可比物理量分别输出 RMSE、MaxRelErr、最大偏差 Top-K 及方向，零参考量按第 7 节处理；
   - `diff_snapshots(snap_a, snap_b)` 输出两次快照间的关键指标增量与极值迁移，供外层 Agent 量化评估每次修改效果。
5. **基础快照热重算 + 批量并行试算（`fork` + `batch_evaluate`）**：
   - 从 `base_model_snapshot` 分叉，按第 3.3 节逐层验证后跳过仍有效的读盘、建网或符号分析；
   - 一次提交 $K$ 组候选参数按线程预算并行跑完，默认在内存中返回 `TrialTable`，显式配置的快照落盘策略独立生效（同时服务 Python 优化脚本与 MCP 热会话）。

---

## 7. 分阶段路线图与分层验收标准

### 总体分期（单元族、SOL 族与硬件加速）
- **v0.1**：2D/3D 实体单元（`Tri3/Quad4/Quad8/Tet4/Tet10/Hex8/Hex20` + B-bar 防自锁，按 `(CellType, MatId)` 分桶与 SoA 状态排布）+ `RBE2/MPC`；**`SOL 101`（线性静力+多 Subcase）+ `SOL 106`（材料非线性静力）**；独立双向 `crates/deck`（`.bdf` ↔ `.inp` 互转与 `rdeck` CLI）；纯 CPU 跑通 `faer` 直接法 + 第三方 Krylov/预条件适配器；`VTU/PVD` + `TuiPlugin`；`control` 细粒度控制/回滚/对标引擎 + `py-sdk` 白盒 Python 前端（全库守住 `DeviceKind` / SoA / `LinearOperator` / 3 条 MPI 纪律）。
- **v0.2**：**`SOL 103`（正则模态特征值）** + 壳单元（`CQUAD4/CTRIA3` MITC4）与梁杆单元（`CROD/CBAR/CBEAM`，过 MacNeal-Harder 基准）+ 几何非线性大变形 + `Hdf5XdmfSink` + 薄 `crates/mcp` Server + 真实分布式 `feature = "mpi"` + **首批 GPU 线性求解器适配器**（如 `cuDSS` / `cuSPARSE` / `PETSc-GPU`，按 feature 隔离）。
- **v0.3**：接触非线性 / 瞬态动力学（`SOL 109/129`）/ 岩土多场耦合（Biot `u-p`、`MohrCoulomb`/`DuncanChang`/`CamClay`）与断裂（XFEM / 相场法）+ 伴随法灵敏度分析 + **GPU Matrix-Free 算子 / 显式粒子法 GPU 后端**。

### 7.1 v0.1 逐阶段交付与冻结

| 阶段 | 本阶段接口与交付 | 退出条件（持续回归前序门禁） |
|---|---|---|
| M0 | Workspace、最小 `kernel / kits`、注册与版本骨架、CSC/CSR 校验、`DofOwner` | `cargo check --workspace`、依赖防火墙、非法稀疏输入和版本失效测试。保留既有历史归档 |
| M1 | 内置 Quad4、Elastic、SPC 消元、`faer_llt`、物理与求解空间分离 | SOL 101 完成组装、求解、位移与反力恢复，解析拉伸、畸变补片和静力平衡通过 |
| M2 | Tet4/Hex8、RBE2/MPC、三种约束、`faer_lu`、第三方 Krylov、预条件器、AutoSpc 及恢复栈 | 非零支座位移、局部坐标系、MPC、缩放和重排组合恢复。验证零主元、重复约束、非法求解组合及罚函数独立门槛 |
| M3 | BDF 核心子集、多 SUBCASE、VTU/PVD、CSV、MemoryProbe、事件输出及 Python Eager | 真实 BDF 含 CORD2R、MPC/RBE2 和多工况，验证 ALTER 拦截、只读视图、双弹簧与冷启动对照 |
| M4 | `control`、命名与目录、变更预览、快照治理、批量试算、预算和对标 | 修改边界后热重算、差异对比与回滚，分支隔离、驱逐、取消、错配拒绝与参数反演 |
| M5 | SOL 106、DruckerPrager、Full/Modified Newton、LineSearch、Cutback、Python 复合算子与步进 | 单轴和三轴加卸载、平面应变 $\sigma_{33}$、切线及局部收敛阶（M5 弹塑性验证限定均匀应力/应变路径；若新增非均匀弹塑性弯曲/压痕算例，则将 `Quad4/Hex8` 的 B-bar 前置到 M5）。失败减步与直接小步基线一致，验证分支重试 |
| M6 | Tri3、Quad8/Tet10/Hex20、适用单元的 B-bar、分区平滑、双向 INP 与 `rdeck`、Traceable/Portable、TUI | 跨格式独立等价验证、网格加密、无 Python 重放及回调拒绝、DAG 通信顺序、MockMultiRank Halo 和归约验证 |

### 7.2 门禁与数学定义

- **协议**检查依赖方向、版本兼容、属性协商、数据布局与诊断。**数学**检查张量、稀疏运算、残差、变换恢复和本构导数。**物理**检查解析解、平衡、网格收敛和路径响应。**工程**检查回滚、复现、取消、内存和性能。每个新增算例记录输入、参考解、误差定义、容差及适用条件。
- 下列公式固定比较口径。新增算例参数、网格和阈值为**建议基线**，须在对应里程碑以独立参考解校验后固化到测试数据，不能按单次实测结果放宽。不同单位的量分开评分，出现非有限值直接失败。

#### M1 解析解、补片与平衡

1. 取单位厚度平面应力正方形，边长 $L$，左边 $u_x=0$，左下角 $u_y=0$，右边施加均布拉应力 $t$，其余自由。对各向同性线弹性材料，校验 $u_x=tx/E$、$u_y=-\nu ty/E$、$\sigma_{xx}=t$，左边合反力为 $-tL$。必须包含自由未知量。
2. 补片在 $2\times2$ Quad4 网格上将中心节点移动 $(0.1L,-0.05L)$，验证正雅可比。边界施加非零仿射场 $u^*=Ax+b$，内部自由，覆盖正应变与纯剪切。对节点位移和积分点应力分别计算 $e_q=\max_i\|q_i-q_i^*\|_2/\max(\max_i\|q_i^*\|_2,q_0)$，$q_0>0$ 为预先指定的同量纲参考尺度。良态直接法补片目标 $e_q<10^{-12}$，M2 起扩展到 3D。
3. 在统一全局坐标系取固定矩心 $O$。令 $F_i$ 为全部外力和恢复的支座反力，$m_i=(x_i-O)\times F_i+M_i$ 含外加力偶与支承力矩。分别计算

$$
e_F=\frac{\|\sum_i F_i\|_2}{\max(F_0,\sum_i\|F_i\|_2)},\qquad
e_M=\frac{\|\sum_i m_i\|_2}{\max(F_0L_0,\sum_i(\|(x_i-O)\times F_i\|_2+\|M_i\|_2))}.
$$

$F_0,L_0>0$ 为算例预设的特征力、长度，零载荷时使用同一尺度。补片目标 $\max(e_F,e_M)<10^{-11}$。线性求解另报变换系统后向误差 $\|Ax-b\|_\infty/(\|A\|_\infty\|x\|_\infty+\|b\|_\infty)$，分母为零且残差为零时记零。混合量纲系统先按预设尺度无量纲化。

#### M2–M4 约束、缓存和反演

- **精确约束**分别比较 Elimination 与 Lagrange 的全空间位移、支反力和 $Cu-g$，良态小模型按 L1。独立考核物理平衡与线性后向误差。求解器对照使用相同约束算法和同一组尺度。
- **罚函数**固定约束行尺度，令 $v(\alpha)=\|Cu_\alpha-g\|_\infty$。在非零约束反力且舍入误差未主导的区间，验证 $\log_{10}(v(\alpha)/v(10\alpha))$ 接近 1。建议以 $K=C=f=1,g=0$、$\alpha=10^3,10^4,10^5$ 为基线，斜率在 $[0.95,1.05]$，$v(10^4)\le10^{-4}$。另用 $K=I_2,C=[1,0]$ 验证条件数 $1+\alpha$ 超过算例阈值时告警。
- **缓存**用刚度 1 和 2 的三节点串联弹簧，中间节点承受单位力。固定左端、右端分别得到中间位移 1 和 0.5。M3 独立工况、M4 热变更与快照分叉均须与冷启动一致，另验证仅改变线性外载时复用分解。
- **参数反演**采用已知 $E^*,\nu^*$ 的合成测量，至少包含轴向与横向独立响应。对参数和观测无量纲化，先验证局部灵敏度矩阵两列线性独立且条件数在算例限值内。参数误差 $\max(|E/E^*-1|,|\nu-\nu^*|)$ 与归一化观测 RMSE 分别要求小于 $10^{-4}$。不可辨识时单独报告，不用低观测误差替代参数验证。

#### M5–M6 导数、Newton 与网格收敛

- **张量与一致切线**在无量纲坐标上取 $h_i=\epsilon_{\rm mach}^{1/3}\max(1,|x_i|)$，用中心差分逐列构造 $D_h$，检查 $\|D-D_h\|_F/\max(1,\|D_h\|_F)$。光滑张量不变量导数目标 $<10^{-8}$，一致切线目标 $<10^{-7}$。正负扰动从同一已提交状态出发。重特征值处单独验证不变量或子空间，屈服角点与分支切换用单侧检验。
- **Newton**仅在光滑解附近、切线一致且非奇异、线性求解足够准确、接受完整步长的 Full Newton 上验证二次收敛。对连续三次严格下降且高于舍入噪声的无量纲残差 $r_k$，估算 $p_k=\log(r_{k+1}/r_k)/\log(r_k/r_{k-1})$，建议在预设局部区间验证 $p_k\ge1.8$。样本不足单列，Modified Newton 及减步段不套用该门槛。
- **Kirsch 与悬臂梁**固定有限域和解析边界。Kirsch 取孔半径 $a$、外半径 $5a$ 的四分之一圆环，孔壁自由、切边对称、外弧施加解析牵引，并采用**极坐标结构化曲边等参加密**（保证 Serendipity `Quad8` 在曲边网格上保持渐近平行四边形性质与 $O(h^3)$ 理论阶）。梁算例采用与所选二维弹性解析解一致的端部边界。对形状规则且几何误差受控的网格取 $h,h/2,h/4,h/8$，计算位移 $L^2$ 误差和能量误差 $(\int_\Omega \Delta\varepsilon^T D\Delta\varepsilon\,d\Omega)^{1/2}$。用 $\log_2(e_h/e_{h/2})$ 取最后两段的较小值，光滑解的一次单元建议分别至少 1.8 和 0.9，二次单元至少 2.7 和 1.8。

### 7.3 Golden 考题验证集与三级容差规范（`crates/benchmarks/golden/`）

Golden 等级描述参考数据可比性，四类门禁描述验证内容。M1 先用内置模型和独立解析断言，M3 接入文件算例，M4 起通过 `crates/control::evaluate_target` 共用对标口径，保留独立解析基准。每题保存 `model.bdf` 或 `.inp`、`golden.json`、来源版本、复用许可、参考上下文与固定容差。下列来源为候选，逐例核验后入库。

- **公开开源考题来源（按阶段精选抽样入库）**：
  - **`SteveDoyle2/pyNastran`**（`models/` 与 `bdf/test/`）：真实 `.bdf` 语法边界 + 自带 `.f06`/`.op2` 参考结果（`SOL 101`）；
  - **`MystranSolver/MYSTRAN_Validation`**：标准 `.bdf`/`.dat` + 基线输出（`SOL 101`/`103`/`105`、`RBE2`/`MPC`/`CORD2R`）；
  - **`nasa/NASTRAN-95`**（`inp/` + `demoout/`）：130+ 原版 NASA NASTRAN 演示与测试题及官方输出；
  - **`smdogroup/tacs`**（`examples/`）：航空加筋板与 CRM 机翼盒段 `.bdf`（v0.2 壳/梁与优化压测）；
  - **`dnvgl/ExtFEMIO`**：`.bdf` 卡片语法边界最小测试集；
  - **`Dhondtguido/CalculiX`**（`test/`）：600+ 标准 `.inp` + `.dat.ref`（同时验证 `.inp`、`SOL 106` 弹塑性及 `.bdf ↔ .inp` 互转）；
  - **NAFEMS 公开基准题**：按公开几何/载荷自建干净 `.bdf`（`LE1`/`LE10`/`LE11`/Lamé/Kirsch，避免复制受版权保护商业网格）。
- **本地私有商业算例挂载（不入 git）**：通过环境变量 `RUSTULATION_GOLDEN_DIR` 自动加载本机商业 NASTRAN `tpl` 或私有工程 `.bdf` + 提取的 `golden.json`，保持公开仓库版权纯净。
- **三级分层容差**。每个字段预设同量纲的正绝对容差 $a$ 和相对容差 $r$，逐项要求 $|q-q^*|\le a+r|q^*|$。零参考量按绝对容差评分，单列最大绝对偏差，MaxRelErr 仅统计高于预设参考下限的项，无有效项时标记不适用。
  - **L1 数学精确层**。良态精确基准的无量纲误差目标 $<10^{-11}$，补片按第 7.2 节更严格的专项指标。跨格式只在无损且公式相同的可比字段上使用 L1。
  - **L2 同公式求解器对照层**。相同单元公式和积分阶次下，按外部编号及完整上下文对标 MYSTRAN / CalculiX 位移和反力，按字段选定 $10^{-6}$ 至 $10^{-4}$ 的相对容差。
  - **L3 NAFEMS / 商业工程参考层**。按题目与文献明确的输出口径确定工程容差（通常 $1\%$ 至 $5\%$），另验网格加密趋势。不得用该层放宽精确约束、求解残差或物理平衡门槛。

---

## 8. 面向多数值方法演进与二次开发自由度的架构约束（v1.2 增补）

为确保平台在不提前编写空壳代码的前提下，未来能够平滑长出 **FDM / FVM / MPM / 多物理场耦合**，同时为用户提供**绝对的流程改造与自定义函数自由度**，后续演进须遵守以下两套硬约束：

### 8.1 多数值方法（FDM / FVM / MPM）预留的 6 条解耦红线

1. **L4 `SnapshotNode` 泛化为通用 `StateBag`**：快照节点不得写死持有 `CaseIR` 或 `SubcaseResult`，须演进为按 `SlotId` 索引的不可变共享句柄表（`BTreeMap<SlotId, Arc<dyn StateArtifact>>`），各 artifact 自报 `type_tag`、`memory_bytes()` 与 checkpoint 序列化能力；并且大对象内部（如网格拓扑/坐标、粒子云、背景网格）必须按子组件 **结构共享（`Arc` CoW）**，修改材料/载荷/边界时严禁整份复制未改动的大网格。
2. **L4 `WorkflowNode` 从封闭枚举演进为开放 `OpInvocation`**：工作流节点不得持续向封闭 `enum` 硬编码新 SOL 或新方法，须统一为 `{ node_id, op_id, inputs, params, outputs }`，`PortableExecutor` 通过 `PluginRegistry` 动态调度已注册算子，保证未来接入 `fvm.*`、`fdm.*`、`mpm.*` 或耦合算子时 DAG 校验、调度与 `freeze/replay` 零重写。
3. **L4 变更与目录协议下沉为 `DomainAdapter` Trait**：`control` 仅保留通用的“查目录 → 预览 → 事务提交 → 差异对比 → 回滚”控制面原语，具体实体类型与变更语义（FEM 的 `Material/Property/Load/Spc`、FVM 的 `BoundaryPatch/TurbulenceModel`、MPM 的 `ParticleSeed`）由各领域适配器实现。
4. **L2 纯代数求解协议独立为 `kits::algebra`**：`LinearOperator`、`LinearSolver`、`Preconditioner` 与非线性残差/雅可比驱动属于纯代数算法，须从 `kits::variational` 独立为 `kits::algebra`，供 FEM、FVM、FDM 与隐式 MPM 共同复用。
5. **L2 跨方法公共协议平级放置**：时间推进与批步进（`kits::time`）、解析表达式（`kits::expr`）、跨网格/网格-粒子场映射（`kits::transfer`）及大变形连续介质本构均平级置于 `kits/` 顶层，严禁塞入 `kits::variational`；未来 `kits::{fdm, fvm, mpm}` 与 `kits::variational` 平级并列。
6. **L1 `kernel::data_plane` 严守四类纯数学载体**：只维护（1）稠密 N 维张量/场数组（`FieldBuffer`）、（2）稀疏线性算子（`CscMatrix`/`MatrixFreeOp`）、（3）不规则连接图（`CsrGraph`）、（4）SoA 列式实体表，严禁将 `Node/Element/Dof/Subcase` 等 FEM 概念泄漏进 `kernel`。

### 8.2 二次开发与自定义函数的四层渐进扩展契约

同一插件槽位按性能与可移植性分层开放，确保用户自由定制且外层 SOL 编排脚本零重写切换：

1. **流程编排层（白盒原语 + 批步进/事件守卫）**：向 Python 暴露细粒度算子与零拷贝矩阵/场句柄（所有重算子入口须释放 GIL），高频步进类 SOL 提供 `step_chunk(max_steps, stop_if)` 中间层，避免每步进出 Python 循环。
2. **自定义 Python 函数层（强制整桶 Batch/SoA 向量化回调）**：严禁暴露单点/单单元标量回调；所有 Python 函数槽位（载荷、边界、本构、单元、矩阵 Pass、后处理）一律按整桶 SoA 零拷贝 NumPy/DLPack 张量批进批出，将跨界开销从按点/按单元 $O(N)$ 压到按单元桶/批次数 $O(N_{\text{batch}})$。
3. **解析公式层（轻量 `ExprIR`）**：常规时空/状态解析公式（载荷、边界、停机判据）可经符号前端编译为可序列化字节码/JIT，实现 0 FFI、0 GIL、可哈希审计并支持 `freeze()` 脱离 Python 部署。
4. **原生插件层（同槽位版本化 C-ABI `.so`）**：复杂分支热循环算法可编译为原生动态插件挂回同一槽位 ID，实现探索期到工业千万自由度生产的零重写演进。

### 8.3 自动求解 Agent 的单线试错、轻量回滚与可行动诊断主路径

外层 Agent 的核心业务场景定位为**“模型给定、自动寻参算通并校核（Auto-Solve / Solver-Tuning / Calibration）”**，不以交互式改几何 Undo 或同机多分支竞赛并发作为主路径：

1. **单线顺序试错 + 求解内部满核并行**：并行计算集中用于单次求解内部（Rayon 多核 / 未来 MPI & GPU）；外层 Agent 试错默认采用**单线顺序执行 + 协作式早停预算（`Budget`：发散连击、迭代停滞、耗时/内存上限）**，避免同机多分支抢占 RAM 与 L3 带宽，保持运行环境干净（性能以固定环境多次运行统计并区分冷/热缓存，数值验收仍沿用 §3.4 容差准则）。
2. **低负荷轻量回滚与尝试事务隔离（严禁每微步全量快照）**：
   - 全程内存中仅常驻 **1 份只读共享模型网格（`Arc<Mesh>`）**；
   - 求解尝试采用事务化暂存（独立 `attempt_id` 与生效配置来源），失败只记录诊断，绝不脏写已接受配方，也禁止用失败配方名义误读旧结果；
   - 非线性/瞬态内循环用 `committed/trial` 双缓冲实现发散减步事务回退（对步数为常数份 2 份，对单步状态规模为线性 $O(N_{\text{state}})$）；跨配方重试最多保留有字节上限的 **1–3 个近期收敛锚点**（记录模型/材料版本、路径游标、步号、位移与完整已提交历史状态，不含 $K$ 与 $L/U$ 因子），仅在物理路径兼容时允许续算。
3. **预检菜单（Preflight）与可行动失败诊断（Actionable Diagnostics）**：
   - 求解前向 Agent 提供规模、稀疏度/直接法内存预估（标注估计阶段与不确定性）、局部坐标系/约束特征与合法兼容的 `Pass + Solver + Precond` 旋钮清单，与执行入口共用同一配方安全校验器；
   - 求解失败时返回结构化诊断对象（来源、索引空间、候选实体与定位可信度，证据不足时显式标记 `unknown`，不强行唯一指认原始 `GRID`），驱动外层 Agent 系统化收敛未知模型。

### 8.4 v1.2 演进落地优先级（安全护栏前置 + 需求驱动并轨）

1. **P0（安全阻断与可信回归门禁清零）**：先封堵静默错解（`Lagrange + AutoSPC` 组合阻断与原始 $Cu-g$/物理平衡校核，注意区分刚体约束与非刚体通用 MPC）、事务性尝试/配置隔离、回归门禁漏检（三位无 `E` 指数 F06 解析、新旧算例绝对质量门槛、全量 ID 集与参考覆盖校验）及 `SOL 106` 线程预算继承，再推进本地合法 BDF 语料库路线 **`BDF-0…BDF-7`**（避免与 §7.1 既定 `M0–M6` 混淆）：`BDF-1` 壳弯曲 → `BDF-2` 一维杆梁 → `BDF-3` `RBE3`/弹簧/棱柱/质量 → `BDF-4` 复材 → `BDF-5/6` `SOL 103/105` → `BDF-7` 热载荷。
2. **P1（白盒原语 + 渐进架构泛化）**：先落共享 `Arc<MeshIR>`、提交点流式摘要与兼容锚点、结构化异常诊断，以及 Python 细粒度原语 + 零拷贝 `CscMatrix` + `py.detach` + Batch 回调适配器；再按真实扩展需求渐进落地 `StateBag`、`OpInvocation` 与 `kits::algebra`（不打包塞进单次 SOL 101 拆解）。
3. **P2（公式与高频扩展）**：补齐轻量 `ExprIR`、`step_chunk` 批步进协议（为显式动力学/瞬态/MPM 铺路）与同槽位 C-ABI 动态插件加载器。

### 8.5 单一真相源 SOL 统一收口铁律（既有与未来全部 SOL 强制遵守）

所有已实现及未来新增的求解序列（`SOL 101 / 103 / 105 / 106` 及后续 `SOL 108 / 109 / 111 / 112 / ...`）严禁在 Rust 与 Python 侧各自维护重复编排胶水，必须统一遵守以下单一真相源契约：

1. **唯一细粒度算子库（`OperatorRegistry`）**：所有数值步骤（`fem.assemble_linear`、`fem.assemble_mass`、`fem.assemble_geometric_stiffness`、`pass.apply`、`pass.recover`、`solver.linear`、`solver.eigen`、`solver.nonlinear_step`、`fem.recover_fields`、`io.smooth`、`io.export` 等）均注册为 `OperatorRegistry` 算子，共享同一套 `StateBag`、`SolverCache` 与事务性 `attempt_id`。
2. **唯一白盒流程定义（`sol_<nnn>.py`）**：每个 SOL 在 `crates/py-sdk/python/rustulation/sol_<nnn>.py` 中只有唯一一套细粒度白盒序列（移除 `mode="composite"` 分叉）：
   - **Eager 模式**：逐行调用同一套注册算子（结果原子提交回 `Session` 快照、自动复用 `SolverCache`、允许插入自定义 Python `custom_passes` / `post_ops`）；
   - **Trace 模式**：同一份源码不改逻辑，直接生成由细粒度 `OpInvocation`（含 `ForEachSubcase` 子图与受控非线性循环算子）构成的纯数据 `sol_<nnn>.workflow.json`。
3. **唯一无 Python 执行引擎（`PortableExecutor`）与同步门禁**：仓库在 `crates/control/workflows/sol_<nnn>.workflow.json` 中内嵌由 `sol_<nnn>.py` 冻结生成的标准图；Rust CLI（`rustulation run`）与无 Python 集群直接由 `PortableExecutor` 执行标准图。CI 强制执行同步测试：实时 trace `sol_<nnn>.py` 并与内嵌 JSON 做规范等价比对，任何未同步漂移直接红灯拦截。
