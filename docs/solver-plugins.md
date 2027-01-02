# 求解器插件

求解器由 Rust 宿主在启动阶段注册。每项注册把 `PluginDescriptor` 和有类型的 `SolverFactory` 绑定到同一个 ID。默认目录在首次预检、读取描述符或求解时初始化，之后只读。实例由单次调用或会话缓存持有。内置核心求解器采用静态链接，同时支持零编译依赖的 POSIX `dlopen` 运行时加载外部高性能后端（`solver.mkl_pardiso`、`solver.umfpack`、`solver.vulkan_pcg`），并由 `kernel::abi` 稳定 C-ABI 支撑外部动态库本构与原生插件扩展。

## 默认功能集

| 类型 | 插件 ID | 实现 |
| --- | --- | --- |
| 实数直接法（默认内置） | `solver.faer_llt`、`solver.faer_lu` | faer（纯 Rust，MIT） |
| 实数直接法（可选原生 OOC） | `solver.mumps`（特性 `backend-mumps`） | sequential MUMPS（CeCILL-C，`dmumps_seq`，`ICNTL(22)=1` 磁盘 OOC） |
| 实数直接法（运行时 `dlopen` + 原生 OOC） | `solver.mkl_pardiso`（`MKL_RT_PATH` / 特性 `backend-mkl-pardiso`） | Intel oneMKL PARDISO（零闭源编译依赖，`IPARM(60)=2` 磁盘 OOC） |
| 实数直接法（可选 BSD） | `solver.superlu`（特性 `backend-superlu`） | SuperLU（BSD-3-Clause，原生 0-based CSC 超节点 LU） |
| 实数直接法（运行时 `dlopen`） | `solver.umfpack`（`UMFPACK_LIB_PATH` / 特性 `backend-umfpack`） | SuiteSparse UMFPACK（零 GPL 链接依赖，原生 0-based CSC 多波前 LU） |
| 实数迭代法 | `solver.pcg`、`solver.gmres`、`solver.minres` | Kryst 和 OxiBLAS |
| GPU 加速迭代法（运行时 `dlopen` `libvulkan`） | `solver.vulkan_pcg` | 纯 Rust SPIR-V Vulkan Compute（FP64 / FP32+FP64 混合精度缺陷修正、Jacobi & Chebyshev 多项式预条件，零 CUDA/ROCm 依赖） |
| 特征值 | `solver.eigen.lanczos`、`solver.eigen.subspace` | 现有特征值后端 |
| 非线性 | `nonlinear.newton`、`nonlinear.modified_newton` | 增量驱动与步长控制 |
| 复数频响 | `solver.complex_direct` | 复数扫频工厂 |
| 分布式 | `solver.distributed_pcg`（可选特性 `mpi` 提供 `MpiComm`） | 带集体通信声明的分布式 PCG |

特性 `backend-faer` 和 `backend-krylov` 控制默认内置工厂；可选特性 `backend-mumps` / `backend-superlu` 通过 C 桥接分别静态链接 `dmumps_seq`（CeCILL-C）和 `superlu`（BSD-3-Clause）；`solver.mkl_pardiso` 与 `solver.umfpack` 采用零依赖 POSIX `dlopen` 运行时加载，核心代码仓保持 100% Apache-2.0 且无闭源/GPL 编译依赖（开 `backend-mkl-pardiso` / `backend-umfpack` 仅控制是否在 `SolverCatalog::builtins()` 中自动注册，也可由宿主显式调用 `register`）。可选特性 `mpi` 启用基于 `rsmpi` 的 `MpiComm` 后端。SOL 工作流负责组装、约束、调用后端、验收和提交。更换线性后端无需改动工作流；直接法同时提供细粒度三阶段微算子 **`solver.analyze` → `solver.factorize` → `solver.solve`**（通过 `StateBag` 零拷贝传递 `SymbolicFactorArtifact` / `NumericFactorArtifact`，支持无 `ControlSession` 的纯代数/FVM/MPM 复用以及多工况/多时间步/牛顿迭代的符号与数值因子跨步复用）。瞬态分析使用直接分解插件，时间积分仍由工作流控制。

## 接入实数线性后端

1. 为已有数值库实现 `kits::algebra::LinearSolver` 或 `IterativeLinearSolver`。迭代库能直接消费 CSC 时实现 `solve_assembled`。保留真实收敛信息。
2. 为后端分配唯一 ID，声明矩阵存储、对称性、正定性、主元和预条件要求。工厂创建的实例必须报告相同的 ID 和能力。
3. 在首次使用前调用 `SolverCatalog::builtins()?`，通过 `register(descriptor, factory)?` 加入后端，最后调用 `install_solver_catalog(catalog)?`。注册拒绝重复 ID、槽位和线性类别冲突。已初始化目录不能覆盖。
4. 用 `LinearSolverChoice::from_plugin_id` 选择后端。SOL 101 的工作流、Python 会话和 MCP 使用同一入口。SOL 106 只接受直接法。Python 白盒三阶段因子对象仍只支持 faer 的两种具体因子。

[可运行的接入示例](../crates/benchmarks/tests/solver_plugins.rs) 包装现有 faer LU，验证预检、配置序列化、工厂分派与实际分解计数。执行 `cargo test --locked -p benchmarks --test solver_plugins`。

## 验收与边界

- 预检利用插件声明筛选组合。数值秩亏和分解失败留给运行期诊断。MINRES 要求对称正定预条件器。
- 已组装问题复用库的稀疏接口。迭代状态、真实残差和后向误差分别检查。未收敛时不会发布结果。
- 其他类别有独立的工厂签名。特征值、非线性、频响和分布式算法的上层选择仍由各自的工作流或配置决定。新增类别或改变驱动协议需要扩展相应的类型接口。
