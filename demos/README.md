# Rustulation 差异化优势端到端演示集 (`demos/`)

本目录包含 7 个可独立运行、零 Mock、直连本机真实 CPU / Vulkan GPU / MPICH / MCP / SQLite 运行时的端到端场景，用于量化展示 **仿真锈 (Rustulation)** 相对传统商业 CAE（Nastran / Abaqus / ANSYS / COMSOL）的架构代差。

## 一键运行全部 7 个场景

```bash
python3 demos/run_all.py
```

汇总实测指标与产物会写入 `demos/out/`（包含 `showcase_results.json`、Perfetto JSON 时间线、Flamegraph `.folded` 与 SQLite 历史库）。

## 场景清单

| # | 脚本 | 核心优势（vs 传统 CAE） |
|---|---|---|
| 1 | `python3 demos/showcase_01_whitebox_reuse.py` | 白盒微算子自由组装 + `Arc` 三阶段分解复用（20 工况）+ Python 零拷贝插桩 + SA-AMG 预条件复用 |
| 2 | `python3 demos/showcase_02_adaptive_solver.py` | $O(\text{nnz})$ 矩阵特征提取与 `solver.auto` 自适应路由（1D / 2D 紧内存 / 非对称 / 欺骗性不定矩阵自动回退） |
| 3 | `python3 demos/showcase_03_vulkan_gpu.py` | 无 CUDA 锁定、运行时 `dlopen` Vulkan Compute 原生 FP64 GPU 加速（AMD RX 9070 实测） |
| 4 | `python3 demos/showcase_04_mpi_distributed.py` | 零全局矩阵 MPI 本地组装 + 本地 SA-AMG 预条件分布式 PCG（1 / 2 / 4 进程强扩展） |
| 5 | `python3 demos/showcase_05_fvm_fem_coupling.py` | `plugin-fvm` 与 `plugin-fem` 编译期零交叉依赖 + 非匹配网格同进程零拷贝热-力耦合 |
| 6 | `python3 demos/showcase_06_ai_mcp_loop.py` | AI 原生 MCP 13 工具自治闭环：Preflight 体检 + 分支修改 + 毫秒树状快照回滚（共享 1 份 `Arc<MeshIR>`）+ SQLite 校准 |
| 7 | `python3 demos/showcase_07_self_profiler.py` | 默认零开销（1 次 `AtomicBool`）的可插拔自 Profile：Self-Time Top-K + Perfetto JSON + 火焰图 |
