# GPU / MPI / 多物理耦合 / Python SDK 与 7 大差异化场景报告

> 覆盖 `ex17`–`ex18` + `demos/showcase_01..07` + `scripts/run_mpi_verify.sh` 真实硬件与跨方法闭环实测。
> 导航：[← 上一专题：6. L2 最优化 & L3 本构](l2-optim-l3-constitutive.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ 已是最后一专题 →

---

## EX17 · 103k-DOF RX 9070 Vulkan GPU (Poly/混合精度) & 3阶段缓存 & solver.auto

- **覆盖功能点**：L2 求解器矩阵：Vulkan FP64/FP32 混合精度 + Chebyshev 预条件 + 3阶段 Arc 缓存 + 自适应选型 + 持久化 MPI
- **独立可运行 Example**：[`crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs`](../../crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex17_gpu_mpi_solver_scaling`

![103k-DOF RX 9070 Vulkan GPU (Poly/混合精度) & 3阶段缓存 & solver.auto](figures/17_gpu_mpi_solver_scaling.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 103,823 DOF (47³) 3D 稀疏 SPD 矩阵 + 20 工况 6,400 DOF 多右端项复用 + 4 类病态/欺骗性矩阵 `solver.auto` 路由（另配 `scripts/run_mpi_verify.sh` 4 进程 MPI）。 |
| **② 计算结果 (Computed)** | RX 9070 Poly(d=3) 16.8ms (9.4x); Mixed res=1.06e-13；3阶段复用 20 工况 71.9→8.7ms (8.23x)。 |
| **③ 对标结果 (Reference)** | 全解误差 ≤7.7e-15，3阶段复用与全量重分解差值 0.0；`solver.auto` 准确识别欺骗性不定矩阵并自动回退 `faer_lu`。 |

---

## EX18 · Python SDK 全链路：FVM×FEM 耦合 + rl.geo 圈选积分 + rl.optim/mpm/fdm + 自 Profile

- **覆盖功能点**：L5 PyTorch 风格 `rl.{F,fem,fvm,fdm,mpm,optim,geo,profile}` + MCP 只读自愈 (`demos/showcase_01..07`)
- **独立可运行 Example**：[`examples/ex18_python_multimethod_geo_mcp.py`](../../examples/ex18_python_multimethod_geo_mcp.py)
- **复现命令**：`/home/lurker/miniconda3/bin/python3 examples/ex18_python_multimethod_geo_mcp.py`

![Python SDK 全链路：FVM×FEM 耦合 + rl.geo 圈选积分 + rl.optim/mpm/fdm + 自 Profile](figures/18_multiphysics_geo_mcp_profiler.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 非匹配 FVM(24×6) 传热场经 L2 `KdTree3D` 零文件映射至 FEM(16×4) 热膨胀 + `rl.geo` 逻辑组合几何圈选积分 + `rl.optim/mpm/fdm` + `rl.profile()`。 |
| **② 计算结果 (Computed)** | 同进程零文件 FVM→FEM 右端位移 0.003091 m；`rl.geo` FVM/FEM 子域积分均精确为 2.000000。 |
| **③ 对标结果 (Reference)** | 热膨胀解析解 0.003120 m (误差 0.925%)；`rl.geo` 积分误差 0.0；默认关闭自 Profile 捕获 4 段 Rust 热点。 |

---

## 附：7 大差异化优势现场演示 (`demos/run_all.py`) 与 4 进程持久化 MPI

| 场景 | 独立可运行脚本 | 实测结果 |
|---|---|---|
| 1. 白盒 3 阶段因子缓存 | [`demos/showcase_01_whitebox_reuse.py`](../../demos/showcase_01_whitebox_reuse.py) | 20 工况提速 **10.05x**，19/19 Arc 零拷贝命中 |
| 2. 纯矩阵自适应 `solver.auto` | [`demos/showcase_02_adaptive_solver.py`](../../demos/showcase_02_adaptive_solver.py) | 4 类矩阵自动路由 + 欺骗性不定矩阵自动回退 |
| 3. Vulkan FP64 GPU 512k DOFs | [`demos/showcase_03_vulkan_gpu.py`](../../demos/showcase_03_vulkan_gpu.py) | RX 9070 实测 **7.05x** 提速，MaxDiff `9.81e-11` |
| 4. 零全局矩阵 4 进程 MPI | [`demos/showcase_04_mpi_distributed.py`](../../demos/showcase_04_mpi_distributed.py) / [`scripts/run_mpi_verify.sh`](../../scripts/run_mpi_verify.sh) | 110k DOFs 4 进程组装 **3.55x** / 求解 **2.50x** |
| 5. 同进程 FVM×FEM 传场耦合 | [`demos/showcase_05_fvm_fem_coupling.py`](../../demos/showcase_05_fvm_fem_coupling.py) | 零跨插件依赖，误差 **0.925%**（2.6 ms） |
| 6. AI MCP 只读试算自愈 | [`demos/showcase_06_ai_mcp_loop.py`](../../demos/showcase_06_ai_mcp_loop.py) | 13 工具，2/2 试算自愈 + 0.15ms 回滚 |
| 7. Opt-in 自 Profile | [`demos/showcase_07_self_profiler.py`](../../demos/showcase_07_self_profiler.py) | 默认关闭单原子读，开启开销 **+0.6%**，导出 Perfetto/火焰图 |

---

**继续浏览**：[← 上一专题：6. L2 最优化 & L3 本构](l2-optim-l3-constitutive.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ 已是最后一专题 →
