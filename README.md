# 仿真锈（Rustulation）

**白盒、5 层物理隔离、微算子化、AI-Agent 亲和**的现代多方法 CAE 数值计算框架（Rust **18 Crate** + PyTorch 风格 Python 前端，Apache-2.0）。

### 在线交互体验（GitHub Pages · 纯静态零后端，支持 2D/3D WebGL 旋转/剖切/变形/瞬态动画）
- **交互式 2D/3D WebGL 后处理可视化器（`plugin-viz` · 20 实测场景）**：[https://lurkerphd.github.io/rustulation/viz/](https://lurkerphd.github.io/rustulation/viz/) ｜ 本地文件：[docs/viz/index.html](docs/viz/index.html)
  - **2D/3D 压剪接触翼裂纹 & 3D 裂纹扩展演示**：[**2D 压剪摩擦接触 S 形翼裂纹 (8帧)**](https://lurkerphd.github.io/rustulation/viz/?case=xfem_2d_wing_crack_contact) · [**3D 压剪摩擦接触翼裂纹 (6帧透视)**](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_wing_crack_contact) · [**3D 增量加载 $K_{Ic}$ 起裂软化 (12帧)**](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_incremental_kic) · [**3D 非平面 I+II+III 螺旋扭转 (7帧)**](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_twisting_mixed_mode) · [**3D 半椭圆弯曲前缘 (7帧)**](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_semi_elliptical_growth)
  - **更多 3D/瞬态场景**：[3D FEM 悬臂梁瞬态振动 (`SOL 109`, 41帧)](https://lurkerphd.github.io/rustulation/viz/?case=fem_3d_transient_beam) · [3D Scordelis-Lo 曲壳](https://lurkerphd.github.io/rustulation/viz/?case=fem_3d_scordelis_shell) · [3D FVM 立方腔流 + 矢量场](https://lurkerphd.github.io/rustulation/viz/?case=fvm_3d_cubic_cavity) · [3D FDM 瞬态热扩散 (25帧)](https://lurkerphd.github.io/rustulation/viz/?case=fdm_3d_transient_heat) · [3D MLS-MPM 圆柱沙柱坍塌 (25帧)](https://lurkerphd.github.io/rustulation/viz/?case=mpm_3d_granular_collapse) · [3D Taylor 撞击杆 (25帧)](https://lurkerphd.github.io/rustulation/viz/?case=mpm_3d_taylor_anvil) · [Riks 弧长翻转联动](https://lurkerphd.github.io/rustulation/viz/?case=fem_2d_riks_snapthrough) · [SIMP 拓扑优化](https://lurkerphd.github.io/rustulation/viz/?case=l2_2d_mbb_simp_topology)
  - 每个 3D/2D 场景均附带标准 **ParaView `.vtu` / `.vtp`** 一键下载。
- **5 层架构蓝图**：[静态高清图 (`docs/architecture-diagram.png`)](docs/architecture-diagram.png) ｜ [在线交互蓝图](https://lurkerphd.github.io/rustulation/architecture-diagram.html) ｜ [设计书 (`docs/architecture.md`)](docs/architecture.md)
- **25 项黄金基准可视化画廊**：[GitHub 原生 Markdown 版 (`docs/benchmarks/README.md`)](docs/benchmarks/README.md) ｜ [2D/3D XFEM 断裂专题 (`docs/benchmarks/xfem-fracture.md`)](docs/benchmarks/xfem-fracture.md) ｜ [3D 与瞬态专题 (`docs/benchmarks/3d-transient-showcase.md`)](docs/benchmarks/3d-transient-showcase.md) ｜ [在线画廊](https://lurkerphd.github.io/rustulation/benchmarks/index.html)
- **求解器插件指南 & 7 大差异化现场脚本**：[docs/solver-plugins.md](docs/solver-plugins.md) ｜ [`demos/run_all.py`](demos/run_all.py)

---

## 一、5 层物理目录与硬门禁全景

![仿真锈 5 层微算子架构与硬门禁全景图](docs/architecture-diagram.png)

| 物理层级 | 目录 | Crate 列表（共 18 个） | 独立硬门禁 |
|---|---|---|---|
| **L5 应用与交互层** | `crates/l5-apps/` | `py-sdk`、`mcp`、`plugin-tui`、**`plugin-viz`** | [`crates/l5-apps/gate.py`](crates/l5-apps/gate.py)（`mcp` 禁碰 `plugin_*`、`tui`/`viz` 仅 `kernel`、Python DAG 无环） |
| **L4 数值方法与编排层** | `crates/l4-methods/` | `fem-ir`、`plugin-fem`、`plugin-fvm`、`plugin-fdm`、`plugin-mpm`、**`plugin-xfem`**、`deck`、`plugin-io`、`control` | [`crates/l4-methods/gate.py`](crates/l4-methods/gate.py)（**FEM / FVM / FDM / MPM / XFEM 严格水平零互引**） |
| **L3 物理与连续介质层** | `crates/l3-physics/` | `continuum`、`plugin-materials` | [`crates/l3-physics/gate.py`](crates/l3-physics/gate.py)（零网格、零 `fem-ir`） |
| **L2 纯数学算法与求解器层** | `crates/l2-math/` | `kits`、`plugin-solvers` | [`crates/l2-math/gate.py`](crates/l2-math/gate.py)（零物理、零 `continuum`/`fem-ir`、`--no-default-features` 清洁） |
| **L1 通用微内核底座** | `crates/l1-foundation/` | `kernel` | [`crates/l1-foundation/gate.py`](crates/l1-foundation/gate.py)（0 workspace 依赖、外部依赖 ≤4、零领域术语） |

---

## 二、全功能点独立 Example 与「模型 · 计算结果 · 对标结果」可视化总表

> 下表全部 **25 个独立 Example** 均可直接运行（`cargo run --release -p benchmarks --example <name>` 或 `python3 examples/...`），并由 [`scripts/generate_benchmark_gallery.py`](scripts/generate_benchmark_gallery.py) 与 [`scripts/build_viz_site.py`](scripts/build_viz_site.py) 读取**真实求解器输出 JSON** 自动绘制三联图（**① 模型 ｜ ② 计算结果 ｜ ③ 对标结果**）与 2D/3D WebGL 交互场景。

| 编号 | 领域 / 对标标准 | 基准算例与专题报告 | 独立可运行 Example | 核心实测精度 / 性能 | 可视化三联图 |
|---|---|---|---|---|---|
| **EX01** | FEM 静力与壳/梁/约束 | [Lamé 厚壁圆筒 & Kirsch 圆孔板 (SOL 101)](docs/benchmarks/fem-statics-shells.md) | [`ex01_fem_lame_kirsch.rs`](crates/benchmarks/examples/ex01_fem_lame_kirsch.rs) | **Kt 误差 0.164%** | [三联图](docs/benchmarks/figures/01_fem_lame_kirsch.png) |
| **EX02** | FEM 静力与壳/梁/约束 | [CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 简支板](docs/benchmarks/fem-statics-shells.md) | [`ex02_fem_curved_shells.rs`](crates/benchmarks/examples/ex02_fem_curved_shells.rs) | **筒壳误差 0.293%** | [三联图](docs/benchmarks/figures/02_fem_curved_shells.png) |
| **EX03** | FEM 静力与壳/梁/约束 | [CBEAM / PBEAM 非零中性轴/剪心偏置悬臂梁](docs/benchmarks/fem-statics-shells.md) | [`ex03_fem_offset_beam.rs`](crates/benchmarks/examples/ex03_fem_offset_beam.rs) | **解析误差 4.6e-12** | [三联图](docs/benchmarks/figures/03_fem_offset_beam.png) |
| **EX04** | FEM 静力与壳/梁/约束 | [SUPORT / SUPORT1 自由体惯性释放 (Inertia Relief)](docs/benchmarks/fem-statics-shells.md) | [`ex04_fem_inertia_relief.rs`](crates/benchmarks/examples/ex04_fem_inertia_relief.rs) | **弯矩误差 1.6e-13** | [三联图](docs/benchmarks/figures/04_fem_inertia_relief.png) |
| **EX05** | FEM 静力与壳/梁/约束 | [异构非匹配网格 *TIE (Wohlmuth 对偶 Mortar) & *COUPLING](docs/benchmarks/fem-statics-shells.md) | [`ex05_fem_tie_coupling.rs`](crates/benchmarks/examples/ex05_fem_tie_coupling.rs) | **片试验误差 3.4e-15** | [三联图](docs/benchmarks/figures/05_fem_tie_coupling.png) |
| **EX06** | FEM 动力学、非线性与扩展 | [SOL 103 模态、SOL 105 欧拉屈曲 & Craig-Bampton CMS 超单元](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex06_fem_modal_buckling_cms.rs`](crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs) | **DOF -94.0% / 误差 0.10%** | [三联图](docs/benchmarks/figures/06_fem_modal_buckling_cms.png) |
| **EX07** | FEM 动力学、非线性与扩展 | [SOL 108/111 频响分析 (FRF) & SOL 109/112 瞬态动力学](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex07_fem_dynamics_frf_transient.rs`](crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs) | **FRF 误差 3.0e-16** | [三联图](docs/benchmarks/figures/07_fem_dynamics_frf_transient.png) |
| **EX08** | FEM 动力学、非线性与扩展 | [Crisfield Riks 弧长法 (Von Mises 浅桁架跳跃失稳)](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex08_fem_riks_arc_length.rs`](crates/benchmarks/examples/ex08_fem_riks_arc_length.rs) | **全路径误差 2.7e-11** | [三联图](docs/benchmarks/figures/08_fem_riks_arc_length.png) |
| **EX09** | FEM 动力学、非线性与扩展 | [面-面 Mortar 接触、螺栓预紧 & 生死单元 (*MODEL CHANGE)](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex09_fem_mortar_pretension_birthdeath.rs`](crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs) | **Mortar 误差 2.3e-14** | [三联图](docs/benchmarks/figures/09_fem_mortar_pretension_birthdeath.png) |
| **EX10** | FEM 动力学、非线性与扩展 | [SOL 153 稳态热传导、SOL 159 瞬态冷却 & 热-力耦合](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex10_fem_thermal_coupled.rs`](crates/benchmarks/examples/ex10_fem_thermal_coupled.rs) | **热应力误差 1.2e-16** | [三联图](docs/benchmarks/figures/10_fem_thermal_coupled.png) |
| **EX11** | FEM 动力学、非线性与扩展 | [外部 Rust ElementKernel + ElementRegistry 自定义非线性单元](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex11_custom_element_kernel.rs`](crates/benchmarks/examples/ex11_custom_element_kernel.rs) | **解析根误差 3.6e-14** | [三联图](docs/benchmarks/figures/11_custom_element_kernel.png) |
| **EX12** | FVM 对标 OpenFOAM | [Ghia Re=100 顶盖驱动方腔流、Poiseuille、TVD & OpenFOAM 字典](docs/benchmarks/fvm-openfoam.md) | [`ex12_fvm_openfoam_cavity_poiseuille.rs`](crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs) | **Ghia u L2=0.35%** | [三联图](docs/benchmarks/figures/12_fvm_openfoam_cavity_poiseuille.png) |
| **EX13** | FDM 对标 Clawpack / PETSc DMDA | [1D Sod 激波管 (WENO5-JS+HLL) & 4阶 Poisson & 2D 热传导 CN & Burgers](docs/benchmarks/fdm-clawpack.md) | [`ex13_fdm_sod_poisson_heat.rs`](crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs) | **Sod 0.50% / 4阶 3.90** | [三联图](docs/benchmarks/figures/13_fdm_sod_poisson_heat.png) |
| **EX14** | MPM 对标 Anura3D / Taichi | [Bui (2008) 颗粒柱坍塌、双弹性圆盘碰撞 & J2 Taylor 撞击杆](docs/benchmarks/mpm-anura.md) | [`ex14_mpm_bui_disks_taylor.rs`](crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs) | **Bui L∞/L0=2.16** | [三联图](docs/benchmarks/figures/14_mpm_bui_disks_taylor.png) |
| **EX15** | L2 最优化 & L3 工业本构 | [MBB 梁 SIMP 拓扑优化 (MMA) & Svanberg 5杆 & 100D L-BFGS-B & 无梯度优化](docs/benchmarks/l2-optim-l3-constitutive.md) | [`ex15_l2_optim_simp_mma.rs`](crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs) | **柔度 -74.7%** | [三联图](docs/benchmarks/figures/15_l2_optim_simp_mma.png) |
| **EX16** | L2 最优化 & L3 工业本构 | [L3 本构库：Mooney-Rivlin / Yeoh / Ogden / Prony 粘弹 / Norton-Bailey 蠕变](docs/benchmarks/l2-optim-l3-constitutive.md) | [`ex16_l3_constitutive_curves.rs`](crates/benchmarks/examples/ex16_l3_constitutive_curves.rs) | **解析误差 1e-15** | [三联图](docs/benchmarks/figures/16_l3_constitutive_curves.png) |
| **EX17** | GPU / MPI / 多物理 / AI 控制面 | [103k-DOF RX 9070 Vulkan GPU (Poly/混合精度) & 3阶段缓存 & solver.auto](docs/benchmarks/gpu-mpi-multiphysics.md) | [`ex17_gpu_mpi_solver_scaling.rs`](crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs) | **GPU 9.4x / 复用 8.2x** | [三联图](docs/benchmarks/figures/17_gpu_mpi_solver_scaling.png) |
| **EX18** | GPU / MPI / 多物理 / AI 控制面 | [Python SDK 全链路：FVM×FEM 耦合 + rl.geo 圈选积分 + rl.optim/mpm/fdm + 自 Profile](docs/benchmarks/gpu-mpi-multiphysics.md) | [`ex18_python_multimethod_geo_mcp.py`](examples/ex18_python_multimethod_geo_mcp.py) | **耦合 0.93% / 积分 0.0** | [三联图](docs/benchmarks/figures/18_multiphysics_geo_mcp_profiler.png) |
| **EX19** | **3D & 瞬态 · FEM** | [3D Hex8 悬臂梁瞬态振动 (`SOL 109/112`)、3D 模态 (`SOL 103`) & 3D 瞬态热冷却 (`SOL 159`)](docs/benchmarks/3d-transient-showcase.md) | [`ex19_fem_3d_solid_transient_modal.rs`](crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs) | **109/112 0.0024% · 热 0.65%** | [三联图](docs/benchmarks/figures/19_fem_3d_transient_modal.png) · [3D 交互](https://lurkerphd.github.io/rustulation/viz/?case=fem_3d_transient_beam) |
| **EX20** | **3D & 瞬态 · FVM** | [3D 顶盖驱动立方腔 (`12³ SIMPLE+Rhie-Chow`)、3D Poiseuille & 瞬态 `PISO` 30帧](docs/benchmarks/3d-transient-showcase.md) | [`ex20_fvm_3d_cavity_pipe.rs`](crates/benchmarks/examples/ex20_fvm_3d_cavity_pipe.rs) | **连续 8.6e-9 · PISO 0.22%** | [三联图](docs/benchmarks/figures/20_fvm_3d_cavity_piso.png) · [3D 交互](https://lurkerphd.github.io/rustulation/viz/?case=fvm_3d_cubic_cavity) |
| **EX21** | **3D & 瞬态 · FDM** | [3D 瞬态热扩散 (`StructuredGrid3D` Crank-Nicolson 25帧) & 3D Poisson 收敛](docs/benchmarks/3d-transient-showcase.md) | [`ex21_fdm_3d_heat_poisson.rs`](crates/benchmarks/examples/ex21_fdm_3d_heat_poisson.rs) | **CN 0.28% · 3D 收敛阶 2.01** | [三联图](docs/benchmarks/figures/21_fdm_3d_heat_poisson.png) · [3D 交互](https://lurkerphd.github.io/rustulation/viz/?case=fdm_3d_transient_heat) |
| **EX22** | **3D & 瞬态 · MPM** | [原生 3D MLS-MPM：3D 圆柱沙柱坍塌、3D J2 Taylor 撞击杆 & 3D 弹性双球对撞](docs/benchmarks/3d-transient-showcase.md) | [`ex22_mpm_3d_spheres_collapse.rs`](crates/benchmarks/examples/ex22_mpm_3d_spheres_collapse.rs) | **R/R0=1.78 (对称 4.4e-15)** | [三联图](docs/benchmarks/figures/22_mpm_3d_collapse_taylor.png) · [3D 交互](https://lurkerphd.github.io/rustulation/viz/?case=mpm_3d_granular_collapse) |
| **EX23** | **2D/3D · XFEM 断裂力学** | [2D/3D XFEM：SENT 非协调裂纹、45° 混合型弯折、9 步零重划扩展 & 3D Hex8 穿透裂纹体](docs/benchmarks/xfem-fracture.md) | [`ex23_xfem_fracture_propagation.rs`](crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs) | **Tada 1.48% · 3D 0.62% · 0.34°** | [三联图](docs/benchmarks/figures/23_xfem_fracture_propagation.png) · [3D 交互](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_edge_crack) · [2D 扩展动画](https://lurkerphd.github.io/rustulation/viz/?case=xfem_2d_crack_propagation) |
| **EX24** | **3D · XFEM 显式曲面裂纹扩展** | [3D 显式曲面扩展：增量加载 $K_{Ic}$ 软化、非平面 I+II+III 螺旋扭转、半椭圆弯曲前缘 & Sneddon 币形裂纹](docs/benchmarks/xfem-fracture.md) | [`ex24_xfem_3d_crack_propagation.rs`](crates/benchmarks/examples/ex24_xfem_3d_crack_propagation.rs) | **NR 0.7% · Sneddon 5.9% · 软化 -56%** | [三联图](docs/benchmarks/figures/24_xfem_3d_crack_propagation.png) · [3D 增量软化](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_incremental_kic) · [3D 扭转](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_twisting_mixed_mode) · [3D 半椭圆](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_semi_elliptical_growth) |
| **EX25** | **2D/3D · XFEM 压剪摩擦接触** | [2D/3D 压剪摩擦接触 XFEM：防穿透库仑滑移/自锁 & 单轴受压翼裂纹 (Wing Crack) 扩展](docs/benchmarks/xfem-fracture.md) | [`ex25_xfem_wing_crack_contact.rs`](crates/benchmarks/examples/ex25_xfem_wing_crack_contact.rs) | **μ=0.3 误差 1.86% · 起裂 70.5°** | [三联图](docs/benchmarks/figures/25_xfem_wing_crack_contact.png) · [2D 翼裂纹](https://lurkerphd.github.io/rustulation/viz/?case=xfem_2d_wing_crack_contact) · [3D 翼裂纹](https://lurkerphd.github.io/rustulation/viz/?case=xfem_3d_wing_crack_contact) |

### 专题基准报告直达（每份均含完整模型参数、计算结果、参考解与高清三联图）
1. **[2D/3D 扩展有限元 XFEM 断裂力学与零重划扩展专题 (`plugin-xfem` · `ex23` · 2D/3D 在线交互)](docs/benchmarks/xfem-fracture.md)**
2. **[3D 与瞬态多方法专题 (`ex19`–`ex22` · 四大方法全 3D + 交互 WebGL)](docs/benchmarks/3d-transient-showcase.md)**
3. **[FEM 静力、二阶曲壳、偏置梁、惯性释放与非匹配绑定 (`ex01`–`ex05`)](docs/benchmarks/fem-statics-shells.md)**
4. **[FEM 模态/屈曲/CMS、频响瞬态、Riks 弧长、Mortar 接触/预紧/生死、热-力耦合与 Rust `ElementKernel` (`ex06`–`ex11`)](docs/benchmarks/fem-dynamics-nonlinear.md)**
5. **[FVM 不可压缩流对标 OpenFOAM：Ghia Re=100 方腔、Poiseuille、TVD (`ex12`)](docs/benchmarks/fvm-openfoam.md)**
6. **[FDM 激波与高阶差分对标 Clawpack / PETSc DMDA：Sod WENO5、4阶 Poisson、热传导 CN、Burgers (`ex13`)](docs/benchmarks/fdm-clawpack.md)**
7. **[MLS-MPM 对标 Anura3D / Taichi：Bui (2008) 沙柱坍塌、双盘碰撞、J2 Taylor 杆 (`ex14`)](docs/benchmarks/mpm-anura.md)**
8. **[L2 纯数学最优化 (L-BFGS-B / MMA / SIMP / 无梯度) & L3 工业本构库 (`ex15`–`ex16`)](docs/benchmarks/l2-optim-l3-constitutive.md)**
9. **[GPU / MPI / 多物理耦合 / Python SDK & 7 大差异化场景 (`ex17`–`ex18` + `demos/`)](docs/benchmarks/gpu-mpi-multiphysics.md)**

---

## 三、代表性算例可视化精选（完整 25 张请见上方各专题页或 [交互画廊](docs/benchmarks/index.html)）

### 0A. 2D/3D 压剪摩擦接触 XFEM：防穿透库仑滑移/自锁 & 翼裂纹扩展 (`ex25`)
![Ex25 2D/3D Compressive Wing Crack Contact](docs/benchmarks/figures/25_xfem_wing_crack_contact.png)

### 0B. 3D 显式曲面 XFEM 扩展：增量 $K_{Ic}$ 软化、I+II+III 螺旋扭转 & 半椭圆弯曲前缘 (`ex24`)
![Ex24 3D XFEM Crack Propagation](docs/benchmarks/figures/24_xfem_3d_crack_propagation.png)

### 0B. 2D/3D 扩展有限元 XFEM：零重划 9 步裂纹扩展 & 3D Hex8 穿透裂纹 (`ex23`)
![Ex23 2D/3D XFEM](docs/benchmarks/figures/23_xfem_fracture_propagation.png)

### 1. FEM 非线性屈曲后路径：Crisfield Riks 弧长法 (`ex08`)
![Ex08 Riks](docs/benchmarks/figures/08_fem_riks_arc_length.png)

### 2. FEM 二阶曲壳：CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 (`ex02`)
![Ex02 Curved Shells](docs/benchmarks/figures/02_fem_curved_shells.png)

### 3. FVM 对标 OpenFOAM：Ghia (1982) Re=100 顶盖驱动方腔流 (`ex12`)
![Ex12 FVM Ghia](docs/benchmarks/figures/12_fvm_openfoam_cavity_poiseuille.png)

### 4. FDM 对标 Clawpack：1D Sod 激波管 WENO5-JS & 4阶 Poisson (`ex13`)
![Ex13 FDM Sod](docs/benchmarks/figures/13_fdm_sod_poisson_heat.png)

### 5. MLS-MPM 对标 Anura3D：Bui (2008) 沙柱坍塌 & J2 Taylor 撞击杆 (`ex14`)
![Ex14 MPM Bui](docs/benchmarks/figures/14_mpm_bui_disks_taylor.png)

### 6. L2 纯数学最优化：2D MBB 梁 SIMP 拓扑优化 (Svanberg MMA) (`ex15`)
![Ex15 L2 Optim SIMP](docs/benchmarks/figures/15_l2_optim_simp_mma.png)

### 7. L3 工业本构库：Mooney-Rivlin / Yeoh / Ogden / Prony / Norton-Bailey (`ex16`)
![Ex16 L3 Constitutive](docs/benchmarks/figures/16_l3_constitutive_curves.png)

### 8. 103k-DOF RX 9070 Vulkan GPU (Poly/混合精度) & 3阶段缓存 (`ex17`)
![Ex17 GPU Scaling](docs/benchmarks/figures/17_gpu_mpi_solver_scaling.png)

---

## 四、一键验证与复现命令

```bash
# 1. 5 层架构硬门禁（<0.2s）
python3 scripts/check_arch_invariants.py

# 2. 全量 Rust 测试（443 passed, 0 warnings）
RUSTFLAGS="-D warnings" cargo test --locked --workspace

# 3. Python SDK 回归（83 passed）与 7 大差异化场景
pytest -q crates/l5-apps/py-sdk/tests
python3 demos/run_all.py

# 4. 4 进程持久化 MPI 验证
bash scripts/run_mpi_verify.sh

# 5. 重跑全部 18 个 Example 并重新生成全部三联图、报告与画廊
python3 scripts/generate_benchmark_gallery.py --run-examples
```

> 注：2020 年旧版历史代码已归档至 git tag `legacy-2020` 与分支 `archive/legacy-2020`。
