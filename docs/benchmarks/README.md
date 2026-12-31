# 仿真锈 (Rustulation) — 全量 23 项黄金基准可视化画廊 (Markdown 版)

> 本页专为 **GitHub / Gitee 网页端与本地 Markdown 阅读器** 设计，单页完整展示全部 23 个算例的 **① 模型 ｜ ② 计算结果 ｜ ③ 对标结果** 高清三联图、实测指标与独立 Example 复现命令。
> 返回总览：[README.md](../../README.md) ｜ [交互式 2D/3D WebGL 可视化器](../viz/index.html) ｜ [交互式 HTML 画廊 (index.html)](index.html) ｜ [5 层架构蓝图](../architecture-diagram.png)

### 按专题快速跳转
[1. FEM 静力与壳/梁/约束](fem-statics-shells.md) · [2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) · [3. FVM · OpenFOAM](fvm-openfoam.md) · [4. FDM · Clawpack](fdm-clawpack.md) · [5. MPM · Anura3D](mpm-anura.md) · [6. L2 最优化 & L3 本构](l2-optim-l3-constitutive.md) · [7. GPU / MPI / 多物理](gpu-mpi-multiphysics.md) · [8. 3D & 瞬态四方法专题](3d-transient-showcase.md) · [9. 2D/3D XFEM 断裂力学](xfem-fracture.md)

---

## EX01 · Lamé 厚壁圆筒 & Kirsch 圆孔板 (SOL 101)（FEM 静力与壳/梁/约束 · `Kt 误差 0.164%`）

- **功能点**：L4 FEM 2D/3D 线弹性静力 (`Quad8`) · 精确应力集中与解析解
- **专题详单**：[1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex01_fem_lame_kirsch.rs`](../../crates/benchmarks/examples/ex01_fem_lame_kirsch.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex01_fem_lame_kirsch`

![Lamé 厚壁圆筒 & Kirsch 圆孔板 (SOL 101)](figures/01_fem_lame_kirsch.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Lamé 厚壁圆筒 (a=1, b=2, 内压 p=100, Quad8 平面应变) + Kirsch 1/4 圆孔无限板 (a=1, r_out=12, 远场 σ0=100, 2,562 DOFs)。 |
| **② 计算结果 (Computed)** | Kirsch 孔顶应力集中 Kt=3.00491，孔侧 Kt=-1.00498；Lamé 全径向位移与环向/径向应力平滑无振荡。 |
| **③ 对标结果 (Reference)** | Kirsch 精确解 Kt=3.0 / -1.0 (相对误差 0.164%)；Lamé 精确解最大相对误差 u_r=0.001% / σ_r=0.716% / σ_θ=0.203%。 |

---

## EX02 · CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 简支板（FEM 静力与壳/梁/约束 · `筒壳误差 0.293%`）

- **功能点**：L4 FEM 二阶曲壳 (`CQUAD8`/`CTRIA6` · Abaqus `S8R`/`STRI65`) + MITC6 抗剪锁
- **专题详单**：[1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex02_fem_curved_shells.rs`](../../crates/benchmarks/examples/ex02_fem_curved_shells.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex02_fem_curved_shells`

![CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 简支板](figures/02_fem_curved_shells.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Scordelis-Lo 1/4 筒壳屋顶 (R=25, L/2=25, φ=40°, 8×8 CQUAD8, 1,350 DOFs, 自重) + 10×10 均布载简支方板 (8×8×2 CTRIA6 MITC6)。 |
| **② 计算结果 (Computed)** | 筒壳自由边中点竖向挠度 w=0.301513；CTRIA6 板中心挠度 w=2.1355。 |
| **③ 对标结果 (Reference)** | MacNeal-Harder / NAFEMS 基准 w_ref=0.3024 (误差 0.293%)；Navier 级数解析解 2.1124 (误差 1.092%)。 |

---

## EX03 · CBEAM / PBEAM 非零中性轴/剪心偏置悬臂梁（FEM 静力与壳/梁/约束 · `解析误差 4.6e-12`）

- **功能点**：L4 FEM 1D 梁偏置刚臂变换 (`PBEAM` N1/N2≠0) + BDF 往返导入导出
- **专题详单**：[1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex03_fem_offset_beam.rs`](../../crates/benchmarks/examples/ex03_fem_offset_beam.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex03_fem_offset_beam`

![CBEAM / PBEAM 非零中性轴/剪心偏置悬臂梁](figures/03_fem_offset_beam.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | L=4m 20单元悬臂梁，中性轴偏置 N1=+0.15m / N2=-0.10m，端部施加三维偏心荷载 Fx=10kN, Fy=2kN, Fz=-1.5kN。 |
| **② 计算结果 (Computed)** | 完整捕捉轴力经刚臂偏置激发的附加弯矩 Mz=-Fx·N1=-1500 N·m、My=1000 N·m 及偏心扭矩，与忽略偏置解显著分离。 |
| **③ 对标结果 (Reference)** | 精确欧拉-伯努利偏置梁解析解：位移误差 u=2.93e-12 / v=4.15e-12，弯矩误差 4.63e-12。 |

---

## EX04 · SUPORT / SUPORT1 自由体惯性释放 (Inertia Relief)（FEM 静力与壳/梁/约束 · `弯矩误差 1.6e-13`）

- **功能点**：L4 FEM/Control 无约束飞行器/自由体静力求解 (`SUPORT` 自动惯性平衡)
- **专题详单**：[1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex04_fem_inertia_relief.rs`](../../crates/benchmarks/examples/ex04_fem_inertia_relief.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex04_fem_inertia_relief`

![SUPORT / SUPORT1 自由体惯性释放 (Inertia Relief)](figures/04_fem_inertia_relief.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | L=10m 自由-自由均质梁（零真实支座），分别施加跨中集中力 F=100N（工况1）与端部集中力 F=100N（工况2），经 `control::run_sol101` 自动触发惯性释放。 |
| **② 计算结果 (Computed)** | 自动求解刚体平动/转动加速度并构建自平衡载荷 f_eq=f-MRa，SUPORT 虚拟支反力 2.54e-11 (数值为零)。 |
| **③ 对标结果 (Reference)** | 自由梁惯性释放解析解：工况1 挠度相对误差 7.08e-14，弯矩相对误差 1.58e-13。 |

---

## EX05 · 异构非匹配网格 *TIE (Wohlmuth 对偶 Mortar) & *COUPLING（FEM 静力与壳/梁/约束 · `片试验误差 3.4e-15`）

- **功能点**：L4 FEM/Deck 非匹配网格绑定 (`*TIE` + `KdTree3D`) & 运动/分布耦合 (`*COUPLING`)
- **专题详单**：[1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex05_fem_tie_coupling.rs`](../../crates/benchmarks/examples/ex05_fem_tie_coupling.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex05_fem_tie_coupling`

![异构非匹配网格 *TIE (Wohlmuth 对偶 Mortar) & *COUPLING](figures/05_fem_tie_coupling.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D Quad4 (2×2 粗网格绑定 3×3 细网格) 及 3D Hex8 异构块体单轴拉伸片试验 (σ=100 MPa) + Abaqus `*COUPLING` (Kinematic RBE2 / Distributing RBE3)。 |
| **② 计算结果 (Computed)** | 经 `control::run_sol101` 自动展开对偶 Mortar MPC，跨非匹配界面应力完全均匀、零界面波动。 |
| **③ 对标结果 (Reference)** | 常应力片试验精确解 σ=100.0：2D 应力误差 3.41e-15，3D 误差 2.98e-15；`*COUPLING` 误差 1.73e-16。 |

---

## EX06 · SOL 103 模态、SOL 105 欧拉屈曲 & Craig-Bampton CMS 超单元（FEM 动力学、非线性与扩展 · `DOF -94.0% / 误差 0.10%`）

- **功能点**：L4 FEM 模态/屈曲特征值求解 + Craig-Bampton 模态综合减缩 (`cms.rs`)
- **专题详单**：[2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs`](../../crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex06_fem_modal_buckling_cms`

![SOL 103 模态、SOL 105 欧拉屈曲 & Craig-Bampton CMS 超单元](figures/06_fem_modal_buckling_cms.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 3D 悬臂梁 (648 DOFs) 划分为 27 边界 DOF + 12 阶固定界面模态 → 减缩至 39 DOFs (-93.98%)；另含固定-自由 / 简支压杆 SOL 105 线性屈曲。 |
| **② 计算结果 (Computed)** | 39 DOF CMS 超单元精确复现前 5 阶固有频率及静力尖端挠度 (静力误差 3.06e-12)；SOL 105 准确给出欧拉临界屈曲荷载。 |
| **③ 对标结果 (Reference)** | 对比 648 DOF 全模型 SOL 103，前 5 阶频率最大相对误差 0.1004% (<0.2%)；欧拉临界载荷误差 0.0002%。 |

---

## EX07 · SOL 108/111 频响分析 (FRF) & SOL 109/112 瞬态动力学（FEM 动力学、非线性与扩展 · `FRF 误差 3.0e-16`）

- **功能点**：L4 FEM/Control 统一白盒频响与瞬态工作流（直接法 vs 模态叠加法交叉验证）
- **专题详单**：[2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs`](../../crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex07_fem_dynamics_frf_transient`

![SOL 108/111 频响分析 (FRF) & SOL 109/112 瞬态动力学](figures/07_fem_dynamics_frf_transient.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 阻尼单自由度振子 (fn=10.07 Hz) 扫频与阶跃激励 + 多自由度悬臂梁 SOL 108/111 与 SOL 109/112 交叉验证。 |
| **② 计算结果 (Computed)** | MDOF 梁 SOL 108 vs 111 差值 1.26e-13；SOL 109 vs 112 瞬态差值 2.44e-14。 |
| **③ 对标结果 (Reference)** | SDOF 频响解析误差 3.00e-16；Newmark 瞬态时间步加密实测收敛阶 1.999 (理论 2.00)。 |

---

## EX08 · Crisfield Riks 弧长法 (Von Mises 浅桁架跳跃失稳)（FEM 动力学、非线性与扩展 · `全路径误差 2.7e-11`）

- **功能点**：L4 FEM 球面/柱面弧长延续求解器 (`arc_length.rs` · 越过屈曲极值点)
- **专题详单**：[2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex08_fem_riks_arc_length.rs`](../../crates/benchmarks/examples/ex08_fem_riks_arc_length.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex08_fem_riks_arc_length`

![Crisfield Riks 弧长法 (Von Mises 浅桁架跳跃失稳)](figures/08_fem_riks_arc_length.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Von Mises 浅双杆大变形桁架 (跨度 L=20, 矢高 H=1.0, Total Lagrangian Line2 杆单元)，顶点向下加载。 |
| **② 计算结果 (Computed)** | 29 步弧长延续自动跨越上极值点 (λ_peak=0.9961)、不稳定软化段与下极值点进入第二稳定平衡支。 |
| **③ 对标结果 (Reference)** | 完整非线性精确载荷-位移曲线 P(δ)：全路径最大相对误差 2.72e-11，最大残差 9.68e-12。 |

---

## EX09 · 面-面 Mortar 接触、螺栓预紧 & 生死单元 (*MODEL CHANGE)（FEM 动力学、非线性与扩展 · `Mortar 误差 2.3e-14`）

- **功能点**：L4 FEM 对偶 Mortar 接触 (PDAS/AL/Coulomb) + `*PRE-TENSION` + `*MODEL CHANGE`
- **专题详单**：[2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs`](../../crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex09_fem_mortar_pretension_birthdeath`

![面-面 Mortar 接触、螺栓预紧 & 生死单元 (*MODEL CHANGE)](figures/09_fem_mortar_pretension_birthdeath.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 3D 非匹配 Hex8 (2×2 vs 3×3) 接触片 + 2D Coulomb 黏着接触 + 10kN 螺栓预紧/锁紧两步分析 + 并联双杆 3 阶段移除/无应力复活。 |
| **② 计算结果 (Computed)** | Mortar 接触穿透 2.46e-16；螺栓预紧力 10000.0 N 精准锁定；杆 B 无应力复活比 5.00e-10。 |
| **③ 对标结果 (Reference)** | Mortar 压力误差 2.34e-14；Coulomb 切向误差 6.32e-16；生死单元阶段3分载误差 1.67e-09。 |

---

## EX10 · SOL 153 稳态热传导、SOL 159 瞬态冷却 & 热-力耦合（FEM 动力学、非线性与扩展 · `热应力误差 1.2e-16`）

- **功能点**：L4 FEM/Deck 热分析 (`MAT4`/`CONV`/`TEMP`) + 瞬态 CN/BE + 热膨胀耦合
- **专题详单**：[2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex10_fem_thermal_coupled.rs`](../../crates/benchmarks/examples/ex10_fem_thermal_coupled.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex10_fem_thermal_coupled`

![SOL 153 稳态热传导、SOL 159 瞬态冷却 & 热-力耦合](figures/10_fem_thermal_coupled.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Robin 对流边界散热片 (T_base=100°C, T∞=20°C) + 瞬态对流冷却 + 两端固定约束钢杆 5 级温升热-力耦合。 |
| **② 计算结果 (Computed)** | 稳态温度场沿散热片指数衰减，瞬态 Crank-Nicolson 与 Backward Euler 平滑收敛，耦合结构热压应力精确线性响应。 |
| **③ 对标结果 (Reference)** | 双曲余弦解析温度误差 0.233%；瞬态冷却 CN/BE 误差 0.0677% / 0.0375%；热应力 σ=-EαΔT 误差 1.18e-16。 |

---

## EX11 · 外部 Rust ElementKernel + ElementRegistry 自定义非线性单元（FEM 动力学、非线性与扩展 · `解析根误差 3.6e-14`）

- **功能点**：L4 FEM 开放 Rust 单元核 trait，零修改框架内核注册自定义线性/非线性单元
- **专题详单**：[2. FEM 动力/非线性/热/插件](fem-dynamics-nonlinear.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex11_custom_element_kernel.rs`](../../crates/benchmarks/examples/ex11_custom_element_kernel.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex11_custom_element_kernel`

![外部 Rust ElementKernel + ElementRegistry 自定义非线性单元](figures/11_custom_element_kernel.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 外部 crate 实现 `ElementKernel`（三次强化非线性杆 F=k0·u+β·u³，切线刚度硬化至初始 5×），注册进 `ElementRegistry` 接入 `FullNewtonSolver`。 |
| **② 计算结果 (Computed)** | 20 级载荷步每步均在 3–4 次 Newton 迭代内二次收敛，力平衡残差 ≤ 7.8e-14。 |
| **③ 对标结果 (Reference)** | 线性段误差 1.16e-16；全 20 步非线性位移对标精确 Cardano 解析根最大误差 3.61e-14。 |

---

## EX12 · Ghia Re=100 顶盖驱动方腔流、Poiseuille、TVD & OpenFOAM 字典（FVM 对标 OpenFOAM · `Ghia u L2=0.35%`）

- **功能点**：L4 `plugin-fvm`（零 FEM 依赖）：SIMPLE/PISO + Rhie-Chow + TVD + OpenFOAM `0/constant/system`
- **专题详单**：[3. FVM · OpenFOAM](fvm-openfoam.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs`](../../crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex12_fvm_openfoam_cavity_poiseuille`

![Ghia Re=100 顶盖驱动方腔流、Poiseuille、TVD & OpenFOAM 字典](figures/12_fvm_openfoam_cavity_poiseuille.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D 方腔流 (32×32, Re=100, SIMPLE+Rhie-Chow) + 2D Poiseuille 槽道 (32×24) + 1D 阶跃对流 TVD (Upwind/Minmod/VanLeer) + OpenFOAM 目录算例。 |
| **② 计算结果 (Computed)** | 方腔形成清晰主涡与双下角涡，连续性残差 5.27e-11，零压力棋盘格；TVD 过冲 4.4e-16。 |
| **③ 对标结果 (Reference)** | Ghia, Ghia & Shin (1982) 17点表：u(0.5,y) L2=0.345%，v(x,0.5) L2=3.035%；Poiseuille 解析速度误差 0.237%。 |

---

## EX13 · 1D Sod 激波管 (WENO5-JS+HLL) & 4阶 Poisson & 2D 热传导 CN & Burgers（FDM 对标 Clawpack / PETSc DMDA · `Sod 0.50% / 4阶 3.90`）

- **功能点**：L4 独立 `plugin-fdm`（零 FEM/FVM/MPM 依赖）：WENO5-JS + SSPRK3 + 2/4 阶 Stencil + 隐式求解
- **专题详单**：[4. FDM · Clawpack](fdm-clawpack.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs`](../../crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex13_fdm_sod_poisson_heat`

![1D Sod 激波管 (WENO5-JS+HLL) & 4阶 Poisson & 2D 热传导 CN & Burgers](figures/13_fdm_sod_poisson_heat.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 1D 可压缩 Euler Sod 激波管 (γ=1.4, N=200, t=0.2) + 2D Poisson (15/31/63 网格 2/4阶) + 2D 瞬态热传导 Crank-Nicolson + 1D 粘性 Burgers。 |
| **② 计算结果 (Computed)** | 激波、接触间断与膨胀波无振荡捕捉；4阶 Poisson 在 63×63 网格达 1.61e-7 精度（比 2阶高 3 个数量级）。 |
| **③ 对标结果 (Reference)** | 精确黎曼解相对 L1 密度误差 0.496%；Poisson 实测收敛阶 3.90 (理论 4.0) vs 2.00；Burgers L2=8.65e-05。 |

---

## EX14 · Bui (2008) 颗粒柱坍塌、双弹性圆盘碰撞 & J2 Taylor 撞击杆（MPM 对标 Anura3D / Taichi · `Bui L∞/L0=2.16`）

- **功能点**：L4 `plugin-mpm`（零 FEM/FVM/FDM 依赖）：Hu-2018 MLS-MPM + Drucker-Prager / J2 / Neo-Hookean + Coulomb 摩擦
- **专题详单**：[5. MPM · Anura3D](mpm-anura.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs`](../../crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex14_mpm_bui_disks_taylor`

![Bui (2008) 颗粒柱坍塌、双弹性圆盘碰撞 & J2 Taylor 撞击杆](figures/14_mpm_bui_disks_taylor.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Bui (2008) 无黏聚干沙柱 (φ=19.8°, 2,048 粒子, t=0.65s) + 双 Neo-Hookean 圆盘对撞 (6,456 粒子) + 2D J2 弹塑性 Taylor 杆高速撞击 (v0=227 m/s)。 |
| **② 计算结果 (Computed)** | 沙柱滑移剪切带清晰、终态动能衰减至峰值 0.0003%；Taylor 杆显著敦粗 (Wf/W0=3.65) 且能量零上跳。 |
| **③ 对标结果 (Reference)** | Bui (2008) 实验区间 L∞/L0∈[2.0, 2.9]，实测 2.159 (质量误差 0.0)；双盘动量守恒误差 2.27e-13。 |

---

## EX15 · MBB 梁 SIMP 拓扑优化 (MMA) & Svanberg 5杆 & 100D L-BFGS-B & 无梯度优化（L2 最优化 & L3 工业本构 · `柔度 -74.7%`）

- **功能点**：L2 `plugin-solvers::optim`（零物理零网格）：L-BFGS-B + Svanberg MMA + Nelder-Mead + Powell
- **专题详单**：[6. L2 最优化 & L3 本构](l2-optim-l3-constitutive.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs`](../../crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex15_l2_optim_simp_mma`

![MBB 梁 SIMP 拓扑优化 (MMA) & Svanberg 5杆 & 100D L-BFGS-B & 无梯度优化](figures/15_l2_optim_simp_mma.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D MBB 梁 30×10 Quad4 设计域 (体积约束 V≤0.5, 惩罚 p=3) + Svanberg 1987 5杆梁 + 100D Extended Rosenbrock + 4参 Lamé 盒约束黑盒反演。 |
| **② 计算结果 (Computed)** | SIMP 57 步长出清晰桁架传力路径，柔度 984.6→248.7 (-74.7%)，体积分数 0.500000。 |
| **③ 对标结果 (Reference)** | Svanberg (1987) 解析最优目标 1.339956 (误差 6.27e-11)；100D Rosenbrock f=1.29e-22；NM/Powell 精确反演 E=210 GPa。 |

---

## EX16 · L3 本构库：Mooney-Rivlin / Yeoh / Ogden / Prony 粘弹 / Norton-Bailey 蠕变（L2 最优化 & L3 工业本构 · `解析误差 1e-15`）

- **功能点**：L3 `continuum` + `plugin-materials`（零网格零 `fem-ir`）+ C-ABI 动态库 UMAT 热插拔
- **专题详单**：[6. L2 最优化 & L3 本构](l2-optim-l3-constitutive.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex16_l3_constitutive_curves.rs`](../../crates/benchmarks/examples/ex16_l3_constitutive_curves.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex16_l3_constitutive_curves`

![L3 本构库：Mooney-Rivlin / Yeoh / Ogden / Prony 粘弹 / Norton-Bailey 蠕变](figures/16_l3_constitutive_curves.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 单轴/等双轴/纯剪大变形 (λ∈[0.7, 2.0]) + 4 分支 Prony 阶跃松弛 (4 数量级时间跨度) + 时间/应变硬化 Norton-Bailey 恒应力蠕变。 |
| **② 计算结果 (Computed)** | 所有模型含 Ogden 重特征值 L'Hôpital 极限均零 NaN/Inf，完整输出 Cauchy/PK2 应力与 36 分量一致算法切线。 |
| **③ 对标结果 (Reference)** | 超弹闭式解析误差 ≤2.2e-15；Prony G(t) 误差 3.73e-16；蠕变误差 3.89e-13；5 模型 FD 切线误差均 ≤1.9e-8。 |

---

## EX17 · 103k-DOF RX 9070 Vulkan GPU (Poly/混合精度) & 3阶段缓存 & solver.auto（GPU / MPI / 多物理 / AI 控制面 · `GPU 9.4x / 复用 8.2x`）

- **功能点**：L2 求解器矩阵：Vulkan FP64/FP32 混合精度 + Chebyshev 预条件 + 3阶段 Arc 缓存 + 自适应选型 + 持久化 MPI
- **专题详单**：[7. GPU / MPI / 多物理](gpu-mpi-multiphysics.md) ｜ **独立 Example**：[`crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs`](../../crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex17_gpu_mpi_solver_scaling`

![103k-DOF RX 9070 Vulkan GPU (Poly/混合精度) & 3阶段缓存 & solver.auto](figures/17_gpu_mpi_solver_scaling.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 103,823 DOF (47³) 3D 稀疏 SPD 矩阵 + 20 工况 6,400 DOF 多右端项复用 + 4 类病态/欺骗性矩阵 `solver.auto` 路由（另配 `scripts/run_mpi_verify.sh` 4 进程 MPI）。 |
| **② 计算结果 (Computed)** | RX 9070 Poly(d=3) 16.8ms (9.4x); Mixed res=1.06e-13；3阶段复用 20 工况 71.9→8.7ms (8.23x)。 |
| **③ 对标结果 (Reference)** | 全解误差 ≤7.7e-15，3阶段复用与全量重分解差值 0.0；`solver.auto` 准确识别欺骗性不定矩阵并自动回退 `faer_lu`。 |

---

## EX18 · Python SDK 全链路：FVM×FEM 耦合 + rl.geo 圈选积分 + rl.optim/mpm/fdm + 自 Profile（GPU / MPI / 多物理 / AI 控制面 · `耦合 0.93% / 积分 0.0`）

- **功能点**：L5 PyTorch 风格 `rl.{F,fem,fvm,fdm,mpm,optim,geo,profile}` + MCP 只读自愈 (`demos/showcase_01..07`)
- **专题详单**：[7. GPU / MPI / 多物理](gpu-mpi-multiphysics.md) ｜ **独立 Example**：[`examples/python/ex18_multimethod_geo_mcp.py`](../../examples/python/ex18_multimethod_geo_mcp.py)
- **复现命令**：`/home/lurker/miniconda3/bin/python3 examples/python/ex18_multimethod_geo_mcp.py`

![Python SDK 全链路：FVM×FEM 耦合 + rl.geo 圈选积分 + rl.optim/mpm/fdm + 自 Profile](figures/18_multiphysics_geo_mcp_profiler.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 非匹配 FVM(24×6) 传热场经 L2 `KdTree3D` 零文件映射至 FEM(16×4) 热膨胀 + `rl.geo` 逻辑组合几何圈选积分 + `rl.optim/mpm/fdm` + `rl.profile()`。 |
| **② 计算结果 (Computed)** | 同进程零文件 FVM→FEM 右端位移 0.003091 m；`rl.geo` FVM/FEM 子域积分均精确为 2.000000。 |
| **③ 对标结果 (Reference)** | 热膨胀解析解 0.003120 m (误差 0.925%)；`rl.geo` 积分误差 0.0；默认关闭自 Profile 捕获 4 段 Rust 热点。 |

---

## EX19 · 3D Hex8 悬臂梁瞬态动力学 (SOL 109/112)、3D 模态 (SOL 103) & 3D 瞬态热冷却 (SOL 159)

- **专题详单**：[8. 3D & 瞬态四方法专题](3d-transient-showcase.md) ｜ **交互 3D WebGL**：[3D 瞬态振动](../viz/index.html?case=fem_3d_transient_beam) · [3D 模态](../viz/index.html?case=fem_3d_modal_cantilever) · [3D 热冷却](../viz/index.html?case=fem_3d_thermal_cooling)
- **复现命令**：`cargo run --release -p benchmarks --example ex19_fem_3d_solid_transient_modal`

![Ex19 3D FEM Transient & Modal](figures/19_fem_3d_transient_modal.png)

---

## EX20 · 3D 顶盖驱动立方腔 (12³ SIMPLE+Rhie-Chow)、3D Poiseuille & 瞬态 PISO 启动

- **专题详单**：[8. 3D & 瞬态四方法专题](3d-transient-showcase.md) ｜ **交互 3D WebGL**：[3D 立方腔 + 矢量场](../viz/index.html?case=fvm_3d_cubic_cavity)
- **复现命令**：`cargo run --release -p benchmarks --example ex20_fvm_3d_cavity_pipe`

![Ex20 3D FVM Cavity & PISO](figures/20_fvm_3d_cavity_piso.png)

---

## EX21 · 3D FDM 瞬态热扩散 (StructuredGrid3D Crank-Nicolson 25帧) & 3D Poisson 收敛

- **专题详单**：[8. 3D & 瞬态四方法专题](3d-transient-showcase.md) ｜ **交互 3D WebGL**：[3D 正交切片瞬态热扩散](../viz/index.html?case=fdm_3d_transient_heat)
- **复现命令**：`cargo run --release -p benchmarks --example ex21_fdm_3d_heat_poisson`

![Ex21 3D FDM Heat & Poisson](figures/21_fdm_3d_heat_poisson.png)

---

## EX22 · 原生 3D MLS-MPM：3D 圆柱沙柱坍塌、3D J2 Taylor 撞击杆 & 3D 弹性双球对撞

- **专题详单**：[8. 3D & 瞬态四方法专题](3d-transient-showcase.md) ｜ **交互 3D WebGL**：[3D 沙柱坍塌](../viz/index.html?case=mpm_3d_granular_collapse) · [3D Taylor 撞击](../viz/index.html?case=mpm_3d_taylor_anvil)
- **复现命令**：`cargo run --release -p benchmarks --example ex22_mpm_3d_spheres_collapse`

![Ex22 3D MLS-MPM](figures/22_mpm_3d_collapse_taylor.png)

---

## EX23 · 2D/3D 扩展有限元 XFEM (`plugin-xfem`)：非协调裂纹、9 步零重划动态扩展 & 3D Hex8 穿透裂纹体

- **专题详单**：[9. 2D/3D XFEM 断裂力学](xfem-fracture.md) ｜ **交互 WebGL**：[3D Hex8 穿透裂纹](../viz/index.html?case=xfem_3d_edge_crack) · [2D 9步零重划扩展动画](../viz/index.html?case=xfem_2d_crack_propagation) · [2D SENT 基准](../viz/index.html?case=xfem_2d_sent_crack)
- **复现命令**：`cargo run --release -p benchmarks --example ex23_xfem_fracture_propagation`

![Ex23 2D/3D XFEM Fracture & Propagation](figures/23_xfem_fracture_propagation.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D 固定 Quad4 非协调 SENT (`a/W=0.2..0.5`) + 45° Griffith 中心裂纹 + 初始 35° 斜裂纹 9 步零重划扩展 + 3D `Hex8` 穿透边裂纹实体块 (`6,885 DOFs`)。 |
| **② 计算结果 (Computed)** | 3D 前缘均值 $K_I=1.5969\,\text{MPa}\sqrt{\text{m}}$（COD $z$-对称 `7.35e-6`）；9 步扩展尖端角 `+35.0° → +0.01°`、$|K_{II}/K_I|: 0.394 \to 0.0004$。 |
| **③ 对标结果 (Reference)** | Tada 2D 误差 **1.05%–1.60%**，3D 误差 **0.62%**；Erdogan–Sih 45° 弯折角 `-52.79°` vs `-53.13°`（误差 **0.34°**）。 |

---

## EX24 · 3D 显式曲面 XFEM 裂纹扩展：增量加载 $K_{Ic}$ 软化、I+II+III 螺旋扭转 & 半椭圆弯曲前缘

- **专题详单**：[9. 2D/3D XFEM 断裂力学](xfem-fracture.md) ｜ **3D 交互 WebGL**：[3D 增量起裂软化](../viz/index.html?case=xfem_3d_incremental_kic) · [3D 非平面扭转](../viz/index.html?case=xfem_3d_twisting_mixed_mode) · [3D 半椭圆弯曲前缘](../viz/index.html?case=xfem_3d_semi_elliptical_growth)
- **复现命令**：`cargo run --release -p benchmarks --example ex24_xfem_3d_crack_propagation`

![Ex24 3D XFEM Crack Propagation](figures/24_xfem_3d_crack_propagation.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 全 3D 显式三角裂纹面 + 固定 `Hex8` 背景网格零重划：3D 增量加载 $K_{Ic}=1.50\text{ MPa}\sqrt{\text{m}}$ 斜穿透裂纹 + 3D I+II+III 拉伸/反平面剪切扭转 + 3D 半椭圆表面裂纹（`a0=0.24, c0=0.40`）与 Sneddon 内部币形裂纹。 |
| **② 计算结果 (Computed)** | 3D 增量加载前 4 帧弹性蓄力至 `675.0 kN`，达 $K_{Ic}$ 起裂后软化回落至 `294.8 kN`（$-56.3\%$）；3D I+III 产生 `0.316 m` 非平面螺旋扭转且 $K_{III}$ 自动弛豫；半椭圆面积增长 `5.37×` 自然趋圆。 |
| **③ 对标结果 (Reference)** | 3D 内部币形裂纹对标 Sneddon 解析解误差 **5.92%**；半椭圆最深点对标 Newman–Raju 误差 **0.7%**（表面 **1.9%**）；全扩展步严格满足 $K_{\text{eq}} \equiv K_{Ic}$。 |

---

[↑ 返回画廊顶部](#仿真锈-rustulation--全量-23-项黄金基准可视化画廊-markdown-版) ｜ [返回项目 README](../../README.md)
