# FEM 动力学、非线性接触、热-力耦合与自定义单元核基准报告

> 覆盖 `ex06`–`ex11`：对标 Nastran SOL 103/105/108/109/111/112/153/159、Craig-Bampton CMS、Abaqus Riks/Mortar/预紧/生死单元与开放 Rust `ElementKernel`。
> 导航：[← 上一专题：1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：3. FVM · OpenFOAM →](fvm-openfoam.md)

---

## EX06 · SOL 103 模态、SOL 105 欧拉屈曲 & Craig-Bampton CMS 超单元

- **覆盖功能点**：L4 FEM 模态/屈曲特征值求解 + Craig-Bampton 模态综合减缩 (`cms.rs`)
- **独立可运行 Example**：[`crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs`](../../crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex06_fem_modal_buckling_cms`

![SOL 103 模态、SOL 105 欧拉屈曲 & Craig-Bampton CMS 超单元](figures/06_fem_modal_buckling_cms.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 3D 悬臂梁 (648 DOFs) 划分为 27 边界 DOF + 12 阶固定界面模态 → 减缩至 39 DOFs (-93.98%)；另含固定-自由 / 简支压杆 SOL 105 线性屈曲。 |
| **② 计算结果 (Computed)** | 39 DOF CMS 超单元精确复现前 5 阶固有频率及静力尖端挠度 (静力误差 3.06e-12)；SOL 105 准确给出欧拉临界屈曲荷载。 |
| **③ 对标结果 (Reference)** | 对比 648 DOF 全模型 SOL 103，前 5 阶频率最大相对误差 0.1004% (<0.2%)；欧拉临界载荷误差 0.0002%。 |

---

## EX07 · SOL 108/111 频响分析 (FRF) & SOL 109/112 瞬态动力学

- **覆盖功能点**：L4 FEM/Control 统一白盒频响与瞬态工作流（直接法 vs 模态叠加法交叉验证）
- **独立可运行 Example**：[`crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs`](../../crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex07_fem_dynamics_frf_transient`

![SOL 108/111 频响分析 (FRF) & SOL 109/112 瞬态动力学](figures/07_fem_dynamics_frf_transient.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 阻尼单自由度振子 (fn=10.07 Hz) 扫频与阶跃激励 + 多自由度悬臂梁 SOL 108/111 与 SOL 109/112 交叉验证。 |
| **② 计算结果 (Computed)** | MDOF 梁 SOL 108 vs 111 差值 1.26e-13；SOL 109 vs 112 瞬态差值 2.44e-14。 |
| **③ 对标结果 (Reference)** | SDOF 频响解析误差 3.00e-16；Newmark 瞬态时间步加密实测收敛阶 1.999 (理论 2.00)。 |

---

## EX08 · Crisfield Riks 弧长法 (Von Mises 浅桁架跳跃失稳)

- **覆盖功能点**：L4 FEM 球面/柱面弧长延续求解器 (`arc_length.rs` · 越过屈曲极值点)
- **独立可运行 Example**：[`crates/benchmarks/examples/ex08_fem_riks_arc_length.rs`](../../crates/benchmarks/examples/ex08_fem_riks_arc_length.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex08_fem_riks_arc_length`

![Crisfield Riks 弧长法 (Von Mises 浅桁架跳跃失稳)](figures/08_fem_riks_arc_length.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Von Mises 浅双杆大变形桁架 (跨度 L=20, 矢高 H=1.0, Total Lagrangian Line2 杆单元)，顶点向下加载。 |
| **② 计算结果 (Computed)** | 29 步弧长延续自动跨越上极值点 (λ_peak=0.9961)、不稳定软化段与下极值点进入第二稳定平衡支。 |
| **③ 对标结果 (Reference)** | 完整非线性精确载荷-位移曲线 P(δ)：全路径最大相对误差 2.72e-11，最大残差 9.68e-12。 |

---

## EX09 · 面-面 Mortar 接触、螺栓预紧 & 生死单元 (*MODEL CHANGE)

- **覆盖功能点**：L4 FEM 对偶 Mortar 接触 (PDAS/AL/Coulomb) + `*PRE-TENSION` + `*MODEL CHANGE`
- **独立可运行 Example**：[`crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs`](../../crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex09_fem_mortar_pretension_birthdeath`

![面-面 Mortar 接触、螺栓预紧 & 生死单元 (*MODEL CHANGE)](figures/09_fem_mortar_pretension_birthdeath.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 3D 非匹配 Hex8 (2×2 vs 3×3) 接触片 + 2D Coulomb 黏着接触 + 10kN 螺栓预紧/锁紧两步分析 + 并联双杆 3 阶段移除/无应力复活。 |
| **② 计算结果 (Computed)** | Mortar 接触穿透 2.46e-16；螺栓预紧力 10000.0 N 精准锁定；杆 B 无应力复活比 5.00e-10。 |
| **③ 对标结果 (Reference)** | Mortar 压力误差 2.34e-14；Coulomb 切向误差 6.32e-16；生死单元阶段3分载误差 1.67e-09。 |

---

## EX10 · SOL 153 稳态热传导、SOL 159 瞬态冷却 & 热-力耦合

- **覆盖功能点**：L4 FEM/Deck 热分析 (`MAT4`/`CONV`/`TEMP`) + 瞬态 CN/BE + 热膨胀耦合
- **独立可运行 Example**：[`crates/benchmarks/examples/ex10_fem_thermal_coupled.rs`](../../crates/benchmarks/examples/ex10_fem_thermal_coupled.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex10_fem_thermal_coupled`

![SOL 153 稳态热传导、SOL 159 瞬态冷却 & 热-力耦合](figures/10_fem_thermal_coupled.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Robin 对流边界散热片 (T_base=100°C, T∞=20°C) + 瞬态对流冷却 + 两端固定约束钢杆 5 级温升热-力耦合。 |
| **② 计算结果 (Computed)** | 稳态温度场沿散热片指数衰减，瞬态 Crank-Nicolson 与 Backward Euler 平滑收敛，耦合结构热压应力精确线性响应。 |
| **③ 对标结果 (Reference)** | 双曲余弦解析温度误差 0.233%；瞬态冷却 CN/BE 误差 0.0677% / 0.0375%；热应力 σ=-EαΔT 误差 1.18e-16。 |

---

## EX11 · 外部 Rust ElementKernel + ElementRegistry 自定义非线性单元

- **覆盖功能点**：L4 FEM 开放 Rust 单元核 trait，零修改框架内核注册自定义线性/非线性单元
- **独立可运行 Example**：[`crates/benchmarks/examples/ex11_custom_element_kernel.rs`](../../crates/benchmarks/examples/ex11_custom_element_kernel.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex11_custom_element_kernel`

![外部 Rust ElementKernel + ElementRegistry 自定义非线性单元](figures/11_custom_element_kernel.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 外部 crate 实现 `ElementKernel`（三次强化非线性杆 F=k0·u+β·u³，切线刚度硬化至初始 5×），注册进 `ElementRegistry` 接入 `FullNewtonSolver`。 |
| **② 计算结果 (Computed)** | 20 级载荷步每步均在 3–4 次 Newton 迭代内二次收敛，力平衡残差 ≤ 7.8e-14。 |
| **③ 对标结果 (Reference)** | 线性段误差 1.16e-16；全 20 步非线性位移对标精确 Cardano 解析根最大误差 3.61e-14。 |

---

---

**继续浏览**：[← 上一专题：1. FEM 静力与壳/梁/约束](fem-statics-shells.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：3. FVM · OpenFOAM →](fvm-openfoam.md)
