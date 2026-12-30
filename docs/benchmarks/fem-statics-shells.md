# FEM 静力、曲壳、偏置梁、惯性释放与绑定基准报告

> 覆盖 `ex01`–`ex05`：对标 Nastran SOL 101 / Abaqus `*TIE`/`*COUPLING` / NAFEMS 经典静力与曲壳考题。
> 导航：← 已是第一专题 ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：2. FEM 动力/非线性/热/插件 →](fem-dynamics-nonlinear.md)

---

## EX01 · Lamé 厚壁圆筒 & Kirsch 圆孔板 (SOL 101)

- **覆盖功能点**：L4 FEM 2D/3D 线弹性静力 (`Quad8`) · 精确应力集中与解析解
- **独立可运行 Example**：[`crates/benchmarks/examples/ex01_fem_lame_kirsch.rs`](../../crates/benchmarks/examples/ex01_fem_lame_kirsch.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex01_fem_lame_kirsch`

![Lamé 厚壁圆筒 & Kirsch 圆孔板 (SOL 101)](figures/01_fem_lame_kirsch.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Lamé 厚壁圆筒 (a=1, b=2, 内压 p=100, Quad8 平面应变) + Kirsch 1/4 圆孔无限板 (a=1, r_out=12, 远场 σ0=100, 2,562 DOFs)。 |
| **② 计算结果 (Computed)** | Kirsch 孔顶应力集中 Kt=3.00491，孔侧 Kt=-1.00498；Lamé 全径向位移与环向/径向应力平滑无振荡。 |
| **③ 对标结果 (Reference)** | Kirsch 精确解 Kt=3.0 / -1.0 (相对误差 0.164%)；Lamé 精确解最大相对误差 u_r=0.001% / σ_r=0.716% / σ_θ=0.203%。 |

---

## EX02 · CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 简支板

- **覆盖功能点**：L4 FEM 二阶曲壳 (`CQUAD8`/`CTRIA6` · Abaqus `S8R`/`STRI65`) + MITC6 抗剪锁
- **独立可运行 Example**：[`crates/benchmarks/examples/ex02_fem_curved_shells.rs`](../../crates/benchmarks/examples/ex02_fem_curved_shells.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex02_fem_curved_shells`

![CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 简支板](figures/02_fem_curved_shells.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Scordelis-Lo 1/4 筒壳屋顶 (R=25, L/2=25, φ=40°, 8×8 CQUAD8, 1,350 DOFs, 自重) + 10×10 均布载简支方板 (8×8×2 CTRIA6 MITC6)。 |
| **② 计算结果 (Computed)** | 筒壳自由边中点竖向挠度 w=0.301513；CTRIA6 板中心挠度 w=2.1355。 |
| **③ 对标结果 (Reference)** | MacNeal-Harder / NAFEMS 基准 w_ref=0.3024 (误差 0.293%)；Navier 级数解析解 2.1124 (误差 1.092%)。 |

---

## EX03 · CBEAM / PBEAM 非零中性轴/剪心偏置悬臂梁

- **覆盖功能点**：L4 FEM 1D 梁偏置刚臂变换 (`PBEAM` N1/N2≠0) + BDF 往返导入导出
- **独立可运行 Example**：[`crates/benchmarks/examples/ex03_fem_offset_beam.rs`](../../crates/benchmarks/examples/ex03_fem_offset_beam.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex03_fem_offset_beam`

![CBEAM / PBEAM 非零中性轴/剪心偏置悬臂梁](figures/03_fem_offset_beam.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | L=4m 20单元悬臂梁，中性轴偏置 N1=+0.15m / N2=-0.10m，端部施加三维偏心荷载 Fx=10kN, Fy=2kN, Fz=-1.5kN。 |
| **② 计算结果 (Computed)** | 完整捕捉轴力经刚臂偏置激发的附加弯矩 Mz=-Fx·N1=-1500 N·m、My=1000 N·m 及偏心扭矩，与忽略偏置解显著分离。 |
| **③ 对标结果 (Reference)** | 精确欧拉-伯努利偏置梁解析解：位移误差 u=2.93e-12 / v=4.15e-12，弯矩误差 4.63e-12。 |

---

## EX04 · SUPORT / SUPORT1 自由体惯性释放 (Inertia Relief)

- **覆盖功能点**：L4 FEM/Control 无约束飞行器/自由体静力求解 (`SUPORT` 自动惯性平衡)
- **独立可运行 Example**：[`crates/benchmarks/examples/ex04_fem_inertia_relief.rs`](../../crates/benchmarks/examples/ex04_fem_inertia_relief.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex04_fem_inertia_relief`

![SUPORT / SUPORT1 自由体惯性释放 (Inertia Relief)](figures/04_fem_inertia_relief.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | L=10m 自由-自由均质梁（零真实支座），分别施加跨中集中力 F=100N（工况1）与端部集中力 F=100N（工况2），经 `control::run_sol101` 自动触发惯性释放。 |
| **② 计算结果 (Computed)** | 自动求解刚体平动/转动加速度并构建自平衡载荷 f_eq=f-MRa，SUPORT 虚拟支反力 2.54e-11 (数值为零)。 |
| **③ 对标结果 (Reference)** | 自由梁惯性释放解析解：工况1 挠度相对误差 7.08e-14，弯矩相对误差 1.58e-13。 |

---

## EX05 · 异构非匹配网格 *TIE (Wohlmuth 对偶 Mortar) & *COUPLING

- **覆盖功能点**：L4 FEM/Deck 非匹配网格绑定 (`*TIE` + `KdTree3D`) & 运动/分布耦合 (`*COUPLING`)
- **独立可运行 Example**：[`crates/benchmarks/examples/ex05_fem_tie_coupling.rs`](../../crates/benchmarks/examples/ex05_fem_tie_coupling.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex05_fem_tie_coupling`

![异构非匹配网格 *TIE (Wohlmuth 对偶 Mortar) & *COUPLING](figures/05_fem_tie_coupling.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D Quad4 (2×2 粗网格绑定 3×3 细网格) 及 3D Hex8 异构块体单轴拉伸片试验 (σ=100 MPa) + Abaqus `*COUPLING` (Kinematic RBE2 / Distributing RBE3)。 |
| **② 计算结果 (Computed)** | 经 `control::run_sol101` 自动展开对偶 Mortar MPC，跨非匹配界面应力完全均匀、零界面波动。 |
| **③ 对标结果 (Reference)** | 常应力片试验精确解 σ=100.0：2D 应力误差 3.41e-15，3D 误差 2.98e-15；`*COUPLING` 误差 1.73e-16。 |

---

---

**继续浏览**：← 已是第一专题 ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：2. FEM 动力/非线性/热/插件 →](fem-dynamics-nonlinear.md)
