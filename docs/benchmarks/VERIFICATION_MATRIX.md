# 仿真锈 (Rustulation) 全学科 42 项核心功能解析解与商软 Golden 对标总表

> **覆盖总览 · 10 个学科 · 42/42 核心功能点 100% 覆盖解析解或商软 Golden 对标 · 贯穿全部 5 层物理防火墙 / 18 个 Rust Crate**
>
> | 维度 | 统计指标 |
> | :--- | :--- |
> | **学科覆盖** | **10 大计算力学与工程仿真学科**（FEM 静力/壳梁复材 · FEM 动力/屈曲/循环对称/气弹 · FEM 非线性/接触/大变形/热-力 · 2D/3D XFEM · FVM · FDM · 2D/3D MLS-MPM · L3 无网格本构与界面律 · L2 稀疏求解/优化/GPU/MPI · L4/L5 IO/归档/自校准/MCP） |
> | **核心功能点** | **42 / 42（100%）** 全部具备闭式解析解或商软 / 行业 Golden 定量对标（零合成曲线、零硬编码指标） |
> | **Crate 覆盖** | 全部 **18 个分层 Rust Crate**（L1 `kernel` · L2 `kits`/`plugin-solvers` · L3 `continuum`/`plugin-materials` · L4 `fem-ir`/`plugin-fem`/`plugin-fvm`/`plugin-fdm`/`plugin-mpm`/`plugin-xfem`/`deck`/`plugin-io`/`control` · L5 `py-sdk`/`mcp`/`plugin-tui`/`plugin-viz`） |
> | **独立可复现套件** | **33 项解析解 / 商软 Golden 套件**（`EX01`–`EX26`, `EX28`–`EX34`）+ **7 项开源大规模工业模型展示**（`EX27`）+ **45+ Rust 集成回归测试** + **91 项 Python SDK 回归测试** |
>
> 导航：[项目英文 README](../../README.md) ｜ [项目中文 README](../../README.zh-CN.md) ｜ [全量可视化画廊 (Markdown)](README.md) ｜ [插件与微算子索引](../PLUGIN_INDEX.md) ｜ [在线 2D/3D WebGL 展厅](https://lurker.pages.lurker.cn/rustulation/viz/)

---

## 一键全量复现命令（Quick Reproduction）

```bash
# 1. 5 层物理架构防火墙 + Python DAG + PLUGIN_INDEX.md 零漂移校验 (<0.2s)
python3 scripts/check_arch_invariants.py

# 2. 全量 Rust 单元测试、黄金对标回归与 42 功能点综合集成验证
RUSTFLAGS="-D warnings" cargo test --locked --workspace
RUSTFLAGS="-D warnings" cargo test --locked -p benchmarks --test full_feature_analytical_golden

# 3. 重点高阶商业对标独立 Example（输出真实 JSON 至 demos/out/）
cargo run --release -p benchmarks --example ex31_cyclic_aeroelastic_golden
cargo run --release -p benchmarks --example ex32_hertz_contact_simcenter_golden
cargo run --release -p benchmarks --example ex33_fvm_rans_vof_golden
cargo run --release -p benchmarks --example ex34_sol400_materials_jit_golden

# 4. 7 大差异化场景（3 阶段复用 / 自适应路由 / Vulkan GPU / 4 进程 MPI / FVM×FEM / MCP 自愈 / 自 Profile）与 Python SDK 回归
python3 demos/run_all.py
pytest -q crates/l5-apps/py-sdk/tests
```

---

## 1. 结构静力、壳/梁/复材与约束（FEM `SOL 101`，7 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **01** | **2D/3D 实体线弹性静力与应力集中** (`Quad4`/`Quad8`/`Tri3`/`Tri6`/`Hex8`/`Hex20`/`Tet4`/`Tet10`) · L4 `plugin-fem` + `fem-ir` | Lamé 厚壁圆筒精确解 + Kirsch 无限圆孔板解析应力集中 ($K_t = 3.0 / -1.0$) | Kirsch $K_t = \mathbf{3.00491}$（误差 **0.164%**）；Lamé 位移误差 **0.001%**、$\sigma_\theta$ **0.203%**、$\sigma_r$ **0.716%** | [`ex01_fem_lame_kirsch.rs`](../../crates/benchmarks/examples/ex01_fem_lame_kirsch.rs) · [`m1_sol101.rs`](../../crates/benchmarks/tests/m1_sol101.rs) · [`m2_solids_passes.rs`](../../crates/benchmarks/tests/m2_solids_passes.rs) |
| **02** | **完整异形 3D 实体族 (`Wedge6`/`Wedge15`/`Pyramid5`) 与连接器/弹簧/质量/离心力 (`CBUSH`/`CELAS`/`CONM2`/`RFORCE`)** · L4 `plugin-fem` + `deck` | 畸变 3D 常应力片试验 + 旋转杆离心解析伸长 + MYSTRAN / MSC NASTRAN `.f06` 黄金对标 | 畸变 `Wedge6`/`Wedge15`/`Pyramid5` 片试验误差 **$<1\times 10^{-12}$**；`PLOAD4`/`GRAV`/`RFORCE`/`CBUSH` 力矩平衡误差 **$<1\times 10^{-11}$** | [`bdf3_connectors_wedges_springs.rs`](../../crates/benchmarks/tests/bdf3_connectors_wedges_springs.rs) · [`ex28_large_deformation_nlgeom.rs`](../../crates/benchmarks/examples/ex28_large_deformation_nlgeom.rs) |
| **03** | **一阶/二阶曲壳与抗剪切锁死** (`CQUAD4` MITC4+ / `CQUAD8` / `CTRIA6` MITC6 · Abaqus `S8R`/`STRI65`) · L4 `plugin-fem::shell` | MacNeal–Harder / NAFEMS Scordelis-Lo 筒壳屋顶 ($w_{\text{ref}} = 0.3024$) + Navier 简支方板双三角级数解 | Scordelis-Lo 挠度 $w = \mathbf{0.301513}$（误差 **0.293%**）；CTRIA6 MITC6 简支板误差 **1.092%** | [`ex02_fem_curved_shells.rs`](../../crates/benchmarks/examples/ex02_fem_curved_shells.rs) · [`bdf1_shell_bending.rs`](../../crates/benchmarks/tests/bdf1_shell_bending.rs) · [`mitc4_plus.rs`](../../crates/benchmarks/tests/mitc4_plus.rs) |
| **04** | **层合复合材料壳 (`PCOMP`/`MAT8` CLT)** · L4 `plugin-fem::shell` + `deck` + `control` | Pagano (1970) `[0/90/0]` 跨层正交各向异性层合板 ($E_1 = 25 E_2$, $L/h = 100$) / NAFEMS R0031 经典层合板理论 ($A_{11}, D_{11}$) | 圆柱弯曲中心挠度 $0.6492$ vs $0.6464\text{ mm}$（CLT 误差 **0.429%**）；单轴拉伸 $A_{11}$ 相对误差 **1.24e-14** | [`ex34_sol400_materials_jit_golden.rs`](../../crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) · [`bdf4_composites_thermal.rs`](../../crates/benchmarks/tests/bdf4_composites_thermal.rs) |
| **05** | **1D 偏置梁与剪心耦合 (`CBEAM`/`PBEAM`/`CBAR` $N_1, N_2 \neq 0$)** · L4 `plugin-fem::beam` + `deck` | 欧拉-伯努利非零中性轴/剪心三维偏心悬臂梁闭式解析解 + NASTRAN `.bdf` 往返 | 位移误差 $u = \mathbf{2.93\times 10^{-12}}$、$v = \mathbf{4.15\times 10^{-12}}$；偏置附加弯矩误差 **4.63e-12** | [`ex03_fem_offset_beam.rs`](../../crates/benchmarks/examples/ex03_fem_offset_beam.rs) · [`bdf2_beams_rods.rs`](../../crates/benchmarks/tests/bdf2_beams_rods.rs) |
| **06** | **无约束自由体惯性释放 (`SUPORT`/`SUPORT1` Inertia Relief)** · L4 `plugin-fem::inertia_relief` + `control` | 自由-自由均质梁跨中/端部载荷自平衡解析解（MSC NASTRAN `SUPORT`） | 工况 1 挠度相对误差 **7.08e-14**、弯矩相对误差 **1.58e-13**；虚拟支反力 **2.54e-11**（数值零） | [`ex04_fem_inertia_relief.rs`](../../crates/benchmarks/examples/ex04_fem_inertia_relief.rs) · [`fem_standards_golden.rs`](../../crates/benchmarks/tests/fem_standards_golden.rs) |
| **07** | **非匹配网格 `*TIE` (Wohlmuth 对偶 Mortar)、`*COUPLING` (`RBE2`/`RBE3`/`DCOUP3D`) 与 Simcenter `BGSET`** · L4 `plugin-fem::tie` + `constraints` + `deck` | 2D/3D 异构网格常应力片试验 + Abaqus `*COUPLING`/`DCOUP3D` 扭转 + Simcenter NX `BGSET`/`BGADD`/`BGPARM` | 2D/3D `*TIE` 片试验误差 **3.41e-15 / 2.98e-15**；`*COUPLING` **1.73e-16**；`DCOUP3D` 扭矩误差 **3.00e-14**；Simcenter `BGSET` 误差 **1.30e-15** | [`ex05_fem_tie_coupling.rs`](../../crates/benchmarks/examples/ex05_fem_tie_coupling.rs) · [`ex30_prestress_explicit_springback.rs`](../../crates/benchmarks/examples/ex30_prestress_explicit_springback.rs) · [`ex32_hertz_contact_simcenter_golden.rs`](../../crates/benchmarks/examples/ex32_hertz_contact_simcenter_golden.rs) · [`contact_perf_and_simcenter.rs`](../../crates/benchmarks/tests/contact_perf_and_simcenter.rs) |

---

## 2. 结构动力学、屈曲、循环对称与气动弹性（FEM `SOL 103/105/108–112/114–115/144–145`，6 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **08** | **模态特征值 (`SOL 103`) 与 Craig-Bampton CMS 超单元减缩** · L4 `plugin-fem::cms` + L2 `plugin-solvers::eigen` | 3D 悬臂梁全模型 (648 DOFs) vs 39-DOF CMS 超单元 + 3D `Hex8` 实体自由振动频率对标 | DOF 削减 **-93.98%**（648→39），前 5 阶固有频率最大误差 **0.1004%**，静力尖端挠度误差 **3.06e-12** | [`ex06_fem_modal_buckling_cms.rs`](../../crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs) · [`ex19_fem_3d_solid_transient_modal.rs`](../../crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs) · [`bdf5_6_modes_buckling.rs`](../../crates/benchmarks/tests/bdf5_6_modes_buckling.rs) |
| **09** | **线性屈曲 (`SOL 105`) 与初始预应力几何刚度硬化 (`*INITIAL CONDITIONS, TYPE=STRESS`)** · L4 `plugin-fem::geom_stiff` + `prestressed` | 欧拉压杆临界屈曲载荷 $P_{cr}$ + 轴向预应力梁基频精确公式 $\omega/\omega_0 = \sqrt{1 + P/P_{cr}}$ | 欧拉临界载荷误差 **0.0002%**；9 级预应力比 $P/P_{cr}\in[-0.75, 2.0]$ 模态最大误差 **0.00031%** | [`ex06_fem_modal_buckling_cms.rs`](../../crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs) · [`ex30_prestress_explicit_springback.rs`](../../crates/benchmarks/examples/ex30_prestress_explicit_springback.rs) · [`prestress_explicit_springback_verification.rs`](../../crates/benchmarks/tests/prestress_explicit_springback_verification.rs) |
| **10** | **直接/模态频响分析 (`SOL 108` vs `SOL 111`)** · L4 `control` + L2 `plugin-solvers::complex_solver` | 阻尼 SDOF 复频响解析函数 $H(\omega)$ + MDOF 悬臂梁直接法与模态叠加法交叉验证 | SDOF 频响解析误差 **3.00e-16**；MDOF 梁 `SOL 108` vs `SOL 111` 最大差值 **1.26e-13** | [`ex07_fem_dynamics_frf_transient.rs`](../../crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs) · [`track_a1_freq_response.rs`](../../crates/benchmarks/tests/track_a1_freq_response.rs) |
| **11** | **线性直接/模态瞬态动力学 (`SOL 109` vs `SOL 112`)** · L4 `control` + L2 `kits::time` | Newmark-$\beta$ 阶跃激励解析解 + 3D `Hex8` 悬臂梁 `SOL 109` vs `SOL 112` 交叉验证 | 时间步加密实测收敛阶 **1.999**（理论 2.00）；1D/3D `109` vs `112` 偏差 **2.44e-14 / 0.0024%** | [`ex07_fem_dynamics_frf_transient.rs`](../../crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs) · [`ex19_fem_3d_solid_transient_modal.rs`](../../crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs) · [`track_a2_transient_inp.rs`](../../crates/benchmarks/tests/track_a2_transient_inp.rs) |
| **12** | **循环对称分析 (`SOL 114/115` / `*CYCLIC SYMMETRY` / `CYJOIN`)** · L4 `plugin-fem::cyclic_symmetry` | 6 扇区 3D 环单扇区减缩 vs 全 360° 黄金网格（全部节径 $k=0..3$）+ Blevins (1979)/Love 16 扇区薄圆环解析解 | 对全 360° 前 10 阶模态最大误差 **2.80e-15**、静力误差 **9.09e-16**；对 Blevins 薄环 ($k=2,3,4$) 最大误差 **0.199%** | [`ex31_cyclic_aeroelastic_golden.rs`](../../crates/benchmarks/examples/ex31_cyclic_aeroelastic_golden.rs) · [`cyclic_aero_archive_verification.rs`](../../crates/benchmarks/tests/cyclic_aero_archive_verification.rs) |
| **13** | **静/动气动弹性 (`SOL 144` 发散配平 + `SOL 145` Hassig `p-k` 颤振 + `SPLINE1` IPS)** · L4 `plugin-fem::aeroelastic` | Bisplinghoff–Ashley–Halfman 经典二自由度发散 ($q_D$, $L/L_{\text{rigid}}$) + Goland (1945) 重翼颤振（MSC NASTRAN HA145B：$V_f = 137.2\text{ m/s}$, $f_f = 11.2\text{ Hz}$） | `SOL 144` 弹性升力放大误差 **4.00e-16**、`SPLINE1` IPS 误差 **2.22e-16**；`SOL 145` Goland $V_f = \mathbf{137.35\text{ m/s}}$（误差 **0.110%**）、$f_f = \mathbf{11.04\text{ Hz}}$ | [`ex31_cyclic_aeroelastic_golden.rs`](../../crates/benchmarks/examples/ex31_cyclic_aeroelastic_golden.rs) · [`cyclic_aero_archive_verification.rs`](../../crates/benchmarks/tests/cyclic_aero_archive_verification.rs) |

---

## 3. 非线性固体力学、接触、大变形、显隐式与热-力耦合（FEM `SOL 106/153/159/400` + Explicit，9 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **14** | **Crisfield Riks 弧长延续法与薄壳后屈曲跳变** · L4 `plugin-fem::arc_length` | Von Mises 浅双杆精确非线性路径 $P(\delta)$ + Sabir–Lock 铰支柱面薄壳跳跃失稳 | Von Mises 全 29 步路径误差 **2.72e-11**（残差 **9.68e-12**）；柱壳 Riks 临界载荷 **2.228 kN** → 软化下极值 **0.565 kN** | [`ex08_fem_riks_arc_length.rs`](../../crates/benchmarks/examples/ex08_fem_riks_arc_length.rs) · [`ex28_large_deformation_nlgeom.rs`](../../crates/benchmarks/examples/ex28_large_deformation_nlgeom.rs) |
| **15** | **大转动 `SO(3)` 共旋壳/梁与乘法分解有限应变 J2 (`NLGEOM`)** · L4 `plugin-fem::corotational` + `nlgeom` + L3 `plugin-materials` | Euler 弹性杆 360° 闭环卷圆精确解 + Simo (1992) 乘法分解 $F = F^e F^p$ 单轴大应变 J2 拉伸 | 360° 闭环闭合误差 **1.15e-09%**；25% 伸长真应力 $517.50$ vs $518.10\text{ MPa}$（误差 **0.115%**），$\det(F^p) = \mathbf{1.000}$ | [`ex28_large_deformation_nlgeom.rs`](../../crates/benchmarks/examples/ex28_large_deformation_nlgeom.rs) · [`nlgeom_pillars_verification.rs`](../../crates/benchmarks/tests/nlgeom_pillars_verification.rs) |
| **16** | **Hertz 弹性接触与 Simcenter 接触卡片 (`BCTADD`/`BCTPARM`/`BLSEG`)** · L4 `plugin-fem::contact` + `deck` + `control` | Hertz (1882) 2D 弹性圆柱压刚性平面解析解（NAFEMS / Abaqus Benchmark 1.1.10）+ Simcenter `SOL 106` 接触 | 峰值压力 $p_0 = 52.810$ vs $52.899\text{ MPa}$（误差 **0.168%**），半宽 $a$ 误差 **0.028%**，压力曲线 $L_2$ **0.393%**，支反力平衡 **7.03e-14** | [`ex32_hertz_contact_simcenter_golden.rs`](../../crates/benchmarks/examples/ex32_hertz_contact_simcenter_golden.rs) · [`contact_perf_and_simcenter.rs`](../../crates/benchmarks/tests/contact_perf_and_simcenter.rs) |
| **17** | **面-面对偶 Mortar 摩擦接触 (PDAS/AL)、螺栓预紧 (`*PRE-TENSION`) 与生死单元 (`*MODEL CHANGE`)** · L4 `plugin-fem::mortar_contact` + `control` | 3D 非匹配 `Hex8` (2×2 vs 3×3) 接触片 + Coulomb 黏着接触 + 10 kN 两步预紧锁紧 + 并联杆无应力复活 | Mortar 压力误差 **2.34e-14**（穿透 **2.46e-16**），Coulomb 误差 **6.32e-16**；预紧锁定 **$10000.0\text{ N}$**；复活比 **5.00e-10** | [`ex09_fem_mortar_pretension_birthdeath.rs`](../../crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs) · [`wave13_nlgeom_contact.rs`](../../crates/benchmarks/tests/wave13_nlgeom_contact.rs) · [`fem_wave2_golden.rs`](../../crates/benchmarks/tests/fem_wave2_golden.rs) |
| **18** | **非线性隐式动力学 (`SOL 400` Generalized-$\alpha$) 与无损 JSON 断点续算** · L4 `plugin-fem::nonlinear_dynamics` | Chung–Hulbert (1993) 硬化 Duffing 振子精确 Jacobi 椭圆解 $u(t)=A\,\mathrm{cn}(\Omega t|m)$ + 3D 共旋大摆动悬臂梁/壳 | 实测时间收敛阶 **2.0003**（$\rho_\infty=1.0$）/ **2.0010**（$\rho_\infty=0.8$），周期误差 **0.0096%**；断点续算差 **0.0 / 5.97e-15**（壳 **8.13e-14**） | [`ex34_sol400_materials_jit_golden.rs`](../../crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) · [`ex29_nonlinear_dynamics_coupled_thermo.rs`](../../crates/benchmarks/examples/ex29_nonlinear_dynamics_coupled_thermo.rs) · [`nl_dynamics_restart_op2_verification.rs`](../../crates/benchmarks/tests/nl_dynamics_restart_op2_verification.rs) |
| **19** | **显式中心差分动力学与显式成型 → 无损隐式弹塑性回弹** · L4 `plugin-fem::explicit_dynamics` + `control` | 显式塑性成型无损交接隐式静态回弹平衡精度（对标 Abaqus Explicit→Standard） | 成型挠度 $-21.50\text{ mm}$ → 隐式回弹 **55.36%** 至永久变形 $-9.60\text{ mm}$，隐式平衡相对残差 **2.29e-12** | [`ex30_prestress_explicit_springback.rs`](../../crates/benchmarks/examples/ex30_prestress_explicit_springback.rs) · [`prestress_explicit_springback_verification.rs`](../../crates/benchmarks/tests/prestress_explicit_springback_verification.rs) |
| **20** | **稳态/瞬态热传导 (`SOL 153`/`SOL 159`) 与热膨胀耦合 (`MAT4`/`CONV`/`TEMP`)** · L4 `plugin-fem::thermal` + `control` | Robin 对流散热片双曲余弦解析解 + 瞬态对流冷却 CN/BE + 两端固定约束杆热压应力 $\sigma = -E\alpha\Delta T$ | 稳态温度误差 **0.233%**；瞬态 CN **0.068%** / BE **0.038%**（3D **0.65%**）；热应力误差 **1.18e-16** | [`ex10_fem_thermal_coupled.rs`](../../crates/benchmarks/examples/ex10_fem_thermal_coupled.rs) · [`ex19_fem_3d_solid_transient_modal.rs`](../../crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs) |
| **21** | **双向热-塑耦合 (`Taylor–Quinney` 塑性生热 + 热膨胀反馈)** · L4 `plugin-fem::thermal` + `nlgeom` + L3 `plugin-materials` | 绝热单轴 J2 拉伸精确 Taylor–Quinney 温升公式 $\Delta T = \frac{\eta_{TQ}}{\rho c_p}(\sigma_y\varepsilon_p + \frac{1}{2}H\varepsilon_p^2)$（$\alpha=0$ 与 $\alpha=1.2\times 10^{-5}$） | 绝热与双向耦合最终温升误差 **0.166% / 0.166%**，应力误差 **4.64e-15 / 2.52e-6**；20% 拉伸颈缩温升 **+20.33 K** | [`ex34_sol400_materials_jit_golden.rs`](../../crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) · [`ex29_nonlinear_dynamics_coupled_thermo.rs`](../../crates/benchmarks/examples/ex29_nonlinear_dynamics_coupled_thermo.rs) |
| **22** | **外部 Rust `ElementKernel` + `ElementRegistry` 自定义非线性单元扩展** · L4 `plugin-fem::element_kernel` + L2 `plugin-solvers::nonlinear` | 三次强化非线性杆 $F = k_0 u + \beta u^3$ 精确 Cardano 解析根（20 载荷步接入 `FullNewtonSolver`） | 线性段误差 **1.16e-16**；全 20 步非线性对标 Cardano 根最大误差 **3.61e-14**（残差 $\le 7.8\times 10^{-14}$） | [`ex11_custom_element_kernel.rs`](../../crates/benchmarks/examples/ex11_custom_element_kernel.rs) · [`custom_element_kernel.rs`](../../crates/benchmarks/tests/custom_element_kernel.rs) |

---

## 4. 断裂力学（2D/3D XFEM，4 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **23** | **2D 固定网格非协调 XFEM、$M$-积分与零重划动态扩展** · L4 `plugin-xfem`（严格水平零 FEM 依赖隔离） | Tada–Paris–Irwin SENT 几何因子 $F(a/W)$ + Erdogan–Sih $45^\circ$ Griffith 中心裂纹弯折角 $\theta_c = -53.13^\circ$ | Tada $a/W\in[0.2,0.5]$ 误差 **1.05%–1.60%**；弯折角 **$-52.79^\circ$**（误差 **0.34°**）；9 步零重划 $|K_{II}/K_I|: 0.394\to 0.0004$ | [`ex23_xfem_fracture_propagation.rs`](../../crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs) · [`xfem_standards_golden.rs`](../../crates/benchmarks/tests/xfem_standards_golden.rs) |
| **24** | **3D 显式曲面 XFEM：增量 $K_{Ic}$ 软化、I+II+III 螺旋扭转、半椭圆与币形裂纹** · L4 `plugin-xfem::xfem3d` + `propagation3d` | Tada 3D 穿透边裂纹 + Newman–Raju 半椭圆表面裂纹 + Sneddon 内部币形裂纹解析解 | 3D 边裂纹误差 **0.62%**；Newman–Raju 最深点 **0.7%**（均值 **0.92%**）；Sneddon **5.92%**；$K_{Ic}$ 起裂后软化回落 **-56.3%** | [`ex23_xfem_fracture_propagation.rs`](../../crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs) · [`ex24_xfem_3d_crack_propagation.rs`](../../crates/benchmarks/examples/ex24_xfem_3d_crack_propagation.rs) · [`xfem_3d_propagation_golden.rs`](../../crates/benchmarks/tests/xfem_3d_propagation_golden.rs) |
| **25** | **2D/3D 压剪摩擦接触 XFEM 与单轴受压翼裂纹 (Wing Crack)** · L4 `plugin-xfem::contact2d` + `contact3d` + L3 `continuum::interface` | 受压斜裂纹精确库仑滑移/自锁解析解 $K_{II}=\max(0,|\tau|-\mu|\sigma_n|)\sqrt{\pi a}$ + $70.5^\circ$ 翼裂纹起裂角 | $\mu = 0.3$ 误差 **1.86%**，高摩擦完全自锁零穿透；2D/3D 受压翼裂纹以 **$70.5^\circ$** 起裂并平滑转向压轴 | [`ex25_xfem_wing_crack_contact.rs`](../../crates/benchmarks/examples/ex25_xfem_wing_crack_contact.rs) · [`xfem_contact_wing_crack_golden.rs`](../../crates/benchmarks/tests/xfem_contact_wing_crack_golden.rs) |
| **26** | **任意非结构网格 (`Tri3`/`Quad4`/`Tet4`/`Hex8`) 2D/3D XFEM 与真实 CAD 断裂** · L4 `plugin-xfem::solver3d_general` | 结构/非结构 `Tri3`/混合网网格无关性 + 圆孔吸引路径 + 曲面 `Tet4` 圆柱压剪接触 + 真实 CAD `Tet4` | 混合网格 SENT 误差 **1.72%**；`Tet4` 误差 **5.83%**；曲面压剪最大穿透 **4.8e-10**；真实 CAD `Tet4` 求解 **0.03 s** | [`ex26_xfem_unstructured_meshes.rs`](../../crates/benchmarks/examples/ex26_xfem_unstructured_meshes.rs) · [`xfem_unstructured_golden.rs`](../../crates/benchmarks/tests/xfem_unstructured_golden.rs) · [`ex27_open_source_industrial_showcase.rs`](../../crates/benchmarks/examples/ex27_open_source_industrial_showcase.rs) |

---

## 5. 计算流体力学（FVM — 对标 OpenFOAM，4 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **27** | **2D 不可压缩 N–S (`SIMPLE` + Rhie–Chow)、TVD 限制器与 OpenFOAM 字典兼容** · L4 `plugin-fvm`（水平零 FEM 依赖） | Ghia, Ghia & Shin (1982) $Re=100$ 顶盖驱动方腔流 17 点基准 + Poiseuille 槽道解析解 + OpenFOAM `0/constant/system` | Ghia $u(0.5,y)$ $L_2 = \mathbf{0.345\%}$、$v(x,0.5)$ $3.035\%$；连续性残差 **5.27e-11**；Poiseuille 误差 **0.237%**；TVD 过冲 **4.4e-16** | [`ex12_fvm_openfoam_cavity_poiseuille.rs`](../../crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs) · [`fvm_openfoam_golden.rs`](../../crates/benchmarks/tests/fvm_openfoam_golden.rs) |
| **28** | **3D 稳态 `SIMPLE` 立方腔流、3D 管流与瞬态 `PISO` 启动流** · L4 `plugin-fvm::navier_stokes` | 3D 顶盖驱动立方腔 ($12^3$) 散度守恒 + 3D Poiseuille 管流 + 瞬态 `PISO` 启动解析解 | 3D 立方腔最大散度 **8.6e-9**；瞬态 `PISO` 启动解析误差 **0.22%** | [`ex20_fvm_3d_cavity_pipe.rs`](../../crates/benchmarks/examples/ex20_fvm_3d_cavity_pipe.rs) · [`fvm_openfoam_golden.rs`](../../crates/benchmarks/tests/fvm_openfoam_golden.rs) |
| **29** | **RANS 湍流模型 (`Standard k-ε` & `Menter k-ω SST` + Spalding/von Kármán 壁面律)** · L4 `plugin-fvm::turbulence` | Launder–Spalding (1974) / Menter (1994) / OpenFOAM `simpleFoam` 粘性底层–对数律与 Bradshaw 限制器 | 壁面律 $u^+(y^+\in[0.5,500])$ 最大误差 **0.0**；$k$-$\varepsilon$ 近壁 $k/u_\tau^2 = \mathbf{3.3333}$（精确 $C_\mu^{-1/2}$），对数层 $\nu_t$ 误差 **7.81%**；SST/k-$\varepsilon$ 峰值限制比 **0.0157** | [`ex33_fvm_rans_vof_golden.rs`](../../crates/benchmarks/examples/ex33_fvm_rans_vof_golden.rs) · [`phase5_calibration_turbulence_vof_jit.rs`](../../crates/benchmarks/tests/phase5_calibration_turbulence_vof_jit.rs) |
| **30** | **VOF 两相多相流 (`interFoam` MULES 有界平流 + Brackbill CSF 表面张力)** · L4 `plugin-fvm::vof` | Young–Laplace 4 半径液滴 ($R\in[0.16,0.30]$) 毛细压跳 $\Delta p=\sigma/R$ + 刚体涡旋旋转体积守恒 | 4 半径曲率最大误差 **0.296%**、压跳 $\Delta p$ 最大误差 **0.103%**；旋转 40 步严格 $\alpha\in[0,1]$，离散体积守恒误差 **4.91e-16** | [`ex33_fvm_rans_vof_golden.rs`](../../crates/benchmarks/examples/ex33_fvm_rans_vof_golden.rs) · [`phase5_calibration_turbulence_vof_jit.rs`](../../crates/benchmarks/tests/phase5_calibration_turbulence_vof_jit.rs) |

---

## 6. 有限差分 PDE 与可压缩激波（FDM — 对标 Clawpack / PETSc DMDA，2 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **31** | **可压缩 Euler 激波管 (`WENO5-JS` + `HLL` + `SSPRK3`) 与粘性 Burgers 方程** · L4 `plugin-fdm::weno` + `euler`（水平隔离） | 1D Sod 激波管 ($\gamma = 1.4, N = 200$) 精确 Riemann 解析解（Clawpack 标准）+ Cole–Hopf 粘性 Burgers 精确解 | Sod 密度相对 $L_1$ 误差 **0.496%**（无振荡捕捉激波、接触间断与膨胀波）；粘性 Burgers $L_2 = \mathbf{8.65\times 10^{-5}}$ | [`ex13_fdm_sod_poisson_heat.rs`](../../crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs) · [`fdm_standards_golden.rs`](../../crates/benchmarks/tests/fdm_standards_golden.rs) |
| **32** | **2D/3D 高阶 `Stencil` 椭圆 Poisson 与隐式 `Crank–Nicolson` 瞬态热扩散** · L4 `plugin-fdm::stencil` + `implicit` + `grid` | 2D 4 阶 vs 2 阶 Poisson 网格加密收敛（PETSc DMDA 标准）+ 3D 傅里叶解析热扩散 | 2D 4 阶实测收敛阶 **3.90**（$63^2$ 精度 **1.61e-7**）；3D Poisson 阶 **2.01**；3D CN 25 帧误差 **0.28%** | [`ex13_fdm_sod_poisson_heat.rs`](../../crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs) · [`ex21_fdm_3d_heat_poisson.rs`](../../crates/benchmarks/examples/ex21_fdm_3d_heat_poisson.rs) · [`fdm_standards_golden.rs`](../../crates/benchmarks/tests/fdm_standards_golden.rs) |

---

## 7. 岩土与大变形粒子力学（2D/3D MLS-MPM — 对标 Anura3D / Taichi，2 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **33** | **2D MLS-MPM / APIC：颗粒柱坍塌、双弹性圆盘对撞与 J2 Taylor 撞击杆** · L4 `plugin-mpm`（水平隔离，复用 L3 本构） | Bui et al. (2008) 干沙柱坍塌实验区间 $L_\infty/L_0 \in [2.0, 2.9]$ + 双 Neo-Hookean 盘动量守恒 + Taylor 弹塑性撞击 | Bui 实测 $L_\infty/L_0 = \mathbf{2.159}$（质量误差 **0.0**）；双盘动量守恒误差 **2.27e-13**；Taylor 杆敦粗 $W_f/W_0 = 3.65$ | [`ex14_mpm_bui_disks_taylor.rs`](../../crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs) · [`mpm_standards_golden.rs`](../../crates/benchmarks/tests/mpm_standards_golden.rs) |
| **34** | **原生 3D MLS-MPM：3D 沙柱坍塌、3D Taylor 撞击杆、弹性双球对撞与真实 CAD 撞击** · L4 `plugin-mpm::mpm3d` | 3D 圆柱沙柱轴对称坍塌 + 3D 弹性双球碰撞守恒 + MIT/GE SimJEB 真实 CAD 3D 撞击 | 3D 沙柱 $R/R_0 = 1.78$（轴对称误差 **4.4e-15**）；SimJEB 9,104 粒子 487 步 **2.09 s**（$\kappa_{\max} = 1.23$） | [`ex22_mpm_3d_spheres_collapse.rs`](../../crates/benchmarks/examples/ex22_mpm_3d_spheres_collapse.rs) · [`mpm_3d_golden.rs`](../../crates/benchmarks/tests/mpm_3d_golden.rs) · [`ex27_open_source_industrial_showcase.rs`](../../crates/benchmarks/examples/ex27_open_source_industrial_showcase.rs) |

---

## 8. 无网格本构与界面力学（L3 `continuum` + `plugin-materials` + C99 JIT，4 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **35** | **超弹/粘弹/蠕变工业本构库** (`Mooney-Rivlin`/`Yeoh`/`Ogden`/`Prony`/`Norton-Bailey`/`Neo-Hookean`/`SVK`) · L3 `continuum` + `plugin-materials` | 单轴/等双轴/纯剪大变形闭式解 + 4 分支 Prony $G(t)$ + Norton–Bailey 蠕变 + 36 分量 FD 一致切线校验 | 超弹解析误差 **$\le 2.2\times 10^{-15}$**；Prony $G(t)$ **3.73e-16**；蠕变 **3.89e-13**；5 模型 FD 切线误差 **$\le 1.9\times 10^{-8}$** | [`ex16_l3_constitutive_curves.rs`](../../crates/benchmarks/examples/ex16_l3_constitutive_curves.rs) · [`l3_constitutive_golden.rs`](../../crates/benchmarks/tests/l3_constitutive_golden.rs) |
| **36** | **岩土 Drucker–Prager 关联/非关联弹塑性与各向异性本构** · L3 `plugin-materials::drucker_prager` + `anisotropic` | Chen & Han / Abaqus `*DRUCKER PRAGER` 恒围压三轴压缩精确屈服面与弹塑性切线模量 $E_{ep}$ | 关联 ($\psi=30^\circ$) 与非关联 ($\psi=15^\circ$) 偏应力误差 **6.21e-16 / 8.18e-16**，$E_{ep}$ 误差 **$\le 4.77\times 10^{-14}$**，FD 切线 **$\le 2.18\times 10^{-11}$** | [`ex34_sol400_materials_jit_golden.rs`](../../crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) · [`m5_sol106.rs`](../../crates/benchmarks/tests/m5_sol106.rs) · [`l3_constitutive_golden.rs`](../../crates/benchmarks/tests/l3_constitutive_golden.rs) |
| **37** | **无网格接触/摩擦/内聚力界面律 (`Signorini`/`Coulomb`/`BilinearCohesiveLaw` CZM)** · L3 `continuum::interface` | Turon (2006) 双线性 CZM 加卸载-防穿透闭合循环 + Williams (1988) I 型双悬臂梁 (DCB) 解析分层包络 | 积分断裂能 $G_{Ic} = 260.00005$ vs $260.0\text{ J/m}^2$（误差 **1.96e-7**），卸载/防穿透误差 **0.0**；DCB 扩展均值误差 **0.673%** | [`ex34_sol400_materials_jit_golden.rs`](../../crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) · [`full_feature_analytical_golden.rs`](../../crates/benchmarks/tests/full_feature_analytical_golden.rs) |
| **38** | **按需 C99 准 JIT 本构编译 (`jit_c99`) 与 C-ABI 动态库 UMAT 热插拔** · L3 `plugin-materials::jit_c99` + `c_abi` + `dynamic_loader` | 三次硬化各向同性 C99 本构批评估 + 直接装配进 3D `Hex8` `FemAssembler` 非线性单轴拉伸解析解 | 冷编译 **39.4 ms** → 内容哈希热命中 **0.016 ms**（**2,474×**）；批应力误差 **1.68e-16**；3D `Hex8` FEM 误差 **2.46e-13** | [`ex34_sol400_materials_jit_golden.rs`](../../crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) · [`phase5_calibration_turbulence_vof_jit.rs`](../../crates/benchmarks/tests/phase5_calibration_turbulence_vof_jit.rs) · [`full_feature_analytical_golden.rs`](../../crates/benchmarks/tests/full_feature_analytical_golden.rs) |

---

## 9. 纯数学稀疏求解器、最优化与 GPU/MPI（L2 `kits` + `plugin-solvers`，2 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **39** | **3 阶段分解复用、自适应选型 (`solver.auto`)、Vulkan GPU 混合精度与持久化 MPI** · L2 `plugin-solvers` + `kits`（零物理零网格） | 103k–512k DOF 3D SPD 矩阵 CPU vs AMD RX 9070 GPU + 20 工况 3 阶段复用 + 4 进程零全局矩阵 MPI | GPU 最高 **9.4×**（512k DOF **7.29×**，误差 $\le \mathbf{9.8\times 10^{-11}}$）；3 阶段复用 **8.23×**（差值 **0.0**）；4 进程 MPI 装配 **3.82×** / 求解 **2.48×** | [`ex17_gpu_mpi_solver_scaling.rs`](../../crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs) · [`solver_three_stage_ops.rs`](../../crates/benchmarks/tests/solver_three_stage_ops.rs) · [`track_b_amg_mpi.rs`](../../crates/benchmarks/tests/track_b_amg_mpi.rs) · [`demos/run_all.py`](../../demos/run_all.py) |
| **40** | **纯数学梯度/无梯度最优化 (`L-BFGS-B`/`MMA`/`Nelder-Mead`/`Powell`) 与跨网格 `KdTree3D` 传场** · L2 `plugin-solvers::optim` + `kits::transfer` | Svanberg (1987) 5 杆解析最优 ($1.339956$) + 100D Extended Rosenbrock + MBB 梁 SIMP + 非匹配 FVM×FEM 热膨胀 | Svanberg 误差 **6.27e-11**；100D Rosenbrock $f = \mathbf{1.29\times 10^{-22}}$；MBB 柔度 **-74.7%**；FVM×FEM 耦合误差 **0.925%** | [`ex15_l2_optim_simp_mma.rs`](../../crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs) · [`ex18_multimethod_geo_mcp.py`](../../examples/python/ex18_multimethod_geo_mcp.py) · [`l2_optim_golden.rs`](../../crates/benchmarks/tests/l2_optim_golden.rs) · [`fvm_fem_coupling.rs`](../../crates/benchmarks/tests/fvm_fem_coupling.rs) |

---

## 10. 双向 IO、压缩归档、自校准与 AI-Agent 控制面（L4/L5 `deck`/`plugin-io`/`control`/`mcp`，2 项）

| # | 功能点 & 所属层/Crate | 对标解析解 / 商软 Golden 标准 | 实测精度 / 核心指标 | 可复现入口 |
| :---: | :--- | :--- | :--- | :--- |
| **41** | **双向商软 Deck (`BDF`/`INP`)、二进制 `.op2`/`VTU`/`XDMF`、`.rres` 压缩分层归档与 `TUI`/`WebGL`** · L4 `deck` + `plugin-io` + L5 `plugin-viz` + `plugin-tui` | Abaqus `*INITIAL CONDITIONS`/`*CONDUCTIVITY`/`*EXPANSION` 往返 + NASTRAN 二进制 `.op2` + `.rres` FNV-1a 校验 | `.inp` 热/初应力往返精度 **$<1\times 10^{-12}$**；`.rres` 压缩归档比特级无损还原；`.op2` (4,088 B) 与 `VTU` Base64+zlib 校验全 PASS | [`m3_bdf_io.rs`](../../crates/benchmarks/tests/m3_bdf_io.rs) · [`cyclic_aero_archive_verification.rs`](../../crates/benchmarks/tests/cyclic_aero_archive_verification.rs) · [`ex29_nonlinear_dynamics_coupled_thermo.rs`](../../crates/benchmarks/examples/ex29_nonlinear_dynamics_coupled_thermo.rs) · [`track_bc_dyn_xdmf.rs`](../../crates/benchmarks/tests/track_bc_dyn_xdmf.rs) |
| **42** | **SQLite 历史自校准、`SnapshotTree` 事务分支、`rl.geo`、默认关闭自 Profile 与 MCP 只读失败自愈** · L1 `kernel` + L4 `control` + L5 `mcp` + `py-sdk` | SQLite 历史驱动 `solver.auto` 路由 + MCP 13 工具只读探针恢复 + Python SDK 91 项回归 + 5 层防火墙硬门禁 | MCP 刚体/预条件自愈 **0.56 / 10.69 ms**（只读 0 污染）；回滚 **0.15 ms**（1 份 `Arc<MeshIR>`）；`rl.geo` 误差 **0.0**；自 Profile 默认 OFF 开销 **1.85%** | [`phase5_calibration_turbulence_vof_jit.rs`](../../crates/benchmarks/tests/phase5_calibration_turbulence_vof_jit.rs) · [`m4_control_calibration.rs`](../../crates/benchmarks/tests/m4_control_calibration.rs) · [`ex18_multimethod_geo_mcp.py`](../../examples/python/ex18_multimethod_geo_mcp.py) · [`demos/run_all.py`](../../demos/run_all.py) · [`m0_gates.rs`](../../crates/benchmarks/tests/m0_gates.rs) |

---

[↑ 返回顶部](#仿真锈-rustulation-全学科-42-项核心功能解析解与商软-golden-对标总表) ｜ [全量可视化画廊](README.md) ｜ [项目 README (EN)](../../README.md) ｜ [项目 README (中文)](../../README.zh-CN.md)
