# 3D 与瞬态多方法黄金基准专题报告 (`ex19`–`ex22`)

> 覆盖全部四大数值方法（FEM / FVM / FDM / MPM）的**真 3D 空间建模 + 多帧瞬态动画**，并全部接入 [交互式 2D/3D WebGL 可视化插件 (`docs/viz/index.html`)](../viz/index.html) 与 ParaView `.vtu`/`.vtp` 下载。
> 导航：[返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 3D WebGL 画廊](../viz/index.html)

---

## EX19 · 3D Hex8 悬臂梁瞬态动力学 (SOL 109/112)、3D 模态 (SOL 103) & 3D 瞬态热冷却 (SOL 159)
- **独立 Example**：[`crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs`](../../crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex19_fem_3d_solid_transient_modal`
- **3D 交互场景**：[3D 瞬态振动](../viz/index.html?case=fem_3d_transient_beam) ｜ [3D 模态振型](../viz/index.html?case=fem_3d_modal_cantilever) ｜ [3D 瞬态热冷却](../viz/index.html?case=fem_3d_thermal_cooling)

![Ex19 3D FEM Transient](figures/19_fem_3d_transient_modal.png)

---

## EX20 · 3D 顶盖驱动立方腔 (SIMPLE+Rhie-Chow)、3D Poiseuille & 瞬态 PISO 启动
- **独立 Example**：[`crates/benchmarks/examples/ex20_fvm_3d_cavity_pipe.rs`](../../crates/benchmarks/examples/ex20_fvm_3d_cavity_pipe.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex20_fvm_3d_cavity_pipe`
- **3D 交互场景**：[3D 顶盖驱动立方腔 + 3D 矢量场](../viz/index.html?case=fvm_3d_cubic_cavity)

![Ex20 3D FVM Cavity](figures/20_fvm_3d_cavity_piso.png)

---

## EX21 · 3D FDM 瞬态热扩散 (StructuredGrid3D Crank-Nicolson) & 3D Poisson 收敛
- **独立 Example**：[`crates/benchmarks/examples/ex21_fdm_3d_heat_poisson.rs`](../../crates/benchmarks/examples/ex21_fdm_3d_heat_poisson.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex21_fdm_3d_heat_poisson`
- **3D 交互场景**：[3D 正交切片瞬态热扩散](../viz/index.html?case=fdm_3d_transient_heat)

![Ex21 3D FDM Heat](figures/21_fdm_3d_heat_poisson.png)

---

## EX22 · 原生 3D MLS-MPM：3D 圆柱沙柱坍塌、3D J2 Taylor 撞击杆 & 3D 弹性双球对撞
- **独立 Example**：[`crates/benchmarks/examples/ex22_mpm_3d_spheres_collapse.rs`](../../crates/benchmarks/examples/ex22_mpm_3d_spheres_collapse.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex22_mpm_3d_spheres_collapse`
- **3D 交互场景**：[3D 沙柱坍塌动画](../viz/index.html?case=mpm_3d_granular_collapse) ｜ [3D Taylor 撞击动画](../viz/index.html?case=mpm_3d_taylor_anvil)

![Ex22 3D MLS-MPM](figures/22_mpm_3d_collapse_taylor.png)
