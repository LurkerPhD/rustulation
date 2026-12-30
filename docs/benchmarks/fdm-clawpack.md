# FDM 激波捕捉与高阶差分对标 Clawpack / PETSc DMDA 基准报告

> 覆盖 `ex13`：独立 L4 `plugin-fdm`（WENO5-JS + HLL + SSPRK3 + 4阶中心差分 + Crank-Nicolson）黄金考题。
> 导航：[← 上一专题：3. FVM · OpenFOAM](fvm-openfoam.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：5. MPM · Anura3D →](mpm-anura.md)

---

## EX13 · 1D Sod 激波管 (WENO5-JS+HLL) & 4阶 Poisson & 2D 热传导 CN & Burgers

- **覆盖功能点**：L4 独立 `plugin-fdm`（零 FEM/FVM/MPM 依赖）：WENO5-JS + SSPRK3 + 2/4 阶 Stencil + 隐式求解
- **独立可运行 Example**：[`crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs`](../../crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex13_fdm_sod_poisson_heat`

![1D Sod 激波管 (WENO5-JS+HLL) & 4阶 Poisson & 2D 热传导 CN & Burgers](figures/13_fdm_sod_poisson_heat.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 1D 可压缩 Euler Sod 激波管 (γ=1.4, N=200, t=0.2) + 2D Poisson (15/31/63 网格 2/4阶) + 2D 瞬态热传导 Crank-Nicolson + 1D 粘性 Burgers。 |
| **② 计算结果 (Computed)** | 激波、接触间断与膨胀波无振荡捕捉；4阶 Poisson 在 63×63 网格达 1.61e-7 精度（比 2阶高 3 个数量级）。 |
| **③ 对标结果 (Reference)** | 精确黎曼解相对 L1 密度误差 0.496%；Poisson 实测收敛阶 3.90 (理论 4.0) vs 2.00；Burgers L2=8.65e-05。 |

---

---

**继续浏览**：[← 上一专题：3. FVM · OpenFOAM](fvm-openfoam.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：5. MPM · Anura3D →](mpm-anura.md)
