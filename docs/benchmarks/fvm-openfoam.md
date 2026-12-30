# FVM 不可压缩流与 OpenFOAM 对标基准报告

> 覆盖 `ex12`：对标 OpenFOAM `simpleFoam`/`pisoFoam`、Ghia (1982) 方腔流、Poiseuille 槽道与 TVD 限制器。
> 返回总览：[README.md](../../README.md) ｜ [交互式可视化画廊 (index.html)](index.html) ｜ [5 层架构蓝图](../architecture-diagram.html)

---

## EX12 · Ghia Re=100 顶盖驱动方腔流、Poiseuille、TVD & OpenFOAM 字典

- **覆盖功能点**：L4 `plugin-fvm`（零 FEM 依赖）：SIMPLE/PISO + Rhie-Chow + TVD + OpenFOAM `0/constant/system`
- **独立可运行 Example**：[`crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs`](../../crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex12_fvm_openfoam_cavity_poiseuille`

![Ghia Re=100 顶盖驱动方腔流、Poiseuille、TVD & OpenFOAM 字典](figures/12_fvm_openfoam_cavity_poiseuille.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D 方腔流 (32×32, Re=100, SIMPLE+Rhie-Chow) + 2D Poiseuille 槽道 (32×24) + 1D 阶跃对流 TVD (Upwind/Minmod/VanLeer) + OpenFOAM 目录算例。 |
| **② 计算结果 (Computed)** | 方腔形成清晰主涡与双下角涡，连续性残差 5.27e-11，零压力棋盘格；TVD 过冲 4.4e-16。 |
| **③ 对标结果 (Reference)** | Ghia, Ghia & Shin (1982) 17点表：u(0.5,y) L2=0.345%，v(x,0.5) L2=3.035%；Poiseuille 解析速度误差 0.237%。 |

---
