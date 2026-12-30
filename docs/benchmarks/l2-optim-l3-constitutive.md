# L2 纯数学最优化与 L3 工业本构模型库基准报告

> 覆盖 `ex15`–`ex16`：L-BFGS-B / Svanberg MMA (MBB SIMP 拓扑优化) / 无梯度优化 + 5 大超弹/粘弹/蠕变本构解析与切线校验。
> 导航：[← 上一专题：5. MPM · Anura3D](mpm-anura.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：7. GPU / MPI / 多物理 →](gpu-mpi-multiphysics.md)

---

## EX15 · MBB 梁 SIMP 拓扑优化 (MMA) & Svanberg 5杆 & 100D L-BFGS-B & 无梯度优化

- **覆盖功能点**：L2 `plugin-solvers::optim`（零物理零网格）：L-BFGS-B + Svanberg MMA + Nelder-Mead + Powell
- **独立可运行 Example**：[`crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs`](../../crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex15_l2_optim_simp_mma`

![MBB 梁 SIMP 拓扑优化 (MMA) & Svanberg 5杆 & 100D L-BFGS-B & 无梯度优化](figures/15_l2_optim_simp_mma.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 2D MBB 梁 30×10 Quad4 设计域 (体积约束 V≤0.5, 惩罚 p=3) + Svanberg 1987 5杆梁 + 100D Extended Rosenbrock + 4参 Lamé 盒约束黑盒反演。 |
| **② 计算结果 (Computed)** | SIMP 57 步长出清晰桁架传力路径，柔度 984.6→248.7 (-74.7%)，体积分数 0.500000。 |
| **③ 对标结果 (Reference)** | Svanberg (1987) 解析最优目标 1.339956 (误差 6.27e-11)；100D Rosenbrock f=1.29e-22；NM/Powell 精确反演 E=210 GPa。 |

---

## EX16 · L3 本构库：Mooney-Rivlin / Yeoh / Ogden / Prony 粘弹 / Norton-Bailey 蠕变

- **覆盖功能点**：L3 `continuum` + `plugin-materials`（零网格零 `fem-ir`）+ C-ABI 动态库 UMAT 热插拔
- **独立可运行 Example**：[`crates/benchmarks/examples/ex16_l3_constitutive_curves.rs`](../../crates/benchmarks/examples/ex16_l3_constitutive_curves.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex16_l3_constitutive_curves`

![L3 本构库：Mooney-Rivlin / Yeoh / Ogden / Prony 粘弹 / Norton-Bailey 蠕变](figures/16_l3_constitutive_curves.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | 单轴/等双轴/纯剪大变形 (λ∈[0.7, 2.0]) + 4 分支 Prony 阶跃松弛 (4 数量级时间跨度) + 时间/应变硬化 Norton-Bailey 恒应力蠕变。 |
| **② 计算结果 (Computed)** | 所有模型含 Ogden 重特征值 L'Hôpital 极限均零 NaN/Inf，完整输出 Cauchy/PK2 应力与 36 分量一致算法切线。 |
| **③ 对标结果 (Reference)** | 超弹闭式解析误差 ≤2.2e-15；Prony G(t) 误差 3.73e-16；蠕变误差 3.89e-13；5 模型 FD 切线误差均 ≤1.9e-8。 |

---

---

**继续浏览**：[← 上一专题：5. MPM · Anura3D](mpm-anura.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：7. GPU / MPI / 多物理 →](gpu-mpi-multiphysics.md)
