# MLS-MPM 大变形弹塑性对标 Anura3D / Taichi 基准报告

> 覆盖 `ex14`：Hu-2018 MLS-MPM + Drucker-Prager 颗粒柱坍塌 (Bui 2008) + 双盘碰撞 + J2 Taylor 撞击杆。
> 导航：[← 上一专题：4. FDM · Clawpack](fdm-clawpack.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：6. L2 最优化 & L3 本构 →](l2-optim-l3-constitutive.md)

---

## EX14 · Bui (2008) 颗粒柱坍塌、双弹性圆盘碰撞 & J2 Taylor 撞击杆

- **覆盖功能点**：L4 `plugin-mpm`（零 FEM/FVM/FDM 依赖）：Hu-2018 MLS-MPM + Drucker-Prager / J2 / Neo-Hookean + Coulomb 摩擦
- **独立可运行 Example**：[`crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs`](../../crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex14_mpm_bui_disks_taylor`

![Bui (2008) 颗粒柱坍塌、双弹性圆盘碰撞 & J2 Taylor 撞击杆](figures/14_mpm_bui_disks_taylor.png)

| 维度 | 实测详情 |
|---|---|
| **① 模型 (Model)** | Bui (2008) 无黏聚干沙柱 (φ=19.8°, 2,048 粒子, t=0.65s) + 双 Neo-Hookean 圆盘对撞 (6,456 粒子) + 2D J2 弹塑性 Taylor 杆高速撞击 (v0=227 m/s)。 |
| **② 计算结果 (Computed)** | 沙柱滑移剪切带清晰、终态动能衰减至峰值 0.0003%；Taylor 杆显著敦粗 (Wf/W0=3.65) 且能量零上跳。 |
| **③ 对标结果 (Reference)** | Bui (2008) 实验区间 L∞/L0∈[2.0, 2.9]，实测 2.159 (质量误差 0.0)；双盘动量守恒误差 2.27e-13。 |

---

---

**继续浏览**：[← 上一专题：4. FDM · Clawpack](fdm-clawpack.md) ｜ [返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 HTML 画廊](index.html) ｜ [下一专题：6. L2 最优化 & L3 本构 →](l2-optim-l3-constitutive.md)
