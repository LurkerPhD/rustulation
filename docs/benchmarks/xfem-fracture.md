# 扩展有限元 XFEM 黄金基准专题报告 (`plugin-xfem` · `ex23`)

> 独立的 L4 数值方法插件 [`crates/l4-methods/plugin-xfem/`](../../crates/l4-methods/plugin-xfem/)（与 `plugin-fem` / `plugin-fvm` / `plugin-fdm` / `plugin-mpm` 严格水平零跨依赖隔离），完整实现 **Moës–Dolbow–Belytschko (1999)** 单位分解富集（Heaviside 跳跃 + 4 项裂尖渐近奇异分支）、Level-Set $(\phi, \psi)$ 几何表征、子三角形/子四面体高斯积分、交互积分 ($M$-integral) $K_I/K_{II}$ 提取、Erdogan–Sih 最大环向应力准则零重划裂纹扩展，以及原生 **3D `Hex8` 穿透裂纹体**求解。
> 导航：[返回 README](../../README.md) ｜ [全量 Markdown 画廊](README.md) ｜ [交互式 2D/3D WebGL 画廊](../viz/index.html)

---

## EX23 · 2D/3D XFEM 断裂力学与零重划动态扩展全量验证

- **独立 Example**：[`crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs`](../../crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs)
- **复现命令**：`cargo run --release -p benchmarks --example ex23_xfem_fracture_propagation`
- **交互式 WebGL 场景（GitHub Pages 实时可玩）**：
  - **3D 演示**：[3D Hex8 穿透裂纹实体块（3D 张开滑块 + XYZ 剖切 + ParaView `.vtu`）](../viz/index.html?case=xfem_3d_edge_crack)
  - **2D 扩展动画**：[2D 固定网格 9 步零重划裂纹扩展（10 帧动态拓扑 + 曲线游标联动）](../viz/index.html?case=xfem_2d_crack_propagation)
  - **2D 基准**：[2D SENT 非协调边裂纹（Tada 扫参曲线 + `.vtu`）](../viz/index.html?case=xfem_2d_sent_crack)

![Ex23 2D/3D XFEM Fracture & Propagation](figures/23_xfem_fracture_propagation.png)

### 实测黄金对标指标汇总

| 验证算例 | 模型规模与富集 | Rustulation `plugin-xfem` 实测 | 行业解析基准 | 误差 / 结论 |
|---|---|---|---|---|
| **2D SENT Mode-I 扫参** (`a/W = 0.2..0.5`) | 固定 `24×48` Quad4（裂纹非协调横穿单元内部） | `a/W=0.3`: $K_I=1.590\,\text{MPa}\sqrt{\text{m}}$；`a/W=0.4`: $K_I=2.328\,\text{MPa}\sqrt{\text{m}}$ | Tada–Paris–Irwin 几何因子 $F(a/W)$ | **1.05% – 1.60%**（寄生 $|K_{II}/K_I|<0.02$） |
| **2D 45° Griffith 混合型中心裂纹** | `32×64` Quad4（`16` Heaviside + `8` 裂尖节点） | 弯折角 $\theta_c = -52.79^\circ$；$K_I$ 误差 3.67%，$K_{II}$ 误差 1.39% | Erdogan–Sih 精确 $\theta_c = -53.13^\circ$ | 弯折角绝对误差 **0.34°** |
| **2D 零重划 9 步动态扩展** | 固定 `24×48` Quad4，初始 $35^\circ$ 斜裂纹 | 尖端角 $+35.0^\circ \to +0.01^\circ$；$|K_{II}/K_I|: 0.394 \to 0.0004$ | 线弹性纯 I 型自校正定律 ($K_{II} \to 0$) | **全程零重划 + 全场无穿透** (`min COD > 0`) |
| **3D `Hex8` 穿透边裂纹实体块** | `1.0×2.0×0.4` 结构化 `Hex8`（6885 DOFs，40 Heaviside + 20 前缘节点） | 前缘均值 $K_I=1.5969\,\text{MPa}\sqrt{\text{m}}$；COD $z$-对称误差 `7.35e-06` | 平面应变 Tada $K_I=1.6068\,\text{MPa}\sqrt{\text{m}}$ | 相对误差 **0.62%** |
