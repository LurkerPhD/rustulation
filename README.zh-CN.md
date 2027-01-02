<div align="center">

# 仿真锈（Rustulation）

**白盒 · 5 层物理隔离 · 微算子化 · AI-Agent 亲和的现代多方法 CAE 数值计算框架**

*18 个分层 Rust Crate · PyTorch 风格 Python 前端 · 原生 MCP 智能体服务 · 纯静态 2D/3D WebGL 可视化*

<p>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="Cargo.toml"><img src="https://img.shields.io/badge/Rust-2021%20Edition-orange.svg" alt="Rust 2021"></a>
  <a href="docs/PLUGIN_INDEX.md"><img src="https://img.shields.io/badge/Architecture-5--Layer%20Firewall%20(18%20Crates)-2ea44f.svg" alt="5-Layer Firewall"></a>
  <a href="https://lurker.pages.lurker.cn/rustulation/viz/"><img src="https://img.shields.io/badge/Live%20WebGL-37%20Interactive%20Scenes-7952b3.svg" alt="Live WebGL"></a>
  <a href="docs/benchmarks/VERIFICATION_MATRIX.md"><img src="https://img.shields.io/badge/Showcase%20%2B%20Verification-7%20Industrial%20%2B%2033%20Analytical%20(42%2F42)-0969da.svg" alt="7 大型工程 + 33 项解析/商软对标 (42/42 功能点)"></a>
  <a href="crates/l5-apps/mcp"><img src="https://img.shields.io/badge/AI%20Agent-MCP%20JSON--RPC%202.0-111827.svg" alt="MCP Server"></a>
</p>

<p>
  <a href="https://lurker.pages.lurker.cn/rustulation/viz/"><strong>2D/3D WebGL 展厅（37 场景）</strong></a> ·
  <a href="docs/benchmarks/VERIFICATION_MATRIX.md"><strong>全学科 42 项对标总表</strong></a> ·
  <a href="#大规模开源真实工业模型优先展示功能展示--非率定"><strong>大型工程模型展示</strong></a> ·
  <a href="#正确性验证与解析解标准案例ex01ex34"><strong>正确性验证基准</strong></a> ·
  <a href="docs/PLUGIN_INDEX.md"><strong>插件与微算子索引表</strong></a> ·
  <a href="https://lurker.pages.lurker.cn/rustulation/architecture-diagram.html"><strong>5 层架构蓝图</strong></a> ·
  <a href="#快速开始"><strong>快速开始</strong></a>
</p>

</div>

---

**仿真锈（Rustulation）** 是一个基于 Rust 打造、提供 PyTorch 风格 Python API 与 AI-Agent 原生 MCP 控制面的开源白盒 CAE 数值仿真框架。不同于传统黑盒单体商业软件，Rustulation 将 **FEM、FVM、FDM、MLS-MPM 与 2D/3D XFEM** 统一拆解为可自由组合的微算子，并通过物理目录级 **5 层硬防火墙（`L1 → L5`）** 强制保障长期架构洁净与模块复用。

---

## 大规模开源真实工业模型优先展示（功能展示 · 非率定）

> **定位说明**：以下全部为真实公开、**100% 宽松开源协议**（Apache-2.0 / BSD-3-Clause / MIT，零 GPL / 非商用污染）的航空航天与工业工程模型，由仿真锈原生 Rust 求解器端到端算通，**专门作为大规模工程能力展示（不作商业黄金率定）**。上游原始网格不在主仓冗余存储，按需通过 [`scripts/fetch_external_models.py`](scripts/fetch_external_models.py) 拉取并由 [`.github/workflows/nightly-showcase.yml`](.github/workflows/nightly-showcase.yml) 每日定时 CI/CD 自动复跑；解析解与商软 Golden 黄金对标（10 学科 **42/42 功能点**）见 **[全学科 42 项对标总表](docs/benchmarks/VERIFICATION_MATRIX.md)** 与下文 [正确性验证与解析解标准案例](#正确性验证与解析解标准案例ex01ex34)。

![仿真锈大规模开源真实工业模型全链路求解展示](docs/benchmarks/figures/27_open_source_industrial_showcase.png)

👉 **进入在线 3D WebGL 展厅（共 37 场景 · 7 项大型工程置顶）：** **[https://lurker.pages.lurker.cn/rustulation/viz/](https://lurker.pages.lurker.cn/rustulation/viz/)** *（站点门户：[https://lurker.pages.lurker.cn/rustulation/](https://lurker.pages.lurker.cn/rustulation/) · 本地：[`docs/viz/index.html`](docs/viz/index.html)）*

| 序号 | 真实开源工程模型（上游协议） | 网格规模与工程特征 | 仿真锈原生实测求解 | 在线 3D 交互 |
| :--- | :--- | :--- | :--- | :--- |
| **01** | **NASA uCRM-9 客机机翼盒段**（`smdogroup/tacs`，**Apache-2.0**） | **23,738 节点 · 25,055 `CQUADR` · 142,428 DOFs**（242 组蒙皮/翼梁/翼肋） | `SOL 101` **1.69 s**（残差 `1.2e-16`）· `SOL 103` **14.84 s**（`f1 = 1.68 Hz`） | [**3D 实时交互**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_01_nasa_ucrm9_wingbox) |
| **02** | **NASA N2A 翼身融合客机（BWB）**（`pyNastran`，**BSD-3-Clause**） | **10,135 节点 · 9,424 单元 · 53,696 DOFs**（63 组 `PCOMP` 复材铺层、153 `RBE2`、`CBAR`） | `SOL 103` **2.33 s**（`f = 2.62, 5.18, 11.65, 15.77 Hz`） | [**3D 模态动画**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_02_nasa_bwb_aircraft) |
| **03** | **NASA iSat 展开态航天器卫星**（`pyNastran`，**BSD-3-Clause**） | **5,367 节点 · 5,427 单元 · 32,202 DOFs**（73 组 `CORD2R`、790 `CBAR`、96 `CBUSH`、`CHEXA`） | 无约束自由 `SOL 103` **4.04 s**（6 阶 0Hz 刚体 + `0.92, 1.59, 2.46 Hz`） | [**在轨模态 3D**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_03_nasa_isat_spacecraft) |
| **04** | **MIT/GE SimJEB 航空发动机支架**（`simjeb`，**MIT**） | **31,236 三角面真实 CAD `.obj`** → **9,104 Ti-6Al-4V J2 粒子**（`260 m/s` 撞击） | 3D MLS-MPM **2.09 s**（487 步，峰值塑性应变 `κ = 1.23`） | [**3D 撞击动画**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_04_simjeb_bracket_mpm) |
| **05** | **工业氧气瓶支撑结构 `W1000BOstat`**（`pyNastran`，**BSD-3-Clause**） | **6,375 节点 · 38,167 DOFs**（5,740 壳、508 `CELAS2`、`RBE2`/`RBE3`、三向 `GRAV`） | `SOL 101`（3 工况复用分解）**0.68 s**（残差 `1.9e-18`） | [**3D 实时交互**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_05_industrial_support) |
| **06** | **3D 紧固件拼接机翼盒段**（`pyNastran`，**BSD-3-Clause**） | **2,675 节点 · 16,050 DOFs**（2,464 `CQUAD4`、193 `CBUSH`、1,632 `PLOAD4`、`CORD2C/S`） | `SOL 101` **0.14 s**（残差 `1.5e-17`） | [**3D 实时交互**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_06_stitched_wingbox) |
| **07** | **真实 CAD 非结构 `Tet4` 三维 XFEM 与固连接触**（`contact.bdf`，**BSD-3-Clause**） | **1,137 真实 CAD `Tet4` + 414 `CQUAD4`**（`BCTABLE IGLUE=1 → *TIE` + 3D XFEM 断裂） | 固连 `SOL 101` **0.03 s**（残差 `1.0e-18`）· 3D XFEM **0.03 s** | [**透视裂纹 3D**](https://lurker.pages.lurker.cn/rustulation/viz/?case=ind_07_cad_tet4_xfem) |

<details>
<summary><strong>展开其余 30 项解析解、多方法与非线性验证 WebGL 交互场景（精选直达）</strong></summary>

| 领域分类 | 在线可交互 WebGL 场景直达 |
| :--- | :--- |
| **非结构 2D/3D XFEM** | [**2D 非结构 `Tri3` 带圆孔板 (7帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_unstructured_holed_plate) · [**3D 曲面 `Tet4` 圆柱体压剪接触 (透视)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_tet4_cylinder) · [**3D 曲面带孔 `Hex8` 实体 (6帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_holed_solid) |
| **XFEM 断裂与摩擦接触** | [**2D 压剪摩擦接触 S 形翼裂纹 (8帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_wing_crack_contact) · [**3D 压剪摩擦接触翼裂纹 (6帧透视)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_wing_crack_contact) · [**3D 增量加载 $K_{Ic}$ 起裂软化 (12帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_incremental_kic) · [**3D 非平面 I+II+III 螺旋扭转 (7帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_twisting_mixed_mode) · [**3D 半椭圆弯曲前缘扩展 (7帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_semi_elliptical_growth) · [**2D 零重划动态扩展 (10帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_crack_propagation) |
| **3D FEM 与非线性结构** | [**3D 悬臂梁瞬态振动 (`SOL 109`, 41帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_transient_beam) · [**3D Scordelis-Lo 曲壳屋顶**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_scordelis_shell) · [**Crisfield Riks 弧长翻转失稳**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_2d_riks_snapthrough) |
| **3D FVM / FDM / MPM** | [**3D 顶盖驱动立方腔流 + 矢量场**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fvm_3d_cubic_cavity) · [**3D 瞬态热扩散 (25帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=fdm_3d_transient_heat) · [**3D MLS-MPM 圆柱沙柱坍塌 (25帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=mpm_3d_granular_collapse) · [**3D Taylor 撞击杆 (25帧)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=mpm_3d_taylor_anvil) |
| **L2 纯数学拓扑优化** | [**2D MBB 梁 SIMP 拓扑优化 (Svanberg MMA)**](https://lurker.pages.lurker.cn/rustulation/viz/?case=l2_2d_mbb_simp_topology) |

</details>

---

## 核心差异化优势（vs 传统黑盒 CAE）

| 能力维度 | 传统黑盒单体 CAE | 仿真锈（Rustulation） |
| :--- | :--- | :--- |
| **求解序列（`SOL 101–112`）** | 封闭编译黑盒，难以插桩或二次开发 | **PyTorch 风格白盒微算子编排**（`sol_101.py` .. `sol_112.py`），支持即时执行、图追踪并一键冻结为无 Python 纯 Rust 工作流 |
| **长期架构可控性** | 迭代后跨模块耦合失控、重复造轮子 | **5 层物理目录防火墙**（`crates/l1-foundation/` .. `crates/l5-apps/`）+ 每层独立 `gate.py` + 门禁防漂移的 [`docs/PLUGIN_INDEX.md`](docs/PLUGIN_INDEX.md) |
| **多方法共底座复用** | 每种数值方法各自维护孤岛代码 | **FEM / FVM / FDM / MLS-MPM / 2D·3D XFEM** 在 L4 严格水平隔离，统一复用 L3 无网格物理本构（含 `continuum::interface` 接触/摩擦/内聚力律）与 L2 求解/优化引擎 |
| **状态分支与增量复用** | 参数扫参反复全量拷贝网格与重分解 | **Git 风格 `SnapshotTree`**（`Arc<MeshIR>` 零拷贝共享 + 符号/数值 3 阶段分解缓存复用，实测提速 **8.2×**） |
| **AI-Agent 亲和自愈** | 报错仅输出原始日志，需人工排障 | **原生 MCP JSON-RPC 2.0 服务（`rustulation-mcp`）**：求解失败时在只读分叉上自动试算探针，直接返回经验证的下一步修复 Tool 方案 |
| **开源协议与硬件中立** | 商业授权绑定与闭源求解器依赖 | **Apache-2.0 纯净开源**，`--no-default-features` 零第三方商业求解器洁净编译；按需插拔 Vulkan GPU（**9.4×** 加速）、MPI、MKL PARDISO 与 MUMPS |

---

## 5 层物理目录架构与硬门禁

![仿真锈 5 层微算子架构与硬门禁全景图](docs/architecture-diagram.png)

所有 Crate 严格按层级放入物理目录，只允许向同层或下层依赖（`layer(dep) <= layer(crate)`）；L4 各数值方法插件之间严格水平零交叉依赖。

| 物理层级 | 目录 | Crate 列表（共 18 个） | 独立硬门禁 |
| :--- | :--- | :--- | :--- |
| **L5 · 应用与交互层** | `crates/l5-apps/` | `py-sdk`、`mcp`、`plugin-tui`、`plugin-viz` | [`crates/l5-apps/gate.py`](crates/l5-apps/gate.py)（`mcp` 禁碰 `plugin_*`、`tui`/`viz` 仅 `kernel`、Python DAG 无环） |
| **L4 · 数值方法与编排层** | `crates/l4-methods/` | `fem-ir`、`plugin-fem`、`plugin-fvm`、`plugin-fdm`、`plugin-mpm`、`plugin-xfem`、`deck`、`plugin-io`、`control` | [`crates/l4-methods/gate.py`](crates/l4-methods/gate.py)（**FEM / FVM / FDM / MPM / XFEM 严格水平零互引**） |
| **L3 · 无网格物理层** | `crates/l3-physics/` | `continuum` *（张量 + `interface` Signorini/Coulomb/CZM 界面律）*、`plugin-materials` | [`crates/l3-physics/gate.py`](crates/l3-physics/gate.py)（零网格、零单元、零 `fem-ir`） |
| **L2 · 纯数学与求解层** | `crates/l2-math/` | `kits` *（CSC、`ExprIR`、`TimeStepper`、`transfer`）*、`plugin-solvers` *（直接/Krylov/AMG/特征值/非线性/L-BFGS-B·MMA/GPU/MPI）* | [`crates/l2-math/gate.py`](crates/l2-math/gate.py)（零 `continuum`/`fem-ir`、`--no-default-features` 洁净） |
| **L1 · 通用微内核底座** | `crates/l1-foundation/` | `kernel` | [`crates/l1-foundation/gate.py`](crates/l1-foundation/gate.py)（0 workspace 依赖、外部依赖 ≤4、零领域术语） |

**核心架构文档：**
- **[自动校验插件与微算子索引表 (`docs/PLUGIN_INDEX.md`)](docs/PLUGIN_INDEX.md)** — 全量 18 个 Crate、公开模块、体/界面本构清单与 49 个已注册 `WorkflowOperator`（提交门禁自动防漂移）。
- **[完整架构设计书 (`docs/architecture.md`)](docs/architecture.md)** · **[在线交互架构蓝图](https://lurker.pages.lurker.cn/rustulation/architecture-diagram.html)** · **[求解器插件接入指南 (`docs/solver-plugins.md`)](docs/solver-plugins.md)**

---

## 快速开始

### 环境要求
- **Rust** stable 工具链（`cargo` / `rustc`，Edition 2021）
- **Python 3.10+** + `numpy` / `pytest` *（可选，用于 Python SDK 与 7 大场景演示）*

### 1. 克隆仓库并验证 5 层架构门禁与核心测试

```bash
git clone <repo-url> rustulation
cd rustulation

# 5 层架构硬门禁 + Python DAG + PLUGIN_INDEX.md 防漂移检查（<0.2s）
python3 scripts/check_arch_invariants.py

# 全量 Rust 单元测试与黄金基准测试
RUSTFLAGS="-D warnings" cargo test --locked --workspace
```

### 2. 直接运行独立输入文件算例（`examples/cases/`）

标准工程模型均以**独立可读的 `.bdf` / `.inp` / OpenFOAM 输入文件**存放在 [`examples/cases/`](examples/cases/) 下，可直接交给无 Python 依赖的 `rustulation` CLI 求解：

```bash
# 3D C3D8 悬臂梁静力（.inp）
cargo run --release -p control --bin rustulation -- run examples/cases/01_cantilever_solid_static.inp

# 3D NASTRAN CQUAD4 壳板弯曲（.bdf, SOL 101）
cargo run --release -p control --bin rustulation -- run examples/cases/02_plate_shell_bending.bdf

# 3D 预应力钛合金驱动轴（*INITIAL CONDITIONS, TYPE=STRESS + DCOUP3D 扭转）
cargo run --release -p control --bin rustulation -- run examples/cases/05_prestressed_dcoup3d_shaft.inp
```

### 3. PyTorch 风格 Python SDK 与二次开发短脚本（`examples/python/`）

编译一次 PyO3 扩展 `_rustulation.so`，即可用接近 PyTorch 的简洁语法（`rl.load`、`model.solve()`、`K @ u`、`2.0 * K - K`、`np.asarray(fb)`、`with model.branch(...)`、`res.save(".op2"|".json"|".vtu")`、`rl.xfem`）驱动输入文件或编写 15–30 行自定义求解器：

```bash
PYO3_PYTHON=$(which python3) cargo build --release --manifest-path crates/l5-apps/py-sdk/Cargo.toml
cp crates/l5-apps/py-sdk/target/release/lib_rustulation.so \
   crates/l5-apps/py-sdk/python/rustulation/_rustulation.so

PYTHONPATH=crates/l5-apps/py-sdk/python python3 -c "
import numpy as np, rustulation as rl

# 1. 自动识别 .inp / .bdf / OpenFOAM 目录，两行完成求解与导出
model = rl.load('examples/cases/01_cantilever_solid_static.inp')
res = model.solve()
res.save('demos/out/cantilever.op2')       # 支持二进制 .op2 / .vtu / 3D WebGL .json

# 2. 白盒二次开发：原生稀疏矩阵/向量运算符，零 StateBag 样板代码
K, f, rec = model.assemble()
u = rl.F.solve(K, f, solver='auto')
print('相对残差:', float(np.linalg.norm(f - K @ u) / np.linalg.norm(f)))

# 3. 零拷贝事务分支扫参（退出上下文自动回滚基线）
with model.branch('titanium') as m:
    m.set_material('MAT1', E=114e9)
    print('钛合金最大位移 (mm):', m.solve().max_disp * 1e3)
"
```

[`examples/python/`](examples/python/) 中的极简二次开发脚本（全部纳入 CI 回归）：
- [`01_whitebox_custom_solver.py`](examples/python/01_whitebox_custom_solver.py) — `K, f, rec = model.assemble()`、`K @ u` 残差校验与 `.op2`/WebGL 导出
- [`02_branch_design_sweep.py`](examples/python/02_branch_design_sweep.py) — `with model.branch(...) as m:` 零拷贝多材料方案扫参
- [`03_custom_newton_nonlinear.py`](examples/python/03_custom_newton_nonlinear.py) — 10 行 Python 自定义 J2 塑性全牛顿求解循环
- [`04_explicit_forming_implicit_springback.py`](examples/python/04_explicit_forming_implicit_springback.py) — 显式中心差分成型 → 无损隐式弹塑性回弹
- [`05_xfem_fracture_and_propagation.py`](examples/python/05_xfem_fracture_and_propagation.py) — 2D/3D XFEM 应力强度因子与零重划裂纹扩展（`rl.xfem`）
- [`06_openfoam_fvm_fem_coupling.py`](examples/python/06_openfoam_fvm_fem_coupling.py) — OpenFOAM FVM 腔流 → 零 IPC 跨网格传场 → FEM 与 `rl.geo` 几何圈选
- [`07_sol400_dynamics_thermo_and_km.py`](examples/python/07_sol400_dynamics_thermo_and_km.py) — 白盒 `(K, M)` 组装、`SOL 400` 非线性隐式动力学 + 无损断点续算、热-塑双向耦合与 3D XFEM 接触/扩展

运行全量 Python SDK 与示例回归测试（93 项）及 7 大差异化场景现场脚本：

```bash
pytest -q crates/l5-apps/py-sdk/tests
python3 demos/run_all.py
```

*（底层 Rust 数学正确性回归与性能基准位于 `crates/benchmarks/examples/ex01..ex34`，可通过 `cargo run --release -p benchmarks --example <name>` 运行。）*

### 4. 启动 AI-Agent 原生 MCP 服务（`rustulation-mcp`）

```bash
cargo run --release -p mcp --bin rustulation-mcp
```

当模型缺少约束出现刚体奇异、或迭代求解不收敛时，`rustulation-mcp` 会在只读分叉状态上执行受限试算探针，直接向调用它的 Agent 返回经验证可执行的下一步修复 Tool 参数。

---

## 代表性算例可视化精选

> 以下所有三联图均由真实求解器 JSON 输出自动绘制（**① 模型 ｜ ② 计算结果 ｜ ③ 解析解/行业标准对标**）。完整 33 项验证图集与 42/42 功能点详单请查看 **[全学科 42 项对标总表](docs/benchmarks/VERIFICATION_MATRIX.md)**、**[全量 Markdown 画廊](docs/benchmarks/README.md)** 或 **[在线交互画廊](https://lurker.pages.lurker.cn/rustulation/benchmarks/index.html)**。

### 1. 非结构 2D (`Tri3` 圆孔板) 与 3D (`Tet4` 圆柱体 / 带孔 `Hex8`) XFEM (`ex26`)
![Ex26 Unstructured 2D/3D XFEM](docs/benchmarks/figures/26_xfem_unstructured_meshes.png)

### 2. 2D/3D 压剪摩擦接触 XFEM：防穿透库仑滑移/自锁与翼裂纹扩展 (`ex25`)
![Ex25 2D/3D Compressive Wing Crack Contact](docs/benchmarks/figures/25_xfem_wing_crack_contact.png)

### 3. 3D 显式曲面 XFEM：增量 $K_{Ic}$ 软化、I+II+III 螺旋扭转与半椭圆弯曲前缘 (`ex24`)
![Ex24 3D XFEM Crack Propagation](docs/benchmarks/figures/24_xfem_3d_crack_propagation.png)

### 4. 2D/3D 扩展有限元 XFEM：零重划 9 步裂纹扩展与 3D Hex8 穿透裂纹 (`ex23`)
![Ex23 2D/3D XFEM](docs/benchmarks/figures/23_xfem_fracture_propagation.png)

### 5. FEM 非线性屈曲后路径：Crisfield Riks 弧长法 (`ex08`)
![Ex08 Riks](docs/benchmarks/figures/08_fem_riks_arc_length.png)

### 6. FEM 二阶曲壳：CQUAD8 Scordelis-Lo 筒壳屋顶与 CTRIA6 (`ex02`)
![Ex02 Curved Shells](docs/benchmarks/figures/02_fem_curved_shells.png)

### 7. FVM 对标 OpenFOAM：Ghia (1982) Re=100 顶盖驱动方腔流 (`ex12`)
![Ex12 FVM Ghia](docs/benchmarks/figures/12_fvm_openfoam_cavity_poiseuille.png)

### 8. FDM 对标 Clawpack：1D Sod 激波管 WENO5-JS 与 4 阶 Poisson (`ex13`)
![Ex13 FDM Sod](docs/benchmarks/figures/13_fdm_sod_poisson_heat.png)

### 9. MLS-MPM 对标 Anura3D：Bui (2008) 沙柱坍塌与 J2 Taylor 撞击杆 (`ex14`)
![Ex14 MPM Bui](docs/benchmarks/figures/14_mpm_bui_disks_taylor.png)

### 10. L2 最优化与 L3 工业本构库：MBB SIMP 拓扑优化 (`ex15`) 与超弹/粘弹/蠕变 (`ex16`)
![Ex15 L2 Optim SIMP](docs/benchmarks/figures/15_l2_optim_simp_mma.png)
![Ex16 L3 Constitutive](docs/benchmarks/figures/16_l3_constitutive_curves.png)

### 11. 103k-DOF RX 9070 Vulkan GPU 与 3 阶段分解复用加速 (`ex17`)
![Ex17 GPU Scaling](docs/benchmarks/figures/17_gpu_mpi_solver_scaling.png)

---

## 正确性验证与解析解标准案例（`EX01`–`EX34`）

> 👉 **[全学科 42 项对标总表 (`docs/benchmarks/VERIFICATION_MATRIX.md`)](docs/benchmarks/VERIFICATION_MATRIX.md)** — **7 大型工程 + 33 项解析/商软对标（10 学科 · 42/42 核心功能点 · 18 Crate 全覆盖）**

上述[大规模开源工业模型](#大规模开源真实工业模型优先展示功能展示--非率定)（`EX27`，7 项真实开源工程模型）负责展示工程规模与端到端能力，下面 **33 项解析解与商软 Golden 黄金验证套件**（`EX01`–`EX26`, `EX28`–`EX34`）则作为仿真锈的**数学正确性验证套件**（对标弹性/断裂/流体闭式解析解、NAFEMS、MSC/Simcenter NASTRAN、Abaqus、OpenFOAM、Clawpack、Anura3D）：

| 编号 | 领域 / 对标标准 | 基准算例与专题报告 | 独立可运行 Example | 核心实测精度 / 性能 | 三联图 & 在线交互 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **EX01** | FEM 静力与壳/梁/约束 | [Lamé 厚壁圆筒 & Kirsch 圆孔板 (`SOL 101`)](docs/benchmarks/fem-statics-shells.md) | [`ex01_fem_lame_kirsch.rs`](crates/benchmarks/examples/ex01_fem_lame_kirsch.rs) | **Kt 误差 0.164%** | [三联图](docs/benchmarks/figures/01_fem_lame_kirsch.png) |
| **EX02** | FEM 静力与壳/梁/约束 | [CQUAD8 Scordelis-Lo 筒壳屋顶 & CTRIA6 简支板](docs/benchmarks/fem-statics-shells.md) | [`ex02_fem_curved_shells.rs`](crates/benchmarks/examples/ex02_fem_curved_shells.rs) | **筒壳误差 0.293%** | [三联图](docs/benchmarks/figures/02_fem_curved_shells.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_scordelis_shell) |
| **EX03** | FEM 静力与壳/梁/约束 | [CBEAM / PBEAM 非零中性轴/剪心偏置悬臂梁](docs/benchmarks/fem-statics-shells.md) | [`ex03_fem_offset_beam.rs`](crates/benchmarks/examples/ex03_fem_offset_beam.rs) | **解析误差 4.6e-12** | [三联图](docs/benchmarks/figures/03_fem_offset_beam.png) |
| **EX04** | FEM 静力与壳/梁/约束 | [SUPORT / SUPORT1 自由体惯性释放 (Inertia Relief)](docs/benchmarks/fem-statics-shells.md) | [`ex04_fem_inertia_relief.rs`](crates/benchmarks/examples/ex04_fem_inertia_relief.rs) | **弯矩误差 1.6e-13** | [三联图](docs/benchmarks/figures/04_fem_inertia_relief.png) |
| **EX05** | FEM 静力与壳/梁/约束 | [异构非匹配网格 `*TIE` (Wohlmuth 对偶 Mortar) & `*COUPLING`](docs/benchmarks/fem-statics-shells.md) | [`ex05_fem_tie_coupling.rs`](crates/benchmarks/examples/ex05_fem_tie_coupling.rs) | **片试验误差 3.4e-15** | [三联图](docs/benchmarks/figures/05_fem_tie_coupling.png) |
| **EX06** | FEM 动力学与非线性 | [SOL 103 模态、SOL 105 欧拉屈曲 & Craig-Bampton CMS 超单元](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex06_fem_modal_buckling_cms.rs`](crates/benchmarks/examples/ex06_fem_modal_buckling_cms.rs) | **DOF -94.0% / 误差 0.10%** | [三联图](docs/benchmarks/figures/06_fem_modal_buckling_cms.png) |
| **EX07** | FEM 动力学与非线性 | [SOL 108/111 频响分析 (FRF) & SOL 109/112 瞬态动力学](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex07_fem_dynamics_frf_transient.rs`](crates/benchmarks/examples/ex07_fem_dynamics_frf_transient.rs) | **FRF 误差 3.0e-16** | [三联图](docs/benchmarks/figures/07_fem_dynamics_frf_transient.png) |
| **EX08** | FEM 动力学与非线性 | [Crisfield Riks 弧长法 (Von Mises 浅桁架跳跃失稳)](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex08_fem_riks_arc_length.rs`](crates/benchmarks/examples/ex08_fem_riks_arc_length.rs) | **全路径误差 2.7e-11** | [三联图](docs/benchmarks/figures/08_fem_riks_arc_length.png) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_2d_riks_snapthrough) |
| **EX09** | FEM 动力学与非线性 | [面-面 Mortar 接触、螺栓预紧 & 生死单元 (`*MODEL CHANGE`)](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex09_fem_mortar_pretension_birthdeath.rs`](crates/benchmarks/examples/ex09_fem_mortar_pretension_birthdeath.rs) | **Mortar 误差 2.3e-14** | [三联图](docs/benchmarks/figures/09_fem_mortar_pretension_birthdeath.png) |
| **EX10** | FEM 动力学与非线性 | [SOL 153 稳态热传导、SOL 159 瞬态冷却 & 热-力耦合](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex10_fem_thermal_coupled.rs`](crates/benchmarks/examples/ex10_fem_thermal_coupled.rs) | **热应力误差 1.2e-16** | [三联图](docs/benchmarks/figures/10_fem_thermal_coupled.png) |
| **EX11** | FEM 动力学与非线性 | [外部 Rust `ElementKernel` + `ElementRegistry` 自定义非线性单元](docs/benchmarks/fem-dynamics-nonlinear.md) | [`ex11_custom_element_kernel.rs`](crates/benchmarks/examples/ex11_custom_element_kernel.rs) | **解析根误差 3.6e-14** | [三联图](docs/benchmarks/figures/11_custom_element_kernel.png) |
| **EX12** | FVM 对标 OpenFOAM | [Ghia Re=100 顶盖驱动方腔流、Poiseuille、TVD & OpenFOAM 字典](docs/benchmarks/fvm-openfoam.md) | [`ex12_fvm_openfoam_cavity_poiseuille.rs`](crates/benchmarks/examples/ex12_fvm_openfoam_cavity_poiseuille.rs) | **Ghia u L2 = 0.35%** | [三联图](docs/benchmarks/figures/12_fvm_openfoam_cavity_poiseuille.png) |
| **EX13** | FDM 对标 Clawpack | [1D Sod 激波管 (WENO5-JS+HLL)、4阶 Poisson、2D 热传导 CN](docs/benchmarks/fdm-clawpack.md) | [`ex13_fdm_sod_poisson_heat.rs`](crates/benchmarks/examples/ex13_fdm_sod_poisson_heat.rs) | **Sod 0.50% / 4阶 3.90** | [三联图](docs/benchmarks/figures/13_fdm_sod_poisson_heat.png) |
| **EX14** | MPM 对标 Anura3D | [Bui (2008) 颗粒柱坍塌、双弹性圆盘碰撞 & J2 Taylor 撞击杆](docs/benchmarks/mpm-anura.md) | [`ex14_mpm_bui_disks_taylor.rs`](crates/benchmarks/examples/ex14_mpm_bui_disks_taylor.rs) | **Bui L∞/L0 = 2.16** | [三联图](docs/benchmarks/figures/14_mpm_bui_disks_taylor.png) |
| **EX15** | L2 最优化 | [MBB 梁 SIMP 拓扑优化 (MMA)、Svanberg 5杆 & 100D L-BFGS-B](docs/benchmarks/l2-optim-l3-constitutive.md) | [`ex15_l2_optim_simp_mma.rs`](crates/benchmarks/examples/ex15_l2_optim_simp_mma.rs) | **柔度 -74.7%** | [三联图](docs/benchmarks/figures/15_l2_optim_simp_mma.png) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=l2_2d_mbb_simp_topology) |
| **EX16** | L3 工业本构库 | [Mooney-Rivlin / Yeoh / Ogden / Prony 粘弹 / Norton-Bailey 蠕变](docs/benchmarks/l2-optim-l3-constitutive.md) | [`ex16_l3_constitutive_curves.rs`](crates/benchmarks/examples/ex16_l3_constitutive_curves.rs) | **解析误差 1e-15** | [三联图](docs/benchmarks/figures/16_l3_constitutive_curves.png) |
| **EX17** | GPU / MPI / 缓存 | [103k-DOF RX 9070 Vulkan GPU & 3阶段分解复用 & `solver.auto`](docs/benchmarks/gpu-mpi-multiphysics.md) | [`ex17_gpu_mpi_solver_scaling.rs`](crates/benchmarks/examples/ex17_gpu_mpi_solver_scaling.rs) | **GPU 9.4× / 复用 8.2×** | [三联图](docs/benchmarks/figures/17_gpu_mpi_solver_scaling.png) |
| **EX18** | 多物理 Python SDK | [FVM×FEM 耦合 + `rl.geo` 圈选积分 + `rl.optim/mpm/fdm` + 自 Profile](docs/benchmarks/gpu-mpi-multiphysics.md) | [`ex18_multimethod_geo_mcp.py`](examples/python/ex18_multimethod_geo_mcp.py) | **耦合 0.93% / 积分 0.0** | [三联图](docs/benchmarks/figures/18_multiphysics_geo_mcp_profiler.png) |
| **EX19** | **3D & 瞬态 · FEM** | [3D Hex8 悬臂梁瞬态 (`SOL 109/112`)、3D 模态 (`SOL 103`) & 3D 冷却](docs/benchmarks/3d-transient-showcase.md) | [`ex19_fem_3d_solid_transient_modal.rs`](crates/benchmarks/examples/ex19_fem_3d_solid_transient_modal.rs) | **109/112 0.0024% · 热 0.65%** | [三联图](docs/benchmarks/figures/19_fem_3d_transient_modal.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fem_3d_transient_beam) |
| **EX20** | **3D & 瞬态 · FVM** | [3D 顶盖驱动立方腔 (`12³ SIMPLE`)、3D Poiseuille & 瞬态 `PISO`](docs/benchmarks/3d-transient-showcase.md) | [`ex20_fvm_3d_cavity_pipe.rs`](crates/benchmarks/examples/ex20_fvm_3d_cavity_pipe.rs) | **连续 8.6e-9 · PISO 0.22%** | [三联图](docs/benchmarks/figures/20_fvm_3d_cavity_piso.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fvm_3d_cubic_cavity) |
| **EX21** | **3D & 瞬态 · FDM** | [3D 瞬态热扩散 (`Crank-Nicolson` 25帧) & 3D Poisson 收敛](docs/benchmarks/3d-transient-showcase.md) | [`ex21_fdm_3d_heat_poisson.rs`](crates/benchmarks/examples/ex21_fdm_3d_heat_poisson.rs) | **CN 0.28% · 3D 收敛阶 2.01** | [三联图](docs/benchmarks/figures/21_fdm_3d_heat_poisson.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=fdm_3d_transient_heat) |
| **EX22** | **3D & 瞬态 · MPM** | [原生 3D MLS-MPM：圆柱沙柱坍塌、J2 Taylor 撞击杆 & 弹性双球对撞](docs/benchmarks/3d-transient-showcase.md) | [`ex22_mpm_3d_spheres_collapse.rs`](crates/benchmarks/examples/ex22_mpm_3d_spheres_collapse.rs) | **R/R0=1.78 (对称 4.4e-15)** | [三联图](docs/benchmarks/figures/22_mpm_3d_collapse_taylor.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=mpm_3d_granular_collapse) |
| **EX23** | **2D/3D · XFEM 断裂** | [2D SENT 非协调裂纹、45° 混合型弯折、9 步零重划 & 3D Hex8 穿透裂纹](docs/benchmarks/xfem-fracture.md) | [`ex23_xfem_fracture_propagation.rs`](crates/benchmarks/examples/ex23_xfem_fracture_propagation.rs) | **Tada 1.48% · 3D 0.62% · 0.34°** | [三联图](docs/benchmarks/figures/23_xfem_fracture_propagation.png) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_edge_crack) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_crack_propagation) |
| **EX24** | **3D · XFEM 扩展** | [3D 显式曲面扩展：增量 $K_{Ic}$ 软化、I+II+III 扭转、半椭圆 & Sneddon](docs/benchmarks/xfem-fracture.md) | [`ex24_xfem_3d_crack_propagation.rs`](crates/benchmarks/examples/ex24_xfem_3d_crack_propagation.rs) | **NR 0.92% · Sneddon 5.9% · 软化 -56%** | [三联图](docs/benchmarks/figures/24_xfem_3d_crack_propagation.png) · [3D 软化](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_incremental_kic) · [3D 扭转](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_twisting_mixed_mode) |
| **EX25** | **2D/3D · XFEM 接触** | [压剪摩擦接触 XFEM：防穿透库仑滑移/自锁 & 2D/3D 单轴受压翼裂纹](docs/benchmarks/xfem-fracture.md) | [`ex25_xfem_wing_crack_contact.rs`](crates/benchmarks/examples/ex25_xfem_wing_crack_contact.rs) | **μ=0.3 误差 1.86% · 起裂 70.5°** | [三联图](docs/benchmarks/figures/25_xfem_wing_crack_contact.png) · [2D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_wing_crack_contact) · [3D](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_wing_crack_contact) |
| **EX26** | **2D/3D · 非结构 XFEM** | [任意非结构 `Tri3`/`Quad4`/`Tet4`/`Hex8`：圆孔板裂纹偏转、曲面 `Tet4` 圆柱压剪接触 & 3D 带孔实体](docs/benchmarks/xfem-fracture.md) | [`ex26_xfem_unstructured_meshes.rs`](crates/benchmarks/examples/ex26_xfem_unstructured_meshes.rs) | **混合 1.72% · Tet4 5.83% · 穿透 4.8e-10** | [三联图](docs/benchmarks/figures/26_xfem_unstructured_meshes.png) · [2D 圆孔](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_2d_unstructured_holed_plate) · [3D 圆柱](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_tet4_cylinder) · [3D 带孔](https://lurker.pages.lurker.cn/rustulation/viz/?case=xfem_3d_unstructured_holed_solid) |
| **EX28** | **3D · `NLGEOM` 大变形三支柱** | **解耦大变形三大支柱**：`SO(3)` 共旋 3D 壳/梁 360° 卷圆（Euler 弹性杆）、柱面薄壳 Riks 弧长屈曲跳变（Sabir–Lock）& 3D 乘法分解有限应变 J2 塑性颈缩（`F = Fᵉ·Fᵖ`，Simo 1992）+ 全族 `Wedge6`/`Wedge15`/`Pyramid5` 实体 | [`ex28_large_deformation_nlgeom.rs`](crates/benchmarks/examples/ex28_large_deformation_nlgeom.rs) | **360° 闭合误差 0.000% · 临界载荷 2.23 kN · det(Fᵖ)=1.000** | [三联图](docs/benchmarks/figures/28_large_deformation_nlgeom.png) · [360° 卷圆动画](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex28_shell_rollup_360) · [柱壳跳变 Riks](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex28_shell_snap_through_riks) · [3D 有限应变 J2](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex28_finite_j2_necking_bar) |
| **EX29** | **3D · `SOL 400` 动力学 / 热-力耦合 / OP2** | **真非线性隐式动力学（`Generalized-α`）**、JSON 无损断点续算、热-力双向耦合（Taylor–Quinney 塑性生热 + 热膨胀反馈）与 NASTRAN 二进制 `.op2` 导出 | [`ex29_nonlinear_dynamics_coupled_thermo.rs`](crates/benchmarks/examples/ex29_nonlinear_dynamics_coupled_thermo.rs) | **摆幅 34% L · 续算误差 8.1e-14 · 温升 +20.3 K · OP2 PASS** | [三联图](docs/benchmarks/figures/29_nonlinear_dynamics_thermo_op2.png) · [SOL 400 大摆动](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex29_nonlinear_dynamic_shell_swing) · [热-力耦合颈缩](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex29_coupled_thermo_plastic_bar) |
| **EX30** | **3D · 显隐式回弹 / 初始应力 / DCOUP3D** | **显式中心差分塑性成型 → 无损隐式弹塑性回弹**、`*INITIAL CONDITIONS, TYPE=STRESS` 初始残余应力几何刚度硬化与 Abaqus `DCOUP3D` 分布耦合扭转 | [`ex30_prestress_explicit_springback.rs`](crates/benchmarks/examples/ex30_prestress_explicit_springback.rs) | **回弹 55.4% (残差 2.3e-12) · 扭矩 3.0e-14 · 模态 0.0003%** | [双联图](docs/benchmarks/figures/30_prestress_explicit_springback.png) · [显式成型→隐式回弹](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex30_explicit_forming_implicit_springback) · [预应力 DCOUP3D 轴](https://lurker.pages.lurker.cn/rustulation/viz/?case=ex30_prestressed_dcoup3d_torsion) |
| **EX31** | **FEM · 循环对称 & 气动弹性 (`SOL 114/115/144/145`)** | [6 扇区 vs 全 360° 环、Blevins 薄圆环、`SOL 144` 发散配平、Goland (1945) `SOL 145` `p-k` 颤振 & `SPLINE1` IPS](docs/benchmarks/VERIFICATION_MATRIX.md#2-结构动力学屈曲循环对称与气动弹性fem-sol-1031051081121141151441456-项) | [`ex31_cyclic_aeroelastic_golden.rs`](crates/benchmarks/examples/ex31_cyclic_aeroelastic_golden.rs) | **循环 2.8e-15 · 薄环 0.20% · Goland 颤振 0.11%** | [三联图](docs/benchmarks/figures/31_cyclic_aeroelastic.png) |
| **EX32** | **FEM · Hertz 接触 & Simcenter 卡片** | [2D Hertz (1882) 弹性圆柱接触（Abaqus 1.1.10）& Simcenter NX `BGSET`/`BGADD`/`BGPARM`/`BCTADD`/`BCTPARM`/`BLSEG`](docs/benchmarks/VERIFICATION_MATRIX.md#3-非线性固体力学接触大变形显隐式与热-力耦合fem-sol-106153159400--explicit9-项) | [`ex32_hertz_contact_simcenter_golden.rs`](crates/benchmarks/examples/ex32_hertz_contact_simcenter_golden.rs) | **p0 0.17% · a 0.03% · L2 0.39% · BGSET 1.3e-15** | [三联图](docs/benchmarks/figures/32_hertz_contact_simcenter.png) |
| **EX33** | **FVM · RANS 湍流 & VOF 两相流 (OpenFOAM)** | [Standard `k-ε` / Menter `k-ω SST` + 壁面律 (`simpleFoam`) & VOF Young–Laplace CSF + 涡旋旋转 (`interFoam`)](docs/benchmarks/VERIFICATION_MATRIX.md#5-计算流体力学fvm--对标-openfoam4-项) | [`ex33_fvm_rans_vof_golden.rs`](crates/benchmarks/examples/ex33_fvm_rans_vof_golden.rs) | **壁面律 0.0 · 压跳 ≤0.10% · 体积守恒 4.9e-16** | [三联图](docs/benchmarks/figures/33_fvm_rans_vof.png) |
| **EX34** | **多物理 · `SOL 400`/热-塑/DP/复材 CLT/CZM/C99 JIT** | [Duffing `Generalized-α`、Taylor–Quinney 热-塑耦合、Drucker–Prager 三轴、Pagano `[0/90/0]` `PCOMP`、双线性 CZM/DCB & C99 准 JIT `Hex8`](docs/benchmarks/VERIFICATION_MATRIX.md) | [`ex34_sol400_materials_jit_golden.rs`](crates/benchmarks/examples/ex34_sol400_materials_jit_golden.rs) | **阶 2.00 · TQ 0.17% · DP 8e-16 · CLT 0.43% · DCB 0.67% · JIT 2.5e-13** | [三联图](docs/benchmarks/figures/34_sol400_materials_jit.png) |

### 专题基准报告直达
0. **[全学科 42 项核心功能解析解与商软 Golden 对标总表 (`VERIFICATION_MATRIX.md`)](docs/benchmarks/VERIFICATION_MATRIX.md)** · **[全量 33 项 Markdown 可视化画廊](docs/benchmarks/README.md)**
1. [2D/3D 扩展有限元 XFEM 断裂、动态扩展与压剪摩擦接触 (`ex23`–`ex25`)](docs/benchmarks/xfem-fracture.md)
2. [3D 与瞬态多方法专题 (`ex19`–`ex22`)](docs/benchmarks/3d-transient-showcase.md)
3. [FEM 静力、二阶曲壳、偏置梁、惯性释放与非匹配绑定 (`ex01`–`ex05`)](docs/benchmarks/fem-statics-shells.md)
4. [FEM 模态/屈曲/CMS、频响瞬态、Riks 弧长、Mortar 接触、热-力耦合与自定义单元 (`ex06`–`ex11`)](docs/benchmarks/fem-dynamics-nonlinear.md)
5. [FVM 不可压缩流对标 OpenFOAM (`ex12`)](docs/benchmarks/fvm-openfoam.md)
6. [FDM 激波与高阶差分对标 Clawpack / PETSc DMDA (`ex13`)](docs/benchmarks/fdm-clawpack.md)
7. [MLS-MPM 大变形对标 Anura3D / Taichi (`ex14`)](docs/benchmarks/mpm-anura.md)
8. [L2 纯数学最优化 (L-BFGS-B / MMA / SIMP) 与 L3 工业本构库 (`ex15`–`ex16`)](docs/benchmarks/l2-optim-l3-constitutive.md)
9. [GPU / MPI / 多物理 Python SDK 与 7 大差异化场景 (`ex17`–`ex18`)](docs/benchmarks/gpu-mpi-multiphysics.md)

---

## 全量验证与二次开发规范

```bash
# 1. 5 层架构硬门禁 + Python DAG + PLUGIN_INDEX.md 同步检查（<0.2s）
python3 scripts/check_arch_invariants.py

# 2. 编译期防火墙、M0 门禁与零第三方商业求解器洁净检查
RUSTFLAGS="-D warnings" cargo test --locked -p benchmarks --test m0_gates
RUSTFLAGS="-D warnings" cargo check --locked -p plugin-solvers --no-default-features

# 3. 全量 Rust 测试与 MCP 失败自愈探针测试
RUSTFLAGS="-D warnings" cargo test --locked --workspace

# 4. Python SDK 回归（93 passed）与 7 大差异化场景
pytest -q crates/l5-apps/py-sdk/tests
python3 demos/run_all.py

# 5. 4 进程持久化 MPI 验证
bash scripts/run_mpi_verify.sh

# 6. 重新生成插件索引 / 基准画廊 / 交互 WebGL 站点
python3 scripts/gen_plugin_index.py
python3 scripts/generate_benchmark_gallery.py --run-examples
python3 scripts/build_viz_site.py
```

### 贡献与 AI-Agent 协作约定
- 新增任何求解器、本构模型、接触/界面律或数值方法前，请先查阅 **[`AGENTS.md`](AGENTS.md)** 与 **[`docs/PLUGIN_INDEX.md`](docs/PLUGIN_INDEX.md)**，优先复用 L1–L4 已有能力，禁止跨层耦合与重复造轮子。
- 严禁绕过 `.githooks/pre-commit` 与 `.githooks/pre-push`（禁止 `--no-verify`）。
- 增删 Crate、公开模块（`pub mod`）、本构或 `WorkflowOperator` 后，请运行 `python3 scripts/gen_plugin_index.py` 同步更新索引表。

---

## 在线站点、历史归档与开源协议

- **在线门户与 3D WebGL 展厅：** [https://lurker.pages.lurker.cn/rustulation/](https://lurker.pages.lurker.cn/rustulation/) *（本地预览：`python3 -m http.server -d docs 8080`）*
- **历史代码归档：** 2020 年旧版历史代码已归档至 git tag `legacy-2020` 与分支 `archive/legacy-2020`。
- **开源协议：** 本项目采用 **[Apache License 2.0](LICENSE)** 开源。
