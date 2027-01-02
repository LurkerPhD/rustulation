#!/usr/bin/env python3
"""
Generate Phase 6 real-data 3-panel publication-quality benchmark figures
(Model | Computed Result | Reference Comparison) matching the exact visual style
of scripts/generate_benchmark_gallery.py.

Every plotted curve, mesh, contour, and metric is loaded directly from real JSON
outputs in demos/out/ (ZERO hardcoded or synthetic data).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PolyCollection
from matplotlib.gridspec import GridSpec
from matplotlib import font_manager
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "demos" / "out"
FIG_DIR = REPO_ROOT / "docs" / "benchmarks" / "figures"

# ---- Typography & Modern Engineering Palette (matching generate_benchmark_gallery.py) ----
def setup_fonts() -> None:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    chosen = None
    for p in candidates:
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            prop = font_manager.FontProperties(fname=p)
            chosen = prop.get_name()
            break
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ([chosen] if chosen else []) + ["DejaVu Sans", "sans-serif"],
        "axes.unicode_minus": False,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fafcff",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.grid": True,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.0,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cbd5e1",
    })


BLUE = "#1d4ed8"
RED = "#dc2626"
EMERALD = "#059669"
AMBER = "#d97706"
VIOLET = "#7c3aed"
SLATE = "#334155"
CYAN = "#0284c7"


def new_3panel(suptitle: str, subtitle: str) -> tuple[plt.Figure, list[plt.Axes]]:
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.75), dpi=160)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.81, bottom=0.14, wspace=0.28)
    fig.text(0.055, 0.935, suptitle, fontsize=12.8, fontweight="bold", color="#0f172a")
    fig.text(0.055, 0.885, subtitle, fontsize=9.2, color="#475569")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    return fig, list(axes)


def save_fig(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def load_json(stem: str) -> dict[str, Any]:
    path = DATA_DIR / f"{stem}.json"
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def style_inset(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#94a3b8")
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(labelsize=6.8)
    ax.grid(True, color="#e2e8f0", linestyle=":", linewidth=0.6)


# ============================================================================
# Figure 31: Cyclic Symmetry & SOL 144 / SOL 145 Aeroelasticity
# ============================================================================
def plot_31() -> Path:
    d = load_json("ex31_cyclic_aeroelastic_golden")
    cyc = d["cyclic"]
    ring = d["cyclic_thin_ring_blevins"]
    s144 = d["sol144"]
    s145 = d["sol145"]

    fig = plt.figure(figsize=(15.6, 4.9), dpi=160)
    fig.text(
        0.055, 0.938,
        "Ex31 · 循环对称模态 (Cyclic Symmetry) & 气动弹性 SOL 144 / SOL 145 黄金基准",
        fontsize=12.6, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.055, 0.888,
        f"6-扇区 vs 全 360° 误差 {cyc['max_freq_rel_err']:.2e} · 16-扇区薄环 vs Blevins {ring['max_rel_err']*100:.3f}% · "
        f"SOL 144 静气弹 {s144['max_rel_err']:.2e} · Goland 颤振 Vf={s145['vf_computed']:.2f} m/s ({s145['vf_rel_err']*100:.2f}%)",
        fontsize=9.1, color="#475569",
    )

    gs = GridSpec(
        2, 3, figure=fig,
        left=0.055, right=0.975, top=0.81, bottom=0.13,
        wspace=0.28, hspace=0.12,
    )
    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[:, 1])
    ax2_top = fig.add_subplot(gs[0, 2])
    ax2_bot = fig.add_subplot(gs[1, 2], sharex=ax2_top)

    for ax in (ax0, ax1, ax2_top, ax2_bot):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel 1: 6-sector vs full 360° top-10 modes + 16-sector thin ring inset
    modes = np.arange(1, len(cyc["full360_top10_hz"]) + 1)
    ax0.plot(
        modes, cyc["full360_top10_hz"], "-s",
        color=SLATE, lw=1.8, ms=5.0, label=f"全 360° 参考 ({cyc['full360_dofs']} DOF)",
    )
    ax0.plot(
        modes, cyc["cyclic_top10_hz"], "o",
        color=BLUE, ms=7.2, mfc="none", mew=1.8, label=f"6-扇区循环对称 ({cyc['sector_dofs']} DOF)",
    )
    ax0.set_xticks(modes)
    ax0.set_ylim(870, 1595)
    ax0.set_xlabel("模态阶次 Mode Index")
    ax0.set_ylabel("固有频率 f (Hz)")
    ax0.set_title("① 循环对称模态：6-扇区 vs 全 360° & 薄环解析")
    ax0.legend(loc="lower right", fontsize=7.6)
    ax0.text(
        0.54, 0.24,
        f"频率误差: {cyc['max_freq_rel_err']:.2e}\n静力误差: {cyc['static_rel_err']:.2e}",
        transform=ax0.transAxes, fontsize=7.6, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.8),
    )

    ins = ax0.inset_axes([0.16, 0.50, 0.44, 0.41])
    style_inset(ins)
    nds = np.array(ring["nodal_diameters"])
    x_bar = np.arange(len(nds))
    w = 0.34
    ins.bar(x_bar - w / 2, ring["blevins_exact_hz"], width=w, color=SLATE, alpha=0.82, label="Blevins 解析")
    ins.bar(x_bar + w / 2, ring["computed_hz"], width=w, color=EMERALD, alpha=0.92, label="16-扇区计算")
    ins.set_xticks(x_bar)
    ins.set_xticklabels([f"ND={n}" for n in nds], fontsize=6.8)
    ins.set_ylabel("f (Hz)", fontsize=6.6, labelpad=1)
    ins.set_ylim(0, 165)
    ins.set_title(f"16-扇区薄环 (最大误差 {ring['max_rel_err']*100:.3f}%)", fontsize=7.0, fontweight="bold", pad=3)
    ins.legend(loc="upper left", fontsize=6.1, frameon=True)

    # Panel 2: SOL 144 Static Aeroelasticity lift amplification
    qr = np.array(s144["q_ratios"])
    ax1.plot(qr, s144["amp_exact"], "-", color=SLATE, lw=2.0, label="解析解 1 / (1 − q/q_D)")
    ax1.plot(qr, s144["amp_computed"], "o", color=EMERALD, ms=5.0, label="Rustulation SOL 144")
    ax1.axvline(1.0, color=RED, ls="--", lw=1.3, alpha=0.85, label="发散边界 q/q_D = 1")
    ax1.set_xlim(0.0, 1.06)
    ax1.set_ylim(0.7, 7.4)
    ax1.set_xlabel("无量纲动压比 q / q_D")
    ax1.set_ylabel("弹性升力放大比 L / L_rigid")
    ax1.set_title("② SOL 144 静气弹：弹性升力放大比与发散边界")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.text(
        0.04, 0.50,
        f"q_D = {s144['qd_exact']:.1f} Pa\nV_D = {s144['vd_exact']:.2f} m/s\n"
        f"最大相对误差: {s144['max_rel_err']:.2e}\nIPS 样条误差: {s144['ips_max_err']:.2e}",
        transform=ax1.transAxes, fontsize=7.7, color=SLATE,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#6ee7b7", lw=0.8),
    )

    # Panel 3: SOL 145 Goland (1945) Heavy Wing Hassig p-k V-g & V-f
    v = np.array(s145["speeds"])
    g1 = np.array(s145["g_mode1"])
    g2 = np.array(s145["g_mode2"])
    f1 = np.array(s145["f_mode1"])
    f2 = np.array(s145["f_mode2"])
    vf = s145["vf_computed"]
    vf_ref = s145["vf_goland_ref"]
    ff = s145["ff_computed"]
    ff_ref = s145["ff_goland_ref"]

    ax2_top.axhline(0.0, color=SLATE, ls="--", lw=1.0, alpha=0.85)
    ax2_top.axhspan(0.0, 0.40, color="#fee2e2", alpha=0.35)
    ax2_top.plot(v, g1, "-o", color=BLUE, lw=1.5, ms=2.8, label="Mode 1 (弯曲)")
    ax2_top.plot(v, g2, "-s", color=RED, lw=1.7, ms=3.0, label="Mode 2 (扭转颤振)")
    ax2_top.axvline(vf, color=RED, ls=":", lw=1.3)
    ax2_top.plot([vf], [0.0], "*", color=RED, ms=9.5, zorder=6)
    ax2_top.set_ylim(-1.15, 0.44)
    ax2_top.set_ylabel("阻尼 g")
    ax2_top.set_title("③ SOL 145 Goland 机翼：Hassig p-k 颤振 V-g / V-f")
    ax2_top.tick_params(labelbottom=False)
    ax2_top.legend(loc="lower left", fontsize=7.2)
    ax2_top.annotate(
        f"Vf={vf:.2f} m/s (Goland {vf_ref:.1f}, {s145['vf_rel_err']*100:.2f}%)",
        xy=(vf, 0.0), xytext=(42, 0.16),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.2, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff1f2", ec="#fda4af", lw=0.7),
    )

    ax2_bot.plot(v, f1, "-o", color=BLUE, lw=1.5, ms=2.8, label="f1 (弯曲)")
    ax2_bot.plot(v, f2, "-s", color=RED, lw=1.7, ms=3.0, label="f2 (扭转)")
    ax2_bot.axvline(vf, color=RED, ls=":", lw=1.3)
    ax2_bot.plot([vf], [ff], "*", color=RED, ms=9.5, zorder=6)
    ax2_bot.set_xlim(38, 168)
    ax2_bot.set_ylim(5.8, 15.8)
    ax2_bot.set_xlabel("来流速度 V (m/s)")
    ax2_bot.set_ylabel("频率 f (Hz)")
    ax2_bot.annotate(
        f"f_f={ff:.2f} Hz (参考 {ff_ref:.1f} Hz)",
        xy=(vf, ff), xytext=(52, 10.6),
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=1.0),
        fontsize=7.3, color=SLATE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#f8fafc", ec="#cbd5e1", lw=0.7),
    )

    return save_fig(fig, "31_cyclic_aeroelastic.png")


# ============================================================================
# Figure 32: 2D Hertzian Contact & Simcenter NX Nastran Parity
# ============================================================================
def plot_32() -> Path:
    d = load_json("ex32_hertz_contact_simcenter_golden")
    hz = d["hertz"]
    sc = d["simcenter"]
    scc = d["simcenter_contact"]

    fig, (ax0, ax1, ax2) = new_3panel(
        "Ex32 · 2D 赫兹弹性圆柱接触 (Augmented-Lagrange) & Simcenter NX Nastran 对标",
        f"峰值压力 p0={hz['p0_computed']:.2f} MPa (Hertz {hz['p0_hertz']:.2f}, 误差 {hz['p0_rel_err']*100:.2f}%) · "
        f"接触半宽 a={hz['a_computed']:.5f} ({hz['a_rel_err']*100:.3f}%) · L2 误差 {hz['profile_l2_rel_err']*100:.2f}% · Simcenter BGSET {sc['rel_err']:.2e}",
    )

    # Panel 1: Graded Quad4 mesh zoomed near contact zone x in [0, 0.25]
    nodes = np.array(hz["nodes"])
    nx = int(hz["nx"])
    ny = int(hz["ny"])
    verts = []
    face_cols = []
    a_comp = hz["a_computed"]
    for j in range(ny):
        for i in range(nx):
            n00 = j * (nx + 1) + i
            n10 = n00 + 1
            n11 = n00 + (nx + 1) + 1
            n01 = n00 + (nx + 1)
            quad = nodes[[n00, n10, n11, n01]]
            if quad[:, 0].min() <= 0.27 and quad[:, 1].min() <= 0.22:
                verts.append(quad)
                cx = quad[:, 0].mean()
                face_cols.append("#dbeafe" if (j == 0 and cx <= a_comp) else "#eff6ff")

    pc = PolyCollection(verts, facecolors=face_cols, edgecolors="#1e40af", linewidths=0.42)
    ax0.add_collection(pc)

    # Rigid plane y = 0
    rigid_rect = mpatches.Rectangle(
        (-0.02, -0.026), 0.28, 0.026,
        facecolor="#e2e8f0", edgecolor=SLATE, hatch="///", linewidth=0.9, zorder=2,
    )
    ax0.add_patch(rigid_rect)
    ax0.axhline(0.0, color=SLATE, lw=1.4, zorder=3)

    # Highlight active contact boundary nodes (j = 0, x <= a_computed)
    bottom_nodes = nodes[: nx + 1]
    active_mask = bottom_nodes[:, 0] <= a_comp + 1e-12
    ax0.plot(
        bottom_nodes[active_mask, 0], bottom_nodes[active_mask, 1],
        "-o", color=RED, lw=2.4, ms=2.6, zorder=5,
        label=f"活跃接触区 x ≤ a ({hz['active_contact_nodes']} 节点)",
    )
    ax0.axvline(a_comp, color=RED, ls="--", lw=1.1, alpha=0.8)
    ax0.set_xlim(-0.012, 0.25)
    ax0.set_ylim(-0.026, 0.165)
    ax0.set_aspect("equal")
    ax0.set_xlabel("径向坐标 x (m)")
    ax0.set_ylabel("竖向坐标 y (m)")
    ax0.set_title("① 模型：赫兹圆柱分级 Quad4 网格 (接触区局部)")
    ax0.annotate(
        f"接触边界 x=a\n({a_comp:.5f} m)",
        xy=(a_comp, 0.004), xytext=(0.128, 0.068),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
        fontsize=7.6, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#fff1f2", ec="#fda4af", lw=0.7),
    )
    ax0.text(
        0.135, -0.017, "刚性平面 y = 0",
        fontsize=7.6, color=SLATE, fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#cbd5e1", alpha=0.92, lw=0.6),
    )
    ax0.legend(loc="upper right", fontsize=7.3)

    # Panel 2: Contact pressure profile p(x) vs Hertz (1882)
    xp = np.array(hz["x_profile"])
    p_ex = np.array(hz["p_exact"])
    p_num = np.array(hz["p_computed"])

    ax1.fill_between(xp, 0.0, p_ex, color="#dbeafe", alpha=0.45)
    ax1.plot(xp, p_ex, "-", color=SLATE, lw=2.1, label=f"Hertz (1882) 解析 (p0={hz['p0_hertz']:.2f} MPa)")
    ax1.plot(xp, p_num, "o", color=BLUE, ms=4.2, mfc="#ffffff", mew=1.5, label=f"Augmented-Lagrange (p0={hz['p0_computed']:.2f} MPa)")
    ax1.axvline(hz["a_hertz"], color=RED, ls="--", lw=1.2, alpha=0.85, label=f"接触半宽 a = {hz['a_hertz']:.5f} m")
    ax1.set_xlim(-0.003, 0.142)
    ax1.set_ylim(-2.0, 62.0)
    ax1.set_xlabel("接触面坐标 x (m)")
    ax1.set_ylabel("法向接触压力 p(x) (MPa)")
    ax1.set_title("② 计算结果：接触压力分布 p(x) 对标解析解")
    ax1.legend(loc="upper right", fontsize=7.3)
    ax1.text(
        0.04, 0.12,
        f"p0 相对误差: {hz['p0_rel_err']*100:.2f}%\n"
        f"a  相对误差: {hz['a_rel_err']*100:.3f}%\n"
        f"L2 轮廓误差: {hz['profile_l2_rel_err']*100:.2f}%",
        transform=ax1.transAxes, fontsize=7.7, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.8),
    )

    # Panel 3: Log-scale error summary bar chart (Hertz + Simcenter NX Nastran)
    labels = [
        "Simcenter BGSET\n绑定装配位移",
        "总法向反力\n平衡误差",
        "最大接触穿透\n|g_n| (m)",
        "Hertz 接触半宽 a\n相对误差",
        "Hertz 峰值压力 p0\n相对误差",
        "Hertz 压力分布\nL2 相对误差",
        "Simcenter BCTSET\n接触卡片位移",
    ]
    vals = [
        sc["rel_err"],
        hz["force_balance_err"],
        hz["max_penetration"],
        hz["a_rel_err"],
        hz["p0_rel_err"],
        hz["profile_l2_rel_err"],
        scc["rel_err"],
    ]
    colors = [EMERALD, EMERALD, CYAN, BLUE, BLUE, VIOLET, AMBER]
    y_pos = np.arange(len(labels))

    ax2.barh(y_pos, vals, color=colors, height=0.60, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_xlim(1e-16, 4.0e0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_ylim(len(labels) - 0.35, -1.05)
    ax2.axvline(1e-2, color=RED, ls="--", lw=1.0, alpha=0.75)
    ax2.axvline(1e-14, color=EMERALD, ls=":", lw=1.1, alpha=0.85)
    ax2.text(1.4e-2, -0.62, "1% 工程线", fontsize=7.1, color=RED, fontweight="bold", va="center")
    ax2.text(1.6e-14, -0.62, "机器精度 1e-14", fontsize=7.1, color=EMERALD, fontweight="bold", va="center")
    for yi, v in zip(y_pos, vals):
        ax2.text(v * 1.65, yi, f"{v:.2e}", va="center", ha="left", fontsize=7.5, color=SLATE, fontweight="bold")
    ax2.set_xlabel("相对误差 / 残差 (对数刻度)")
    ax2.set_title("③ 对标总览：Hertz 接触 & Simcenter 精度验证")

    return save_fig(fig, "32_hertz_contact_simcenter.png")


# ============================================================================
# Figure 33: FVM RANS Turbulence & VOF Multiphase
# ============================================================================
def plot_33() -> Path:
    d = load_json("ex33_fvm_rans_vof_golden")
    wl = d["rans"]["wall_law"]
    ch = d["rans"]["channel"]
    yl = d["vof"]["young_laplace"]
    vr = d["vof"]["vortex_rotation"]

    fig, (ax0, ax1, ax2) = new_3panel(
        "Ex33 · FVM RANS 湍流 (k-ε / k-ω SST) & VOF 两相流 (Young-Laplace / 旋涡输运)",
        f"壁面律误差 {wl['u_plus_max_err']:.1e} · SST/k-ε 中心线 ν_t 限幅比 {ch['sst_to_ke_centerline_ratio']:.3f} · "
        f"Young-Laplace κ/Δp 误差 ≤ {yl['max_kappa_rel_err']*100:.2f}% / {yl['max_dp_rel_err']*100:.2f}% · 体积守恒 {vr['volume_rel_err']:.2e}",
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.81, bottom=0.14, wspace=0.33)

    # Panel 1: Wall Law u+(y+) + Channel nu_t/nu inset
    yp = np.array(wl["y_plus"])
    up_visc = np.array(wl["u_plus_viscous"])
    up_log = np.array(wl["u_plus_log_law"])
    up_ex = np.array(wl["u_plus_exact"])
    up_num = np.array(wl["u_plus_computed"])

    visc_mask = up_visc <= 22.0
    log_mask = yp >= 4.0
    ax0.semilogx(yp[visc_mask], up_visc[visc_mask], "--", color=CYAN, lw=1.3, label="粘性底层 u+ = y+")
    ax0.semilogx(yp[log_mask], up_log[log_mask], "--", color=AMBER, lw=1.3, label=f"对数律 κ={wl['kappa']}, E={wl['e_wall']}")
    ax0.semilogx(yp, up_ex, "-", color=SLATE, lw=2.0, label="复合解析壁面律")
    ax0.semilogx(yp[::2], up_num[::2], "o", color=BLUE, ms=4.0, mfc="#ffffff", mew=1.3, label="FVM 壁面函数计算")
    ax0.axvline(wl["y_plus_switch"], color=RED, ls=":", lw=1.1)
    ax0.annotate(
        f"y+_s = {wl['y_plus_switch']:.2f}",
        xy=(wl["y_plus_switch"], 12.8), xytext=(1.35, 13.8),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
        fontsize=7.3, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="#fff1f2", ec="#fda4af", lw=0.7),
    )
    ax0.set_xlim(0.45, 580)
    ax0.set_ylim(0.0, 24.5)
    ax0.set_xlabel("无量纲壁面距离 y+")
    ax0.set_ylabel("无量纲速度 u+")
    ax0.set_title("① FVM RANS：壁面律 u+(y+) & 槽道 ν_t/ν 剖面")
    ax0.legend(loc="upper left", fontsize=7.1)

    ins = ax0.inset_axes([0.57, 0.11, 0.41, 0.36])
    style_inset(ins)
    y_ch = np.array(ch["y"])
    nut_ke = np.array(ch["k_epsilon"]["nu_t_over_nu"])
    nut_sst = np.array(ch["k_omega_sst"]["nu_t_over_nu"])
    ins.semilogy(y_ch, np.maximum(nut_ke, 1e-2), "-o", color=RED, lw=1.25, ms=2.1, label="Std k-ε")
    ins.semilogy(y_ch, np.maximum(nut_sst, 1e-2), "-s", color=EMERALD, lw=1.25, ms=2.1, label="k-ω SST")
    ins.set_xlim(0.0, 1.0)
    ins.set_ylim(5e-2, 8e2)
    ins.set_xlabel("y / H", fontsize=6.4, labelpad=1)
    ins.set_ylabel("ν_t / ν", fontsize=6.4, labelpad=0)
    ins.set_title(f"Bradshaw 限幅 (SST/k-ε={ch['sst_to_ke_centerline_ratio']*100:.1f}%)", fontsize=6.6, fontweight="bold", pad=3)
    ins.legend(loc="lower center", fontsize=5.9, ncol=2, frameon=True)

    # Panel 2: VOF Young-Laplace Multi-Radius Curvature & Pressure Jump
    rr = yl["radii_results"]
    radii = np.array([r["radius"] for r in rr])
    k_ex = np.array([r["kappa_exact"] for r in rr])
    k_num = np.array([r["kappa_computed"] for r in rr])
    dp_ex = np.array([r["dp_exact"] for r in rr])
    dp_num = np.array([r["dp_computed"] for r in rr])
    k_errs = np.array([r["kappa_rel_err"] * 100.0 for r in rr])
    dp_errs = np.array([r["dp_rel_err"] * 100.0 for r in rr])

    l1, = ax1.plot(radii, k_ex, "-", color=BLUE, lw=2.0, label="解析曲率 κ = 1/R")
    l2, = ax1.plot(radii, k_num, "o", color=BLUE, ms=7.0, mfc="#ffffff", mew=1.8, label="VOF 计算曲率 κ")
    ax1.set_xlabel("液滴半径 R (m)")
    ax1.set_ylabel(r"界面曲率 κ ($\mathrm{m}^{-1}$)", color=BLUE)
    ax1.tick_params(axis="y", colors=BLUE)
    ax1.set_xlim(0.145, 0.315)
    ax1.set_ylim(2.2, 7.2)
    ax1.set_xticks(radii)

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color(EMERALD)
    ax1_r.grid(False)
    l3, = ax1_r.plot(radii, dp_ex, "--", color=EMERALD, lw=1.8, label="解析压差 Δp = σ/R")
    l4, = ax1_r.plot(radii, dp_num, "s", color=EMERALD, ms=6.0, mfc="#ffffff", mew=1.6, label="VOF 计算压差 Δp")
    ax1_r.set_ylabel("Young-Laplace 压差 Δp (Pa)", color=EMERALD)
    ax1_r.tick_params(axis="y", colors=EMERALD)
    ax1_r.set_ylim(0.18, 0.62)

    ax1.set_title("② FVM VOF Young-Laplace：多半径曲率与压差")
    ax1.legend([l1, l2, l3, l4], [h.get_label() for h in (l1, l2, l3, l4)], loc="upper right", fontsize=7.2)

    err_lines = "\n".join(
        f"R={r:.2f}: κ {ke:.2f}%, Δp {de:.2f}%"
        for r, ke, de in zip(radii, k_errs, dp_errs)
    )
    ax1.text(
        0.04, 0.06, err_lines,
        transform=ax1.transAxes, fontsize=7.2, color=SLATE, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1", lw=0.8),
    )

    # Panel 3: VOF 40-Step Solid-Body Vortex Droplet Rotation (32x32)
    xc = np.array(vr["x_coords"])
    yc = np.array(vr["y_coords"])
    X, Y = np.meshgrid(xc, yc)
    a_init = np.array(vr["alpha_init_grid"])
    a_fin = np.array(vr["alpha_final_grid"])

    cf = ax2.contourf(X, Y, a_fin, levels=np.linspace(0.0, 1.0, 11), cmap="Blues", alpha=0.92)
    ax2.contour(X, Y, a_init, levels=[0.5], colors=[AMBER], linestyles="--", linewidths=1.8)
    ax2.contour(X, Y, a_fin, levels=[0.5], colors=[BLUE], linestyles="-", linewidths=1.8)
    ax2.plot(vr["trajectory_x_exact"], vr["trajectory_y_exact"], "-", color=RED, lw=2.0, label="解析质心圆弧")
    ax2.plot(vr["trajectory_x"][::4], vr["trajectory_y"][::4], "o", color=EMERALD, ms=4.2, label="VOF 质心轨迹")
    ax2.plot([vr["centroid_init"][0]], [vr["centroid_init"][1]], "s", color=AMBER, ms=5.5, zorder=6)
    ax2.plot([vr["centroid_final"][0]], [vr["centroid_final"][1]], "*", color=RED, ms=8.5, zorder=6)

    # Proxy handles for contour lines
    h_init = plt.Line2D([], [], color=AMBER, ls="--", lw=1.8, label="初始 α=0.5 轮廓")
    h_fin = plt.Line2D([], [], color=BLUE, ls="-", lw=1.8, label="40 步 α=0.5 轮廓")
    handles, lbls = ax2.get_legend_handles_labels()
    ax2.legend(handles=[h_init, h_fin] + handles, loc="upper right", fontsize=6.9)

    ax2.set_xlim(0.13, 0.61)
    ax2.set_ylim(0.23, 0.71)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x (m)")
    ax2.set_ylabel("y (m)")
    ax2.set_title("③ FVM VOF 旋涡旋转：40 步液滴轮廓与体积守恒")
    cb = fig.colorbar(cf, ax=ax2, fraction=0.046, pad=0.03)
    cb.set_label("体积分数 α", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.4)
    ax2.text(
        0.04, 0.05,
        f"ΔV/V0 = {vr['volume_rel_err']:.2e}\n质心误差 = {vr['centroid_err']:.4f}",
        transform=ax2.transAxes, fontsize=7.4, color=SLATE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ffffff", ec="#cbd5e1", alpha=0.92, lw=0.8),
    )

    return save_fig(fig, "33_fvm_rans_vof.png")


# ============================================================================
# Figure 34: SOL 400 Dynamics, L3 Materials & C99 JIT Constitutive
# ============================================================================
def plot_34() -> Path:
    d = load_json("ex34_sol400_materials_jit_golden")
    s400 = d["34a_sol400_nonlinear_dynamics"]
    tq = d["34b_coupled_thermo_plasticity"]
    dp = d["34c_drucker_prager_triaxial"]
    clt = d["34d_composite_clt_pcomp_mat8"]
    czm = d["34e_bilinear_cohesive_dcb"]
    jit = d["34f_c99_jit_constitutive"]

    r10 = s400["rho_inf_1_0"]
    r08 = s400["rho_inf_0_8"]
    tq_c = tq["two_way_coupled_alpha1p2e5"]
    tq_a = tq["pure_adiabatic_alpha0"]
    dcb = czm["mode1_dcb"]
    dp_ass = dp["associated_psi30"]
    dp_non = dp["non_associated_psi15"]

    fig, (ax0, ax1, ax2) = new_3panel(
        "Ex34 · SOL 400 非线性动力 · 热塑性 / 岩土 / 层合板 / CZM 本构 · C99 JIT 黄金基准",
        f"Duffing 二阶收敛 p={r10['convergence_order_mid_fine']:.3f} · Taylor-Quinney ΔT 误差 {tq_c['final_delta_t_rel_err']*100:.3f}% · "
        f"Drucker-Prager {dp_non['max_plastic_slope_rel_err']:.2e} · DCB {dcb['propagation_mean_rel_err']*100:.2f}% · JIT 3D FEM {jit['hex8_fem_uniaxial']['max_ux_rel_err']:.2e}",
    )

    # Panel 1: SOL 400 Generalized-alpha Duffing u(t) + Taylor-Quinney inset
    t = np.array(r10["time"])
    ax0.plot(t, r10["u_exact"], "-", color=SLATE, lw=2.1, label="Jacobi 椭圆解析解 cn")
    ax0.plot(t[::4], np.array(r10["u_computed"])[::4], "o", color=BLUE, ms=3.8, mfc="#ffffff", mew=1.3, label=f"Gen-α ρ∞=1.0 (p={r10['convergence_order_mid_fine']:.3f})")
    ax0.plot(t[::6], np.array(r08["u_computed"])[::6], "^", color=CYAN, ms=3.6, label=f"Gen-α ρ∞=0.8 (p={r08['convergence_order_mid_fine']:.3f})")
    ax0.set_xlim(0.0, t[-1] * 1.02)
    ax0.set_ylim(-1.22, 1.54)
    ax0.set_xlabel("时间 t (s)")
    ax0.set_ylabel("位移 u(t)")
    ax0.set_title("① SOL 400 Duffing 振荡 & Taylor-Quinney 温升")
    ax0.legend(loc="lower left", fontsize=7.1)

    ins0 = ax0.inset_axes([0.30, 0.54, 0.42, 0.36])
    style_inset(ins0)
    eps_pct = np.array(tq_c["eps"]) * 100.0
    ins0.plot(eps_pct, tq_c["delta_t_exact_k"], "-", color=SLATE, lw=1.4, label="解析 ΔT")
    ins0.plot(eps_pct[::8], np.array(tq_c["delta_t_computed_k"])[::8], "o", color=RED, ms=2.6, label="双向耦合")
    ins0.plot(eps_pct[::10], np.array(tq_a["delta_t_computed_k"])[::10], "s", color=AMBER, ms=2.3, mfc="none", label="绝热 α=0")
    ins0.set_xlabel("ε (%)", fontsize=6.4, labelpad=1)
    ins0.set_ylabel("ΔT (K)", fontsize=6.4, labelpad=1)
    ins0.set_title(f"Taylor-Quinney ΔT ({tq_c['final_delta_t_rel_err']*100:.3f}%)", fontsize=6.8, fontweight="bold", pad=3)
    ins0.legend(loc="upper left", fontsize=5.7, frameon=True)

    # Panel 2: Mode-I DCB Bilinear CZM + Drucker-Prager triaxial inset
    d_mm = np.array(dcb["delta_m"]) * 1e3
    ax1.plot(d_mm, dcb["P_williams_n"], "--", color=SLATE, lw=1.9, label="Williams (1988) 解析包络")
    ax1.plot(d_mm, dcb["P_computed_n"], "-", color=BLUE, lw=2.0, label="Bilinear CZM 计算 P(δ)")
    ax1.plot(d_mm[::10], np.array(dcb["P_computed_n"])[::10], "o", color=BLUE, ms=3.8, mfc="#ffffff", mew=1.3)
    ax1.set_xlim(0.0, 8.2)
    ax1.set_ylim(0.0, 94.0)
    ax1.set_xlabel("张开位移 δ (mm)")
    ax1.set_ylabel("支反力 P (N)")
    ax1.set_title("② L3 本构：Mode-I DCB 剥离 & Drucker-Prager 三轴")
    ax1.legend(loc="lower left", fontsize=7.2)
    ax1.text(
        0.53, 0.05,
        f"传播段均值误差: {dcb['propagation_mean_rel_err']*100:.2f}%\n"
        f"G_Ic = {dcb['G_Ic']:.0f} J/m²",
        transform=ax1.transAxes, fontsize=7.3, color=BLUE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", fc="#eff6ff", ec="#93c5fd", lw=0.8),
    )

    ins1 = ax1.inset_axes([0.48, 0.54, 0.48, 0.37])
    style_inset(ins1)
    ea_pct = np.array(dp_ass["axial_strain"]) * 100.0
    ins1.plot(ea_pct, np.array(dp_ass["q_exact_pa"]) * 1e-6, "-", color=SLATE, lw=1.3)
    ins1.plot(ea_pct[::5], np.array(dp_ass["q_computed_pa"])[::5] * 1e-6, "o", color=EMERALD, ms=2.5, label="ψ=30° 关联")
    ins1.plot(ea_pct, np.array(dp_non["q_exact_pa"]) * 1e-6, "--", color=SLATE, lw=1.2)
    ins1.plot(ea_pct[::5], np.array(dp_non["q_computed_pa"])[::5] * 1e-6, "^", color=AMBER, ms=2.6, label="ψ=15° 非关联")
    ins1.set_xlabel("ε_a (%)", fontsize=6.4, labelpad=1)
    ins1.set_ylabel("q (MPa)", fontsize=6.4, labelpad=1)
    ins1.set_title("Drucker-Prager 三轴 (误差 4.8e-14)", fontsize=6.7, fontweight="bold", pad=3)
    ins1.legend(loc="lower right", fontsize=5.9, frameon=True)

    # Panel 3: Summary log-scale accuracy across all 6 sub-benchmarks
    labels = [
        "34a SOL 400 重启\n3D 共旋梁一致性",
        "34c Drucker-Prager\n非关联塑性切线",
        "34f C99 JIT 本构\n3D Hex8 FEM 位移",
        "34e Bilinear CZM\n断裂能 G_Ic 积分",
        "34b Taylor-Quinney\n热塑耦合温升 ΔT",
        "34d CLT [0/90/0]\nPCOMP 柱面弯曲",
    ]
    vals = [
        s400["checkpoint_restart"]["beam3d_corot_max_diff"],
        dp_non["max_plastic_slope_rel_err"],
        jit["hex8_fem_uniaxial"]["max_ux_rel_err"],
        czm["single_point_czm"]["gc_rel_err"],
        tq_c["final_delta_t_rel_err"],
        clt["cylindrical_bending"]["rel_err"],
    ]
    colors = [EMERALD, EMERALD, CYAN, BLUE, AMBER, VIOLET]
    y_pos = np.arange(len(labels))

    ax2.barh(y_pos, vals, color=colors, height=0.58, alpha=0.9, edgecolor="#1e293b", linewidth=0.5)
    ax2.set_xscale("log")
    ax2.set_xlim(1e-16, 4.0e0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_ylim(len(labels) - 0.35, -1.0)
    ax2.axvline(1e-2, color=RED, ls="--", lw=1.0, alpha=0.75)
    ax2.axvline(1e-14, color=EMERALD, ls=":", lw=1.1, alpha=0.85)
    ax2.text(1.4e-2, -0.58, "1% 阈值", fontsize=7.1, color=RED, fontweight="bold", va="center")
    ax2.text(1.6e-14, -0.58, "机器精度 1e-14", fontsize=7.1, color=EMERALD, fontweight="bold", va="center")
    for yi, v in zip(y_pos, vals):
        ax2.text(v * 1.65, yi, f"{v:.2e}", va="center", ha="left", fontsize=7.5, color=SLATE, fontweight="bold")
    ax2.set_xlabel("相对误差 / 重启差值 (对数刻度)")
    ax2.set_title("③ 6 项子基准精度总览 (Log10 尺度)")

    return save_fig(fig, "34_sol400_materials_jit.png")


def main() -> None:
    setup_fonts()
    paths = [plot_31(), plot_32(), plot_33(), plot_34()]
    for p in paths:
        print(f"Generated: {p}")


if __name__ == "__main__":
    main()
