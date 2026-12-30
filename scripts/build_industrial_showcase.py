#!/usr/bin/env python3
"""
Build the 7 flagship Large-Scale Open-Source Industrial Showcase WebGL scenes (`docs/viz/scenes/ind_*.json`)
and 2x3 overview PNG (`docs/benchmarks/figures/27_open_source_industrial_showcase.png`) from real Rustulation
solver output (`/tmp/gallery_data/ex27_open_source_industrial_showcase.json`).

Prepends the 7 Industrial Showcase scenes to the TOP of `docs/viz/scenes/manifest.json` so large-scale
real engineering capability demos appear FIRST, while small/analytical benchmarks remain cleanly organized
below as correctness verification.
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
VIZ_SCENES = REPO_ROOT / "docs" / "viz" / "scenes"
FIG_DIR = REPO_ROOT / "docs" / "benchmarks" / "figures"
DATA_PATH = Path("/tmp/gallery_data/ex27_open_source_industrial_showcase.json")


def r4(v: float) -> float:
    return round(float(v), 4)


def r5(v: float) -> float:
    return round(float(v), 5)


def extract_feature_edges(
    verts: list[list[float]],
    tris: list[list[int]],
    extra_lines: list[list[int]] | None = None,
    crease_deg: float = 22.0,
) -> list[list[int]]:
    """Extract crisp CAD boundary + sharp-crease feature edges plus any 1D beam segments."""
    v_arr = np.asarray(verts, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int64)
    edge_tris: dict[tuple[int, int], list[int]] = defaultdict(list)
    normals = np.zeros((len(t_arr), 3), dtype=np.float64)
    if len(t_arr) > 0:
        p0 = v_arr[t_arr[:, 0]]
        p1 = v_arr[t_arr[:, 1]]
        p2 = v_arr[t_arr[:, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        nl = np.linalg.norm(n, axis=1, keepdims=True)
        normals = np.divide(n, np.maximum(nl, 1e-18))
        for ti, (a, b, c) in enumerate(tris):
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edge_tris[key].append(ti)

    cos_thr = math.cos(math.radians(crease_deg))
    out: set[tuple[int, int]] = set()
    for (u, v), tlist in edge_tris.items():
        if len(tlist) != 2:
            out.add((u, v))
        else:
            dot = float(np.dot(normals[tlist[0]], normals[tlist[1]]))
            if abs(dot) < cos_thr:
                out.add((u, v))
    if extra_lines:
        for a, b in extra_lines:
            out.add((a, b) if a < b else (b, a))
    return [[a, b] for (a, b) in sorted(out)]


def normalize_mode_disp(verts: list[list[float]], disps: list[list[float]], target_frac: float = 0.085) -> list[list[float]]:
    v = np.asarray(verts, dtype=np.float64)
    d = np.asarray(disps, dtype=np.float64)
    span = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    dmax = float(np.linalg.norm(d, axis=1).max()) if len(d) else 1.0
    if dmax < 1e-18 or span < 1e-18:
        return disps
    scale = (target_frac * span) / dmax
    return [[r5(x * scale), r5(y * scale), r5(z * scale)] for x, y, z in disps]


def scalar_range(vals: list[float], p_hi: float = 99.5) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    mn = float(np.min(arr)) if len(arr) else 0.0
    mx = float(np.percentile(arr, p_hi)) if len(arr) else 1.0
    if mx <= mn + 1e-12:
        mx = mn + 1e-6
    return r4(mn), r4(mx)


def build_scenes(data: dict[str, Any]) -> list[dict[str, Any]]:
    VIZ_SCENES.mkdir(parents=True, exist_ok=True)
    scenes: list[dict[str, Any]] = []

    # 1. NASA uCRM-9 Airliner Wingbox (142,428 DOFs — SOL 101 + SOL 103)
    uc = data["nasa_ucrm9"]
    uc_edges = extract_feature_edges(uc["vertices"], uc["triangles"], crease_deg=24.0)
    mn_u, mx_u = scalar_range(uc["u_mag"], 100.0)
    mn_m1, mx_m1 = scalar_range(uc["mode1_u_mag"], 100.0)
    uc_m1_disp = normalize_mode_disp(uc["vertices"], uc["mode1_displacements"], 0.09)
    scenes.append({
        "id": "ind_01_nasa_ucrm9_wingbox",
        "title": "大型工程 01 · NASA uCRM-9 客机机翼盒段 (142,428 DOFs · SOL 101/103)",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": False,
        "summary": {
            "model": f"NASA uCRM-9 宽体客机机翼盒段 (Apache-2.0, smdogroup/tacs)：{uc['num_nodes']:,} 节点、{uc['num_elems']:,} 个 CQUADR 壳单元 (242 组蒙皮/翼梁/翼肋属性)，总规模 {uc['num_dofs']:,} 自由度。",
            "computed": f"SOL 101 均布升力静力求解耗时 {uc['sol101_time_s']:.2f}s (翼尖挠度 {uc['max_disp_m']:.2f} m，后向误差 {uc['backward_error']:.2e})；SOL 103 前 6 阶固有频率 {[round(f, 2) for f in uc['frequencies_hz']]} Hz ({uc['sol103_time_s']:.1f}s)。",
            "reference": "【大规模工程功能展示 / 非率定】来源：NASA CRM / smdogroup/tacs (Apache-2.0)，无商业黄金率定依赖，用于验证十万级自由度工业壳体端到端求解能力。",
            "badge": f"14.2万 DOF · SOL101 {uc['sol101_time_s']:.2f}s · f1={uc['frequencies_hz'][0]:.2f}Hz",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "mesh": {
            "vertices": uc["vertices"],
            "triangles": uc["triangles"],
            "edges": uc_edges,
            "scalar_fields": [
                {"name": "SOL 101 静力位移模 |u|", "unit": "m", "min": mn_u, "max": mx_u, "frames": [uc["u_mag"]]},
                {"name": f"SOL 103 1阶弯振幅值 ({uc['frequencies_hz'][0]:.2f}Hz)", "unit": "-", "min": mn_m1, "max": mx_m1, "frames": [uc["mode1_u_mag"]]},
            ],
            "disp_frames": [uc["displacements"]],
            "is_modal": False,
            "frame_times": [0.0],
            "time_unit": "s",
        },
        "loads": uc.get("loads"),
        "curves": [{
            "title": "NASA uCRM-9 机翼盒段前 6 阶固有频率 (SOL 103)",
            "x_label": "模态阶次", "y_label": "频率 (Hz)", "y_log": False,
            "series": [{
                "name": "SOL 103 计算频率 (142,428 DOFs)",
                "x": [float(i + 1) for i in range(len(uc["frequencies_hz"]))],
                "y": uc["frequencies_hz"],
                "style": "line", "color": "#2563eb",
            }],
            "frame_cursor_x": [],
        }],
    })

    # 2. NASA N2A Blended Wing Body Aircraft (53,696 DOFs, 63 PCOMP composites — SOL 103 Modal Animation)
    bwb = data["nasa_bwb"]
    bwb_edges = extract_feature_edges(bwb["vertices"], bwb["triangles"], bwb.get("lines"), crease_deg=24.0)
    bwb_disp = normalize_mode_disp(bwb["vertices"], bwb["displacements"], 0.11)
    mn_b, mx_b = scalar_range(bwb["u_mag"], 99.5)
    bwb_el_freqs = [f for f in bwb["frequencies_hz"] if f > 0.1]
    scenes.append({
        "id": "ind_02_nasa_bwb_aircraft",
        "title": f"大型工程 02 · NASA N2A 翼身融合客机复材模态动画 ({bwb['num_dofs']:,} DOFs · 63 PCOMP)",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": True,
        "summary": {
            "model": f"NASA N2A Blended Wing Body 翼身融合客机 (BSD-3-Clause, pyNastran)：{bwb['num_nodes']:,} 节点、{bwb['num_elems']:,} 单元，含 63 组 PCOMP 复合材料层合板、153 个 RBE2 刚体耦合、CBAR 梁与 CONM2 集中质量。",
            "computed": f"SOL 103 块 Lanczos 模态求解仅耗时 {bwb['sol103_time_s']:.2f}s，弹性模态频率 {[round(f, 2) for f in bwb_el_freqs]} Hz，当前展示第 {bwb['animated_mode_index']} 阶 ({bwb['animated_freq_hz']:.2f} Hz) 机翼弯曲振型动画。",
            "reference": "【大规模工程功能展示 / 非率定】来源：NASA N2A BWB / SteveDoyle2/pyNastran (BSD-3-Clause)，展示复材 PCOMP + RBE2 + 自由-对称混合整机模态能力。",
            "badge": f"5.4万 DOF · 63 PCOMP · {bwb['sol103_time_s']:.2f}s",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "mesh": {
            "vertices": bwb["vertices"],
            "triangles": bwb["triangles"],
            "edges": bwb_edges,
            "scalar_fields": [
                {"name": f"第 {bwb['animated_mode_index']} 阶模态幅值 ({bwb['animated_freq_hz']:.2f}Hz)", "unit": "-", "min": mn_b, "max": mx_b, "frames": [bwb["u_mag"]]},
            ],
            "disp_frames": [bwb_disp],
            "is_modal": True,
            "frame_times": [0.0],
            "time_unit": "rad",
        },
        "loads": bwb.get("loads"),
        "curves": [{
            "title": "NASA N2A BWB 弹性固有频率谱 (Hz)",
            "x_label": "弹性模态阶次", "y_label": "频率 (Hz)", "y_log": False,
            "series": [{
                "name": "SOL 103 复材整机频率",
                "x": [float(i + 1) for i in range(len(bwb_el_freqs))],
                "y": bwb_el_freqs,
                "style": "line", "color": "#059669",
            }],
            "frame_cursor_x": [],
        }],
    })

    # 3. NASA iSat Deployed Spacecraft (32,202 DOFs, 73 CORD2R, Free-Free SOL 103 Modal Animation)
    isat = data["nasa_isat"]
    isat_edges = extract_feature_edges(isat["vertices"], isat["triangles"], isat.get("lines"), crease_deg=24.0)
    isat_disp = normalize_mode_disp(isat["vertices"], isat["displacements"], 0.12)
    mn_i, mx_i = scalar_range(isat["u_mag"], 99.5)
    isat_el = [f for f in isat["frequencies_hz"] if f > 0.1]
    scenes.append({
        "id": "ind_03_nasa_isat_spacecraft",
        "title": f"大型工程 03 · NASA iSat 展开态航天器卫星自由模态 ({isat['num_dofs']:,} DOFs · 73 CORD2R)",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": True,
        "summary": {
            "model": f"NASA iSat 展开态卫星 (BSD-3-Clause, pyNastran)：{isat['num_nodes']:,} 节点、{isat['num_elems']:,} 单元 (4,580 CQUAD4 + 790 CBAR 桁架杆 + 96 CBUSH + 73 局部坐标系 CORD2R + 43 RBE2 + CHEXA)。",
            "computed": f"无约束在轨自由-自由 SOL 103 耗时 {isat['sol103_time_s']:.2f}s，精准分离全部 6 阶 0 Hz 刚体模态并提取太阳翼/展开臂弹性振型 {[round(f, 2) for f in isat_el]} Hz。",
            "reference": "【大规模工程功能展示 / 非率定】来源：NASA iSat / SteveDoyle2/pyNastran (BSD-3-Clause)，展示多局部坐标系、梁壳体耦合与无约束航天器模态能力。",
            "badge": f"3.2万 DOF · 6刚体+弹性 · f1={isat['animated_freq_hz']:.2f}Hz",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "mesh": {
            "vertices": isat["vertices"],
            "triangles": isat["triangles"],
            "edges": isat_edges,
            "scalar_fields": [
                {"name": f"1阶展开弹性模态 ({isat['animated_freq_hz']:.2f}Hz)", "unit": "-", "min": mn_i, "max": mx_i, "frames": [isat["u_mag"]]},
            ],
            "disp_frames": [isat_disp],
            "is_modal": True,
            "frame_times": [0.0],
            "time_unit": "rad",
        },
        "curves": [{
            "title": "NASA iSat 在轨弹性固有频率 (剔除 6 阶 0Hz 刚体模态)",
            "x_label": "弹性模态阶次", "y_label": "频率 (Hz)", "y_log": False,
            "series": [{
                "name": "SOL 103 自由模态频率",
                "x": [float(i + 1) for i in range(len(isat_el))],
                "y": isat_el,
                "style": "line", "color": "#7c3aed",
            }],
            "frame_cursor_x": [],
        }],
    })

    # 4. MIT/GE SimJEB Jet Engine Bracket — 3D MLS-MPM High-Speed Elastoplastic Impact
    mpm = data["simjeb_bracket_mpm"]
    p0 = np.asarray(mpm["frames"][0]["positions"], dtype=np.float64)
    bmin = p0.min(axis=0); bmax = p0.max(axis=0)
    bounds = [
        [r4(bmin[0] - 0.02), 0.0, r4(bmin[2] - 0.02)],
        [r4(bmax[0] + 0.02), r4(bmax[1] + 0.02), r4(bmax[2] + 0.02)],
    ]
    scenes.append({
        "id": "ind_04_simjeb_bracket_mpm",
        "title": f"大型工程 04 · MIT/GE 航发支架 3D MLS-MPM 高速弹塑性撞击 ({mpm['num_particles']:,} 粒子 · 23帧)",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": True,
        "summary": {
            "model": f"MIT/GE SimJEB 航空发动机支架真实 CAD 表面 (MIT License, {mpm['obj_triangles']:,} 三角面)，经射线体素化生成 {mpm['num_particles']:,} 个 Ti-6Al-4V J2 弹塑性粒子，以 {mpm['impact_velocity_mps']:.0f} m/s 高速撞击刚性砧面。",
            "computed": f"3D Hu-2018 MLS-MPM 显式推进 {mpm['total_steps']} 步仅耗时 {mpm['solve_time_s']:.2f}s，底部螺栓耳片发生显著塑性屈服压溃 (峰值等效塑性应变 κ={mpm['peak_plastic_strain']:.2f})。",
            "reference": "【大规模工程功能展示 / 非率定】来源：MIT/GE SimJEB (simjeb/simjeb.github.io, MIT License)，展示任意封闭 CAD 几何直接体素化并执行 3D 有限变形弹塑性撞击能力。",
            "badge": f"3D MPM CAD · {mpm['num_particles']:,} 粒子 · {mpm['solve_time_s']:.2f}s",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "particles": {
            "radius": 0.0028,
            "frame_times": mpm["frame_times_ms"],
            "time_unit": "ms",
            "frames": mpm["frames"],
            "scalar_name": "等效塑性应变 κ",
            "scalar_unit": "-",
            "scalar_min": 0.0,
            "scalar_max": r4(max(0.5, min(mpm["peak_plastic_strain"] * 0.85, 1.5))),
            "bounds": bounds,
        },
        "loads": mpm.get("loads"),
        "curves": [
            {
                "title": "航发支架撞击动能演化 KE(t)",
                "x_label": "时间 t (ms)", "y_label": "动能 KE (J)", "y_log": False,
                "series": [{"name": "3D MLS-MPM 动能", "x": mpm["frame_times_ms"], "y": mpm["ke_history"], "style": "line", "color": "#dc2626"}],
                "frame_cursor_x": mpm["frame_times_ms"],
            },
            {
                "title": "峰值等效塑性应变 κ_max(t)",
                "x_label": "时间 t (ms)", "y_label": "κ_max", "y_log": False,
                "series": [{"name": "J2 塑性累积", "x": mpm["frame_times_ms"], "y": mpm["max_kappa_history"], "style": "line", "color": "#d97706"}],
                "frame_cursor_x": mpm["frame_times_ms"],
            },
        ],
    })

    # 5. Industrial Oxygen-Bottle Support Structure W1000BOstat (38,167 DOFs, 3-axis GRAV)
    sup = data["industrial_support"]
    sup_edges = extract_feature_edges(sup["vertices"], sup["triangles"], sup.get("lines"), crease_deg=24.0)
    mn_s, mx_s = scalar_range(sup["u_mag"], 100.0)
    scenes.append({
        "id": "ind_05_industrial_support",
        "title": f"大型工程 05 · 工业氧气瓶支撑结构 W1000BOstat ({sup['num_dofs']:,} DOFs · 三向重力)",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": False,
        "summary": {
            "model": f"工业氧气瓶支撑支架 (BSD-3-Clause, pyNastran)：{sup['num_nodes']:,} 节点、5,740 壳单元 + 508 CELAS2 弹簧 + 11 RBE2 + 4 RBE3 + CBAR，三向重力工况 (3 Subcases)。",
            "computed": f"SOL 101 复用刚度分解一次性求解全部 {sup['num_subcases']} 个重力工况仅耗时 {sup['sol101_time_s']:.2f}s，最大位移 {sup['max_disp']:.4f}，后向残差 {sup['backward_error']:.2e}。",
            "reference": "【大规模工程功能展示 / 非率定】来源：SteveDoyle2/pyNastran (BSD-3-Clause)，零报错无损直读真实工业 NASTRAN 模型并完成多工况分解复用。",
            "badge": f"3.8万 DOF · 3工况 {sup['sol101_time_s']:.2f}s · 残差 {sup['backward_error']:.1e}",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "mesh": {
            "vertices": sup["vertices"],
            "triangles": sup["triangles"],
            "edges": sup_edges,
            "scalar_fields": [
                {"name": "位移模 |u| (工况2)", "unit": "mm", "min": mn_s, "max": mx_s, "frames": [sup["u_mag"]]},
            ],
            "disp_frames": [sup["displacements"]],
            "is_modal": False,
            "frame_times": [0.0],
            "time_unit": "s",
        },
        "loads": sup.get("loads"),
        "curves": [],
    })

    # 6. Stitched 3D Aircraft Wingbox (16,050 DOFs, 1,632 PLOAD4 + 193 CBUSH)
    wb = data["stitched_wingbox"]
    wb_edges = extract_feature_edges(wb["vertices"], wb["triangles"], crease_deg=24.0)
    mn_w, mx_w = scalar_range(wb["u_mag"], 100.0)
    scenes.append({
        "id": "ind_06_stitched_wingbox",
        "title": f"大型工程 06 · 3D 紧固件拼接机翼盒段 ({wb['num_dofs']:,} DOFs · 1,632 PLOAD4 + 193 CBUSH)",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": False,
        "summary": {
            "model": f"拼接式机翼盒段 (BSD-3-Clause, pyNastran)：{wb['num_nodes']:,} 节点、2,464 CQUAD4 蒙皮/翼肋、193 个 CBUSH 紧固件衬套连接、1,632 个 PLOAD4 气动面压与柱/球坐标系 (CORD2C/S)。",
            "computed": f"SOL 101 求解仅耗时 {wb['sol101_time_s']:.2f}s，最大翼尖变形 {wb['max_disp']:.2f}，后向误差 {wb['backward_error']:.2e}。",
            "reference": "【大规模工程功能展示 / 非率定】来源：SteveDoyle2/pyNastran (BSD-3-Clause)，展示真实紧固件 CBUSH 装配与上千个面压力载荷直读求解。",
            "badge": f"1.6万 DOF · {wb['sol101_time_s']:.2f}s · 193 CBUSH",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "mesh": {
            "vertices": wb["vertices"],
            "triangles": wb["triangles"],
            "edges": wb_edges,
            "scalar_fields": [
                {"name": "气动受载位移模 |u|", "unit": "in", "min": mn_w, "max": mx_w, "frames": [wb["u_mag"]]},
            ],
            "disp_frames": [wb["displacements"]],
            "is_modal": False,
            "frame_times": [0.0],
            "time_unit": "s",
        },
        "loads": wb.get("loads"),
        "curves": [],
    })

    # 7. Real 3D CAD Solid Housing Unstructured Tet4 XFEM Fracture (contact.bdf housing)
    cx = data["cad_housing_xfem_3d"]
    cc = data["nastran_glued_contact"]
    mn_x, mx_x = scalar_range(cx["von_mises_mpa"], 97.0)
    scenes.append({
        "id": "ind_07_cad_tet4_xfem",
        "title": f"大型工程 07 · 真实 CAD 非结构 Tet4 实体三维 XFEM 断裂 ({cx['num_elems']:,} Tet4) & 固连装配",
        "category": "Industrial",
        "dimension": 3,
        "is_transient": False,
        "summary": {
            "model": f"取自真实 NASTRAN 装配体 contact.bdf (BSD-3-Clause, pyNastran)：直接导入其 {cx['num_elems']:,} 个非结构 CAD Tet4 曲法兰实体进入 plugin-xfem，无需规则网格或重划即可植入三维贯穿裂纹（同时原模型 BCTABLE IGLUE=1 固连接触也在 SOL 101 中以 {cc['sol101_time_s']:.2f}s、残差 {cc['backward_error']:.1e} 求解）。",
            "computed": f"3D 非结构 XFEM 耗时 {cx['solve_time_s']:.2f}s ({cx['total_dofs']:,} 富集自由度)，裂纹尖端呈现清晰 3D 应力奇异场 (峰值 σ_vm={cx['max_vm_mpa']:.0f} MPa)，支持「透视内部裂纹面 (X-Ray)」查看真实三维裂纹开裂面。",
            "reference": "【真实 CAD 工程功能展示 / 非率定】展示 Rustulation 3D XFEM 彻底摆脱规则网格限制，直接在外部导入的非结构 Tet4 CAD 实体上求解三维断裂力学。",
            "badge": f"真实 CAD Tet4 XFEM · {cx['solve_time_s']:.2f}s · 固连残差 {cc['backward_error']:.1e}",
            "example_cmd": "python3 scripts/fetch_external_models.py && cargo run --release -p benchmarks --example ex27_open_source_industrial_showcase",
            "vtu_file": None,
        },
        "mesh": {
            "vertices": cx["vertices"],
            "triangles": cx["triangles"],
            "edges": cx["edges"],
            "aux_edges": cx["aux_edges"],
            "crack_overlay": cx["crack_overlay"],
            "scalar_fields": [
                {"name": "Von Mises 应力 σ_vm", "unit": "MPa", "min": mn_x, "max": mx_x, "frames": [cx["von_mises_mpa"]]},
            ],
            "disp_frames": [cx["displacements"]],
            "is_modal": False,
            "frame_times": [0.0],
            "time_unit": "s",
        },
        "loads": cx.get("loads"),
        "curves": [],
    })

    # Write individual ind_*.json scene files and prepend to manifest.json
    new_entries = []
    for sc in scenes:
        fn = f"{sc['id']}.json"
        (VIZ_SCENES / fn).write_text(
            json.dumps(sc, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        fc = 1
        if sc.get("mesh"):
            fc = max(fc, len(sc["mesh"].get("disp_frames", [])), len(sc["mesh"].get("frame_times", [])))
        if sc.get("particles"):
            fc = max(fc, len(sc["particles"].get("frames", [])))
        new_entries.append({
            "id": sc["id"],
            "title": sc["title"],
            "category": sc["category"],
            "dimension": sc["dimension"],
            "is_transient": sc["is_transient"] or fc > 1,
            "is_modal": bool(sc.get("mesh", {}).get("is_modal", False)) if sc.get("mesh") else False,
            "badge": sc["summary"]["badge"],
            "file": fn,
            "vtu_file": sc["summary"].get("vtu_file"),
            "has_mesh": sc.get("mesh") is not None,
            "has_particles": sc.get("particles") is not None,
            "has_vectors": False,
            "frame_count": fc,
        })

    manifest_path = VIZ_SCENES / "manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    old_non_ind = [e for e in existing.get("scenes", []) if not e["id"].startswith("ind_")]
    combined = new_entries + old_non_ind
    manifest = {
        "version": "1.0",
        "title": f"仿真锈 (Rustulation) 2D/3D 与瞬态实时 WebGL 交互式画廊 ({len(combined)} 实测场景 · 7 大型工程优先)",
        "scenes": combined,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return scenes


def setup_fonts() -> None:
    for p in [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]:
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            prop = font_manager.FontProperties(fname=p)
            plt.rcParams.update({
                "font.family": "sans-serif",
                "font.sans-serif": [prop.get_name(), "DejaVu Sans", "sans-serif"],
                "axes.unicode_minus": False,
            })
            return


def set_equal_3d(ax, pts: np.ndarray, zoom: float = 0.72) -> None:
    mn = pts.min(axis=0); mx = pts.max(axis=0)
    ctr = 0.5 * (mn + mx)
    half = 0.5 * float(np.max(mx - mn)) * zoom
    ax.set_xlim(ctr[0] - half, ctr[0] + half)
    ax.set_ylim(ctr[1] - half, ctr[1] + half)
    ax.set_zlim(ctr[2] - half, ctr[2] + half)


def render_mesh_panel(ax, verts, tris, scalars, disps, warp_frac, elev, azim, cmap="turbo", max_tris=9000, lines=None, zoom=0.68, edge_alpha=0.14):
    v = np.asarray(verts, dtype=np.float64)
    d = np.asarray(disps, dtype=np.float64)
    s = np.asarray(scalars, dtype=np.float64)
    span = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    dmax = float(np.linalg.norm(d, axis=1).max()) if len(d) else 1.0
    if warp_frac > 0 and dmax > 1e-18:
        v_def = v + d * (warp_frac * span / dmax)
    else:
        v_def = v

    t_arr = np.asarray(tris, dtype=np.int64)
    if len(t_arr) > max_tris:
        step = max(1, len(t_arr) // max_tris)
        t_sub = t_arr[::step]
    else:
        t_sub = t_arr

    polys = v_def[t_sub]
    fvals = s[t_sub].mean(axis=1)
    vmax = float(np.percentile(fvals, 98.5)) if len(fvals) else 1.0
    vmin = float(np.min(fvals)) if len(fvals) else 0.0
    if vmax <= vmin + 1e-12:
        vmax = vmin + 1e-6
    norm = plt.Normalize(vmin, vmax)
    fc = plt.get_cmap(cmap)(norm(np.clip(fvals, vmin, vmax)))
    ec = (0.06, 0.09, 0.16, edge_alpha) if edge_alpha > 0 else "none"
    col = Poly3DCollection(polys, facecolors=fc, edgecolors=ec, linewidths=0.15 if edge_alpha > 0 else 0.0, alpha=0.97)
    ax.add_collection3d(col)

    if lines:
        l_arr = np.asarray(lines, dtype=np.int64)
        segs = v_def[l_arr]
        ax.add_collection3d(Line3DCollection(segs, colors="#0284c7", linewidths=0.75, alpha=0.88))

    set_equal_3d(ax, v_def, zoom=zoom)
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_facecolor("#f1f5f9")


def draw_loads_3d(ax, loads: dict[str, Any] | None, pts_ref: np.ndarray, arrow_frac: float = 0.14, max_arrows: int = 28, swap_yz: bool = False) -> None:
    if not loads:
        return
    span = float(np.linalg.norm(pts_ref.max(axis=0) - pts_ref.min(axis=0)))
    length = span * arrow_frac
    origins = loads.get("origins") or []
    dirs = loads.get("dirs") or []
    kind = (loads.get("kind") or "force").lower()
    tip_at_origin = bool(loads.get("tip_at_origin", False))
    color = "#f59e0b" if kind == "gravity" else "#0284c7" if kind == "velocity" else "#e11d48"

    if origins:
        step = max(1, len(origins) // max_arrows)
        ox, oy, oz, ux, uy, uz = [], [], [], [], [], []
        for i in range(0, len(origins), step):
            o = origins[i]
            d = dirs[i]
            if swap_yz:
                o = [o[0], o[2], o[1]]
                d = [d[0], d[2], d[1]]
            if tip_at_origin:
                ox.append(o[0] - d[0] * length)
                oy.append(o[1] - d[1] * length)
                oz.append(o[2] - d[2] * length)
            else:
                ox.append(o[0]); oy.append(o[1]); oz.append(o[2])
            ux.append(d[0] * length); uy.append(d[1] * length); uz.append(d[2] * length)
        ax.quiver(ox, oy, oz, ux, uy, uz, color=color, linewidth=1.35, arrow_length_ratio=0.35, normalize=False)

    sups = loads.get("supports") or []
    if sups:
        step = max(1, len(sups) // 36)
        sp = np.asarray(sups[::step], dtype=np.float64)
        if swap_yz:
            ax.scatter(sp[:, 0], sp[:, 2], sp[:, 1], color="#10b981", marker="^", s=16, depthshade=False, zorder=10)
        else:
            ax.scatter(sp[:, 0], sp[:, 1], sp[:, 2], color="#10b981", marker="^", s=16, depthshade=False, zorder=10)


def enrich_verification_scenes_with_loads() -> int:
    """Attach clean physical load arrows & boundary supports to existing FEM/XFEM WebGL scenes."""
    updated = 0
    for fn in sorted(VIZ_SCENES.glob("*.json")):
        if fn.name == "manifest.json" or fn.name.startswith("ind_"):
            continue
        sc = json.loads(fn.read_text(encoding="utf-8"))
        mesh = sc.get("mesh")
        if not mesh or not mesh.get("vertices"):
            continue
        v = np.asarray(mesh["vertices"], dtype=np.float64)
        lo = v.min(axis=0); hi = v.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        sid = sc["id"]

        def pick_boundary(mask, max_n=28):
            pts = v[mask]
            if len(pts) == 0:
                return []
            if len(pts) > max_n:
                idx = np.linspace(0, len(pts) - 1, max_n, dtype=int)
                pts = pts[idx]
            return [[r4(p[0]), r4(p[1]), r4(p[2])] for p in pts]

        loads = None
        if sid == "fem_3d_transient_beam":
            # Cantilever fixed at x=x_min, downward -Z step tip load at x=x_max
            orig = pick_boundary(v[:, 0] >= hi[0] - 0.01 * span[0], 12)
            sups = pick_boundary(v[:, 0] <= lo[0] + 0.01 * span[0], 18)
            loads = {"name": "端部 -Z 阶跃荷载", "unit": "N", "kind": "force", "origins": orig, "dirs": [[0.0, 0.0, -1.0]] * len(orig), "magnitudes": [1.0] * len(orig), "scale": 0.0, "tip_at_origin": True, "supports": sups}
        elif sid == "fem_3d_scordelis_shell":
            # Gravity -Z on barrel vault roof, diaphragm supports at curved ends
            orig = pick_boundary(np.ones(len(v), dtype=bool), 32)
            sups = pick_boundary(v[:, 1] <= lo[1] + 0.01 * span[1], 18)
            loads = {"name": "筒壳自重体荷载 (-Z)", "unit": "N/m²", "kind": "gravity", "origins": orig, "dirs": [[0.0, 0.0, -1.0]] * len(orig), "magnitudes": [90.0] * len(orig), "scale": 0.0, "tip_at_origin": False, "supports": sups}
        elif sid == "fem_2d_kirsch_hole":
            # Far-field +X tension on right boundary, symmetry constraints on x=0 and y=0
            orig = pick_boundary(v[:, 0] >= hi[0] - 0.04 * span[0], 14)
            sups = pick_boundary((v[:, 0] <= lo[0] + 0.01 * span[0]) | (v[:, 1] <= lo[1] + 0.01 * span[1]), 22)
            loads = {"name": "远场单轴拉伸 σ0 (+X)", "unit": "MPa", "kind": "traction", "origins": orig, "dirs": [[1.0, 0.0, 0.0]] * len(orig), "magnitudes": [100.0] * len(orig), "scale": 0.0, "tip_at_origin": False, "supports": sups}
        elif sid == "l2_2d_mbb_simp_topology":
            # MBB half-beam: downward point load at top-left, symmetry on x=0, roller at bottom-right
            top_left = pick_boundary((v[:, 0] <= lo[0] + 0.03 * span[0]) & (v[:, 1] >= hi[1] - 0.05 * span[1]), 3)
            sups = pick_boundary((v[:, 0] <= lo[0] + 0.01 * span[0]) | ((v[:, 0] >= hi[0] - 0.03 * span[0]) & (v[:, 1] <= lo[1] + 0.05 * span[1])), 18)
            loads = {"name": "MBB 跨中集中荷载 (-Y)", "unit": "N", "kind": "force", "origins": top_left, "dirs": [[0.0, -1.0, 0.0]] * len(top_left), "magnitudes": [1.0] * len(top_left), "scale": 0.0, "tip_at_origin": True, "supports": sups}
        elif sid in ("xfem_2d_wing_crack_contact", "xfem_3d_wing_crack_contact", "xfem_3d_unstructured_tet4_cylinder"):
            # Uniaxial compression along Y (top pushing down, bottom pushing up)
            top = pick_boundary(v[:, 1] >= hi[1] - 0.015 * span[1], 18)
            bot = pick_boundary(v[:, 1] <= lo[1] + 0.015 * span[1], 18)
            orig = top + bot
            dirs = [[0.0, -1.0, 0.0]] * len(top) + [[0.0, 1.0, 0.0]] * len(bot)
            loads = {"name": "单轴压缩荷载 (-σ_c)", "unit": "MPa", "kind": "pressure", "origins": orig, "dirs": dirs, "magnitudes": [10.0] * len(orig), "scale": 0.0, "tip_at_origin": True, "supports": []}
        elif sid.startswith("xfem_"):
            # Uniaxial Mode-I/Mixed-Mode tension along Y (top pulling +Y, bottom pulling -Y)
            top = pick_boundary(v[:, 1] >= hi[1] - 0.015 * span[1], 16)
            bot = pick_boundary(v[:, 1] <= lo[1] + 0.015 * span[1], 16)
            orig = top + bot
            dirs = [[0.0, 1.0, 0.0]] * len(top) + [[0.0, -1.0, 0.0]] * len(bot)
            loads = {"name": "单轴拉伸荷载 (+σ_y)", "unit": "MPa", "kind": "traction", "origins": orig, "dirs": dirs, "magnitudes": [1.0] * len(orig), "scale": 0.0, "tip_at_origin": False, "supports": []}

        if loads is not None:
            sc["loads"] = loads
            fn.write_text(json.dumps(sc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            updated += 1
    return updated


def plot_industrial_overview(data: dict[str, Any]) -> None:
    setup_fonts()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16.5, 9.8), dpi=160, facecolor="#ffffff")
    fig.subplots_adjust(left=0.015, right=0.985, top=0.845, bottom=0.025, wspace=0.045, hspace=0.18)

    fig.text(
        0.5, 0.962,
        "仿真锈 (Rustulation) · 大规模开源真实工业模型全链路求解展示 (100% 宽松许可 · 零人工造数)",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#0f172a",
    )
    fig.text(
        0.5, 0.924,
        "NASA uCRM-9 (14.2万 DOF) · NASA N2A BWB 复材客机 (5.4万 DOF) · NASA iSat 卫星 (3.2万 DOF) · MIT/GE 航发支架 MPM · 工业支架 · 真实 CAD Tet4 XFEM",
        ha="center", va="center", fontsize=10.2, color="#475569",
    )

    # Panel 1: NASA uCRM-9 Wingbox
    uc = data["nasa_ucrm9"]
    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    render_mesh_panel(ax1, uc["vertices"], uc["triangles"], uc["u_mag"], uc["displacements"], 0.08, elev=28, azim=-46, max_tris=60000, zoom=0.78, edge_alpha=0.04)
    draw_loads_3d(ax1, uc.get("loads"), np.asarray(uc["vertices"]), arrow_frac=0.11, max_arrows=24)
    ax1.set_title(
        f"① NASA uCRM-9 客机机翼盒段 (Apache-2.0)\n{uc['num_dofs']:,} DOFs · SOL101 {uc['sol101_time_s']:.2f}s (残差 {uc['backward_error']:.1e}) · f1={uc['frequencies_hz'][0]:.2f}Hz",
        fontsize=9.4, fontweight="bold", color="#0f172a", pad=8,
    )

    # Panel 2: NASA N2A BWB Aircraft
    bwb = data["nasa_bwb"]
    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    render_mesh_panel(ax2, bwb["vertices"], bwb["triangles"], bwb["u_mag"], bwb["displacements"], 0.11, elev=32, azim=-126, max_tris=25000, lines=bwb.get("lines"), zoom=0.80, edge_alpha=0.06)
    ax2.set_title(
        f"② NASA N2A 翼身融合客机 (BSD-3-Clause)\n{bwb['num_dofs']:,} DOFs · 63 PCOMP 复材 · SOL103 {bwb['sol103_time_s']:.2f}s · f={bwb['animated_freq_hz']:.2f}Hz",
        fontsize=9.4, fontweight="bold", color="#0f172a", pad=8,
    )

    # Panel 3: NASA iSat Deployed Spacecraft
    isat = data["nasa_isat"]
    ax3 = fig.add_subplot(2, 3, 3, projection="3d")
    render_mesh_panel(ax3, isat["vertices"], isat["triangles"], isat["u_mag"], isat["displacements"], 0.12, elev=24, azim=-44, max_tris=8000, lines=isat.get("lines"), zoom=0.56, edge_alpha=0.14)
    ax3.set_title(
        f"③ NASA iSat 展开态航天器卫星 (BSD-3-Clause)\n{isat['num_dofs']:,} DOFs · 73 CORD2R · 自由模态 {isat['sol103_time_s']:.2f}s · f1={isat['animated_freq_hz']:.2f}Hz",
        fontsize=9.4, fontweight="bold", color="#0f172a", pad=8,
    )

    # Panel 4: MIT/GE SimJEB Jet Engine Bracket 3D MLS-MPM Impact
    mpm = data["simjeb_bracket_mpm"]
    ax4 = fig.add_subplot(2, 3, 4, projection="3d")
    fr_last = mpm["frames"][-1]
    pts = np.asarray(fr_last["positions"], dtype=np.float64)
    kap = np.asarray(fr_last["scalars"], dtype=np.float64)
    kmax = max(0.45, float(np.percentile(kap, 98.0)))
    # Use turbo colormap on light background so both elastic body (blue/cyan) and crushed plastic base (yellow/red) pop crisply!
    ax4.scatter(pts[:, 0], pts[:, 2], pts[:, 1], c=np.clip(kap, 0.0, kmax), cmap="turbo", vmin=0.0, vmax=kmax, s=7.0, alpha=0.95, depthshade=True)
    pts_vis = np.column_stack([pts[:, 0], pts[:, 2], pts[:, 1]])
    set_equal_3d(ax4, pts_vis, zoom=0.60)
    ax4.view_init(elev=22, azim=-38)
    ax4.set_axis_off()
    ax4.set_facecolor("#f1f5f9")
    ax4.set_title(
        f"④ MIT/GE 航发支架 3D MLS-MPM 撞击 (MIT)\n31,236 CAD面 → {mpm['num_particles']:,} J2 粒子 · {mpm['solve_time_s']:.2f}s · κ_max={mpm['peak_plastic_strain']:.2f}",
        fontsize=9.4, fontweight="bold", color="#0f172a", pad=8,
    )

    # Panel 5: Industrial Oxygen-Bottle Support Structure
    sup = data["industrial_support"]
    ax5 = fig.add_subplot(2, 3, 5, projection="3d")
    render_mesh_panel(ax5, sup["vertices"], sup["triangles"], sup["u_mag"], sup["displacements"], 0.08, elev=24, azim=-50, max_tris=9000, zoom=0.62, edge_alpha=0.12)
    draw_loads_3d(ax5, sup.get("loads"), np.asarray(sup["vertices"]), arrow_frac=0.11, max_arrows=16)
    ax5.set_title(
        f"⑤ 工业氧气瓶支撑结构 W1000BOstat (BSD-3-Clause)\n{sup['num_dofs']:,} DOFs · 508 弹簧+RBE2/3 · 3重力工况 {sup['sol101_time_s']:.2f}s",
        fontsize=9.4, fontweight="bold", color="#0f172a", pad=8,
    )

    # Panel 6: Real CAD Tet4 Unstructured XFEM Fracture (contact.bdf solid housing)
    cx = data["cad_housing_xfem_3d"]
    cc = data["nastran_glued_contact"]
    ax6 = fig.add_subplot(2, 3, 6, projection="3d")
    cv = np.asarray(cx["vertices"], dtype=np.float64)
    cd = np.asarray(cx["displacements"], dtype=np.float64)
    cspan = float(np.linalg.norm(cv.max(axis=0) - cv.min(axis=0)))
    cdmax = max(float(np.linalg.norm(cd, axis=1).max()), 1e-18)
    cv_def = cv + cd * (0.06 * cspan / cdmax)
    ct = np.asarray(cx["triangles"], dtype=np.int64)
    cvm = np.asarray(cx["von_mises_mpa"], dtype=np.float64)
    fvm = cvm[ct].mean(axis=1)
    vm_hi = float(np.percentile(fvm, 96.0))
    fc = plt.get_cmap("turbo")(plt.Normalize(0.0, max(vm_hi, 1.0))(np.clip(fvm, 0.0, vm_hi)))
    ax6.add_collection3d(Poly3DCollection(cv_def[ct], facecolors=fc, edgecolors="#1e293b", linewidths=0.18, alpha=0.58))
    # Overlay red 3D crack surface clipped cleanly to solid Z-span
    ov = cx["crack_overlay"]
    ov_v = np.asarray(ov["vertices"], dtype=np.float64)
    ov_d = np.asarray(ov["displacements"], dtype=np.float64)
    ov_def = ov_v + ov_d * (0.06 * cspan / cdmax)
    z_lo, z_hi = float(cv_def[:, 2].min()), float(cv_def[:, 2].max())
    ov_def[:, 2] = np.clip(ov_def[:, 2], z_lo, z_hi)
    ov_t = np.asarray(ov["triangles"], dtype=np.int64)
    if len(ov_t) > 0:
        ax6.add_collection3d(Poly3DCollection(ov_def[ov_t], facecolors="#ef4444", edgecolors="#7f1d1d", linewidths=0.35, alpha=0.92))
    fp = np.asarray(ov["front_polyline"], dtype=np.float64)
    fpd = np.asarray(ov["front_displacements"], dtype=np.float64)
    if len(fp) > 1:
        fp_def = fp + fpd * (0.06 * cspan / cdmax)
        fp_def[:, 2] = np.clip(fp_def[:, 2], z_lo, z_hi)
        ax6.plot(fp_def[:, 0], fp_def[:, 1], fp_def[:, 2], color="#facc15", lw=2.6)
    set_equal_3d(ax6, cv_def, zoom=0.68)
    draw_loads_3d(ax6, cx.get("loads"), cv_def, arrow_frac=0.13, max_arrows=14)
    ax6.view_init(elev=18, azim=-36)
    ax6.set_axis_off()
    ax6.set_facecolor("#f1f5f9")
    ax6.set_title(
        f"⑥ 真实 CAD 非结构 Tet4 三维 XFEM + 固连装配 (BSD-3-Clause)\n{cx['num_elems']:,} CAD Tet4 · XFEM {cx['solve_time_s']:.2f}s · 固连 SOL101 残差 {cc['backward_error']:.1e}",
        fontsize=9.4, fontweight="bold", color="#0f172a", pad=8,
    )

    out_png = FIG_DIR / "27_open_source_industrial_showcase.png"
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved overview figure: {out_png} ({out_png.stat().st_size / 1024:.1f} KiB)")


def main() -> int:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run: cargo run --release -p benchmarks --example "
            f"ex27_open_source_industrial_showcase -- --json {DATA_PATH}"
        )
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    scenes = build_scenes(data)
    n_enriched = enrich_verification_scenes_with_loads()
    plot_industrial_overview(data)
    ind_kb = sum(p.stat().st_size for p in VIZ_SCENES.glob("ind_*.json")) / 1024.0
    print(f"SUCCESS: Built {len(scenes)} flagship Industrial Showcase WebGL scenes ({ind_kb:.1f} KiB total) + enriched {n_enriched} verification scenes with loads/supports + overview PNG.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
