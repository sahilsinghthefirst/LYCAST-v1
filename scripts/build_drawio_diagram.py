from __future__ import annotations

import base64
import html
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn import plotting
from scipy.ndimage import gaussian_filter

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from brain_rewire.data.atlas import VolumetricSchaefer200Atlas
from brain_rewire.experiments.cohorts import build_v8_joint11_cohorts
from brain_rewire.experiments.gate_b import PREREG_V8_OP_CFG
from brain_rewire.lyapunov.mou_cayley_smith import solve_continuous_lyapunov_cayley_smith_numpy
from brain_rewire.stc.operator import V8Parameters, V8TwoStageSTCOperator


def _fig_to_png_bytes(fig: plt.Figure, dpi: int = 240, transparent: bool = False) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.04, transparent=transparent)
    plt.close(fig)
    return buf.getvalue()


def _b64(png_bytes: bytes) -> str:
    return base64.b64encode(png_bytes).decode("ascii")


def _render_equation(
    tex_lines: list[str], *, figsize: tuple[float, float], fontsize: float = 14.0, dpi: int = 280
) -> bytes:
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=figsize, dpi=dpi)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    for i, line in enumerate(tex_lines):
        y = 1.0 - (i + 0.5) / len(tex_lines)
        ax.text(0.5, y, line, ha="center", va="center", fontsize=fontsize, color="#111827")
    return _fig_to_png_bytes(fig, dpi=dpi, transparent=True)


def _build_real_visuals() -> dict[str, bytes]:
    vis: dict[str, bytes] = {}
    out_dir = REPO_ROOT / "results" / "master_figures"
    atlas_path = REPO_ROOT / "data/atlases/Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz"

    vis["axial_prescan"] = (out_dir / "real_prescan_axial_slices.png").read_bytes()

    vis["glass_twin"] = (out_dir / "real_abstract_brain_twin.png").read_bytes()

    c0_mat = np.asarray(
        np.load(REPO_ROOT / "data/atlases/mica_mics_C0_schaefer200.npz", allow_pickle=True)["C0_cortical"],
        dtype=np.float64,
    )
    c0_log = np.log1p(c0_mat / (np.percentile(c0_mat[c0_mat > 0], 50) + 1e-12))
    fig, ax = plt.subplots(figsize=(2.4, 2.4), dpi=240)
    ax.imshow(c0_log, cmap="magma", interpolation="nearest", aspect="equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#6C8EBF"); sp.set_linewidth(1.5)
    vis["c0_heatmap"] = _fig_to_png_bytes(fig, dpi=240)

    ad = np.load(REPO_ROOT / "results/v4/e2/adapters/ds002766/sub-cast1_mou_baseline_schaefer200.npz", allow_pickle=True)
    W0 = np.asarray(ad["W0"], dtype=np.float64)
    d0 = np.asarray(ad["d0"], dtype=np.float64)
    Sigma_in0 = np.asarray(ad["Sigma_in0"], dtype=np.float64)
    J0 = -np.diag(d0) + W0
    S0 = solve_continuous_lyapunov_cayley_smith_numpy(J0, Sigma_in0)
    sd = np.sqrt(np.maximum(np.diag(S0), 1e-12))
    fc_mod = np.clip(S0 / np.outer(sd, sd), -1.0, 1.0)

    pre_files = sorted((REPO_ROOT / "data/parcellated/ds002766/sub-cast1").glob("ses-*_schaefer200.npz"))
    pre_fcs = [
        np.asarray(np.load(f, allow_pickle=True)["fc0"][:200, :200], dtype=np.float64)
        for f in pre_files
        if str(np.load(f, allow_pickle=True)["condition"]).lower() in ("pre", "precast", "baseline")
    ]
    fc_emp = np.mean(pre_fcs[len(pre_fcs) // 2 :], axis=0)
    split_fc = np.triu(fc_emp, 1) + np.tril(fc_mod, -1) + np.eye(200)
    fig, ax = plt.subplots(figsize=(2.9, 2.55), dpi=240)
    im = ax.imshow(split_fc, cmap="RdBu_r", vmin=-0.85, vmax=0.85, interpolation="nearest")
    ax.plot([0, 199], [0, 199], color="#111827", lw=0.9, ls="--", alpha=0.8)
    ax.text(124, 28, "Held-Out\nEmp. FC₀", color="#111827", fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.84))
    ax.text(10, 178, "MOU Bridge\nPred. FC₀", color="#111827", fontsize=7.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.84))
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#B85450"); sp.set_linewidth(1.4)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=6.5)
    vis["fc0_recon"] = _fig_to_png_bytes(fig, dpi=240)

    atlas_obj = VolumetricSchaefer200Atlas()
    cohs_map = {c.cohort_id: c for c in build_v8_joint11_cohorts(stim_mode="linresp", atlas=atlas_obj)}
    coh_tms = cohs_map["ds008064_trd_rtms"]
    u_stim = np.asarray(coh_tms.segments[0].u_ext_active, dtype=np.float64)
    du = np.log(np.maximum(u_stim, 1e-6))
    du_z = du / (np.max(np.abs(du)) + 1e-12) * 3.0
    atlas_img = nib.load(str(atlas_path))
    adata = np.asarray(atlas_img.get_fdata(), dtype=np.int32)
    vol = np.zeros(adata.shape, dtype=np.float32)
    for pid in range(1, 201):
        vol[adata == pid] = float(du_z[pid - 1])
    vol_s = gaussian_filter(vol, sigma=0.75)
    vol_s[adata == 0] = 0.0
    lin_img = nib.Nifti1Image(vol_s, atlas_img.affine, atlas_img.header)
    fig_g = plt.figure(figsize=(3.6, 1.9), dpi=240)
    plotting.plot_glass_brain(
        lin_img,
        display_mode="lzr",
        threshold=0.35,
        vmax=2.2,
        cmap="cold_hot",
        plot_abs=False,
        colorbar=False,
        annotate=False,
        figure=fig_g,
    )
    vis["linresp_glass"] = _fig_to_png_bytes(fig_g, dpi=240, transparent=False)

    e3 = json.loads((REPO_ROOT / "results/v8/e3/v8_e3_joint_inversion_report.json").read_text(encoding="utf-8"))
    p_m3 = V8Parameters(**e3["joint11_nested_inversion"]["models"]["M3_STC_Core"]["params"])
    coh_cast = cohs_map["ds002766_cast"]
    op = V8TwoStageSTCOperator(PREREG_V8_OP_CFG, max_doubling_iters=24, tol=1.0e-10)
    tr = op.rollout(
        coh_cast.baseline,
        coh_cast.segments,
        p_m3,
        obs_u_ext=coh_cast.obs_u_ext,
        sample_tr_sec=coh_cast.tr_sec,
        compute_lag_readouts=False,
    )
    nodes = coh_cast.get_active_nodes()
    i0, j0 = int(nodes[0]), int(nodes[1])
    pre_obs = float(coh_cast.fc0_obs[coh_cast.pre_indices, i0, j0].mean())
    pre_mod = float(tr.FC0[coh_cast.pre_indices, i0, j0].mean())
    obs_curve = coh_cast.fc0_obs[:, i0, j0] - pre_obs
    mod_curve = tr.FC0[:, i0, j0] - pre_mod
    t_idx = np.arange(len(obs_curve))

    fig, ax = plt.subplots(figsize=(3.8, 1.82), dpi=240)
    ax.axvspan(1.5, 14.5, color="#FEE2E2", alpha=0.58, label="14d Cast")
    ax.axvspan(14.5, len(obs_curve) - 0.5, color="#ECFDF5", alpha=0.55, label="Rebound")
    ax.axhline(0.0, color="#9CA3AF", lw=0.8, ls="--")
    ax.scatter(t_idx, obs_curve, s=18, color="#111827", zorder=4, label="Empirical (ds002766)")
    ax.plot(t_idx, mod_curve, color="#0F766E", lw=2.3, zorder=5, label="V8 M3_STC_Core")
    ax.set_xlabel("Scan Timepoint (Pre → Cast → Rebound)", fontsize=7.5)
    ax.set_ylabel("SomMot ΔFC₀", fontsize=7.5)
    ax.tick_params(labelsize=6.8)
    ax.set_ylim(-0.32, 0.14)
    ax.legend(loc="lower right", ncol=2, fontsize=6.0, frameon=True, facecolor="white", framealpha=0.92, handlelength=1.4, columnspacing=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Real Disuse & Rebound Fit (Single-Arm Δχ² = +81.2)", fontsize=7.8, fontweight="bold", color="#0F2942", pad=4)
    vis["cast_traj"] = _fig_to_png_bytes(fig, dpi=240)

    vis["eq_mou"] = _render_equation(
        [r"$\mathrm{d}x(t) = J\,x(t)\,\mathrm{d}t + L\,\mathrm{d}W(t),\qquad J\Sigma_0 + \Sigma_0 J^\top + L L^\top = 0$"],
        figsize=(5.4, 0.42), fontsize=13.0,
    )
    vis["eq_cayley"] = _render_equation(
        [r"$\tilde{A} = (I - \alpha J)^{-1}(I + \alpha J),\qquad S_{k+1} = S_k + A_k S_k A_k^\top$"],
        figsize=(4.9, 0.40), fontsize=12.5,
    )
    vis["eq_gram"] = _render_equation(
        [
            r"$W_t = W_0 \odot R_t,\;\; B_t = \mathrm{diag}(g_t \odot u_t^{\mathrm{ext}}) L_t$",
            r"$\Sigma_{\mathrm{in},t}^{\mathrm{act}} = B_t B_t^\top \succeq 0,\;\; a_{t,i} = \sqrt{\Sigma_{t,ii}^{\mathrm{act}} / \Sigma_{0,ii}^{\mathrm{ref}}}$",
        ],
        figsize=(3.55, 0.85), fontsize=12.2,
    )
    vis["eq_stc"] = _render_equation(
        [
            r"$\tau_z \dot{z}_{ij} = \eta\,\Phi_{ij}(a_t,\theta_M;\rho) - z_{ij},\qquad \tau_g \dot{\ell}_i = -\gamma(a_i - 1) - \ell_i$",
            r"$\tau_c \dot{c}_{ij} = \alpha\,z_{ij} - \beta\,H_{ij}(R_t,g_t) - \lambda_{\mathrm{rec}} c_{ij},\qquad \tau_\theta \dot{\theta}_{M,i} = a_i^2 - \theta_{M,i}$",
        ],
        figsize=(5.5, 0.72), fontsize=11.8,
    )
    vis["eq_adj"] = _render_equation(
        [
            r"$J^\top P + P J + G = 0 \;\Rightarrow\; \frac{\partial\mathcal{L}}{\partial J} = 2 P \Sigma$",
            r"$\Delta\chi^2 = (\mathrm{RSS}_0 - \mathrm{RSS}_k)/v_{\mathrm{proj}}$",
        ],
        figsize=(2.95, 0.78), fontsize=12.0,
    )
    return vis


class DrawioBuilder:

    def __init__(self, width: int = 1680, height: int = 1120, bg: str = "#F3F4F6") -> None:
        self.width = width
        self.height = height
        self.bg = bg
        self._next_id = 2
        self.cells: list[dict[str, Any]] = []

    def _id(self) -> str:
        cid = str(self._next_id)
        self._next_id += 1
        return cid

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str = "",
        *,
        fill: str = "#FFFFFF",
        stroke: str = "#4B5563",
        stroke_width: float = 1.5,
        rounded: bool = True,
        arc_size: int = 8,
        font_size: int = 12,
        font_color: str = "#111827",
        bold: bool = False,
        align: str = "center",
        valign: str = "middle",
        spacing_top: int = 0,
        spacing_left: int = 6,
        spacing_right: int = 6,
        dashed: bool = False,
    ) -> str:
        cid = self._id()
        style = (
            f"rounded={'1' if rounded else '0'};whiteSpace=wrap;html=1;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth={stroke_width};"
            f"arcSize={arc_size};fontFamily=Avenir;fontSize={font_size};"
            f"fontColor={font_color};fontStyle={'1' if bold else '0'};"
            f"align={align};verticalAlign={valign};"
            f"spacingTop={spacing_top};spacingLeft={spacing_left};spacingRight={spacing_right};"
            f"dashed={'1' if dashed else '0'};"
        )
        self.cells.append(
            {"kind": "vertex", "id": cid, "x": x, "y": y, "w": w, "h": h, "value": text, "style": style,
             "meta": {"shape": "rect", "fill": fill, "stroke": stroke, "stroke_width": stroke_width,
                      "rounded": rounded, "font_size": font_size, "font_color": font_color, "bold": bold,
                      "align": align, "valign": valign, "spacing_top": spacing_top, "dashed": dashed}}
        )
        return cid

    def hexagon(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        fill: str = "#E1D5E7",
        stroke: str = "#9673A6",
        font_size: int = 12,
        bold: bool = True,
    ) -> str:
        cid = self._id()
        style = (
            f"shape=hexagon;perimeter=hexagonPerimeter2;whiteSpace=wrap;html=1;fixedSize=1;size=22;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth=1.8;"
            f"fontFamily=Avenir;fontSize={font_size};fontColor=#1F2937;fontStyle={'1' if bold else '0'};"
        )
        self.cells.append(
            {"kind": "vertex", "id": cid, "x": x, "y": y, "w": w, "h": h, "value": text, "style": style,
             "meta": {"shape": "hexagon", "fill": fill, "stroke": stroke, "stroke_width": 1.8,
                      "font_size": font_size, "font_color": "#1F2937", "bold": bold}}
        )
        return cid

    def ellipse(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        fill: str = "#FFFFFF",
        stroke: str = "#B85450",
        font_size: int = 11,
        bold: bool = True,
    ) -> str:
        cid = self._id()
        style = (
            f"ellipse;whiteSpace=wrap;html=1;"
            f"fillColor={fill};strokeColor={stroke};strokeWidth=1.6;"
            f"fontFamily=Avenir;fontSize={font_size};fontColor=#111827;fontStyle={'1' if bold else '0'};"
        )
        self.cells.append(
            {"kind": "vertex", "id": cid, "x": x, "y": y, "w": w, "h": h, "value": text, "style": style,
             "meta": {"shape": "ellipse", "fill": fill, "stroke": stroke, "stroke_width": 1.6,
                      "font_size": font_size, "font_color": "#111827", "bold": bold}}
        )
        return cid

    def text_box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        font_size: int = 12,
        font_color: str = "#111827",
        bold: bool = False,
        italic: bool = False,
        align: str = "center",
        valign: str = "middle",
        fill: str = "none",
    ) -> str:
        cid = self._id()
        fstyle = (1 if bold else 0) | (2 if italic else 0)
        style = (
            f"text;html=1;strokeColor=none;fillColor={fill};whiteSpace=wrap;"
            f"fontFamily=Avenir;fontSize={font_size};fontColor={font_color};"
            f"fontStyle={fstyle};align={align};verticalAlign={valign};rounded=1;"
        )
        self.cells.append(
            {"kind": "vertex", "id": cid, "x": x, "y": y, "w": w, "h": h, "value": text, "style": style,
             "meta": {"shape": "text", "fill": fill, "font_size": font_size, "font_color": font_color,
                      "bold": bold, "italic": italic, "align": align, "valign": valign}}
        )
        return cid

    def image(self, x: float, y: float, w: float, h: float, png_bytes: bytes, border: str = "none") -> str:
        cid = self._id()
        b64_str = _b64(png_bytes)
        style = (
            f"shape=image;verticalLabelPosition=bottom;labelBackgroundColor=default;"
            f"verticalAlign=top;aspect=fixed;imageAspect=0;"
            f"strokeColor={border};image=data:image/png,{b64_str};"
        )
        self.cells.append(
            {"kind": "vertex", "id": cid, "x": x, "y": y, "w": w, "h": h, "value": "", "style": style,
             "meta": {"shape": "image", "png_b64": b64_str, "border": border}}
        )
        return cid

    def arrow(
        self,
        src: str,
        dst: str,
        *,
        label: str = "",
        exit_xy: tuple[float, float] = (1.0, 0.5),
        entry_xy: tuple[float, float] = (0.0, 0.5),
        stroke: str = "#374151",
        stroke_width: float = 1.8,
        dashed: bool = False,
        waypoints: list[tuple[float, float]] | None = None,
        label_pos: tuple[float, float] | None = None,
    ) -> str:
        cid = self._id()
        style = (
            f"edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;"
            f"exitX={exit_xy[0]};exitY={exit_xy[1]};exitDx=0;exitDy=0;"
            f"entryX={entry_xy[0]};entryY={entry_xy[1]};entryDx=0;entryDy=0;"
            f"strokeColor={stroke};strokeWidth={stroke_width};dashed={'1' if dashed else '0'};"
            f"endArrow=classic;endFill=1;fontFamily=Avenir;fontSize=10.5;fontColor=#1F2937;"
            f"labelBackgroundColor=#F3F4F6;"
        )
        self.cells.append(
            {"kind": "edge", "id": cid, "src": src, "dst": dst, "value": label, "style": style,
             "waypoints": waypoints or [],
             "meta": {"exit_xy": exit_xy, "entry_xy": entry_xy, "stroke": stroke,
                      "stroke_width": stroke_width, "dashed": dashed, "label_pos": label_pos}}
        )
        return cid

    def to_drawio_xml(self) -> str:
        mxfile = ET.Element("mxfile", host="app.diagrams.net", modified="2026-11-30T19:40:00.000Z",
                            agent="BrainRewireV8Builder", version="24.7.17")
        diag = ET.SubElement(mxfile, "diagram", id="brain-rewire-v8-arch", name="Brain Rewire V8 Architecture")
        model = ET.SubElement(
            diag, "mxGraphModel", dx=str(self.width), dy=str(self.height), grid="1", gridSize="10", guides="1",
            tooltips="1", connect="1", arrows="1", fold="1", page="1", pageScale="1",
            pageWidth=str(self.width), pageHeight=str(self.height), math="0", shadow="0",
            background=self.bg,
        )
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")

        for c in self.cells:
            if c["kind"] == "vertex":
                cell = ET.SubElement(
                    root, "mxCell", id=c["id"], value=c["value"], style=c["style"],
                    vertex="1", parent="1",
                )
                ET.SubElement(
                    cell, "mxGeometry",
                    x=f"{c['x']:.1f}", y=f"{c['y']:.1f}",
                    width=f"{c['w']:.1f}", height=f"{c['h']:.1f}",
                    **{"as": "geometry"},
                )
            else:
                cell = ET.SubElement(
                    root, "mxCell", id=c["id"], value=c["value"], style=c["style"],
                    edge="1", parent="1", source=c["src"], target=c["dst"],
                )
                geo = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
                if c["waypoints"]:
                    arr = ET.SubElement(geo, "Array", **{"as": "points"})
                    for wx, wy in c["waypoints"]:
                        ET.SubElement(arr, "mxPoint", x=f"{wx:.1f}", y=f"{wy:.1f}")

        ET.indent(mxfile, space="  ")
        return ET.tostring(mxfile, encoding="unicode", xml_declaration=True)

    def render_exact_html_preview(self, out_png: pathlib.Path) -> None:
        id_map = {c["id"]: c for c in self.cells if c["kind"] == "vertex"}

        divs: list[str] = []
        svg_edges: list[str] = []

        for c in self.cells:
            if c["kind"] == "vertex":
                m = c["meta"]
                x, y, w, h = c["x"], c["y"], c["w"], c["h"]
                sh = m["shape"]
                if sh == "image":
                    bdr = f"border:1.2px solid {m['border']};" if m["border"] != "none" else ""
                    divs.append(
                        f'<img src="data:image/png;base64,{m["png_b64"]}" '
                        f'style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
                        f'object-fit:contain;{bdr}" />'
                    )
                elif sh == "hexagon":
                    pts = f"22,1 {w-22},1 {w-1},{h/2} {w-22},{h-1} 22,{h-1} 1,{h/2}"
                    divs.append(
                        f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;">'
                        f'<svg width="{w}" height="{h}" style="position:absolute;left:0;top:0;">'
                        f'<polygon points="{pts}" fill="{m["fill"]}" stroke="{m["stroke"]}" stroke-width="{m["stroke_width"]}"/></svg>'
                        f'<div style="position:relative;width:100%;height:100%;display:flex;align-items:center;justify-content:center;'
                        f'text-align:center;padding:4px 24px;box-sizing:border-box;font-family:Avenir,\'Avenir Next\',\'Century Gothic\',\'Segoe UI\',sans-serif;'
                        f'font-size:{m["font_size"]}px;font-weight:{700 if m["bold"] else 400};color:{m["font_color"]};line-height:1.25;">'
                        f'<div>{c["value"]}</div></div></div>'
                    )
                elif sh == "ellipse":
                    divs.append(
                        f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
                        f'border-radius:50%;background:{m["fill"]};border:{m["stroke_width"]}px solid {m["stroke"]};'
                        f'display:flex;align-items:center;justify-content:center;text-align:center;padding:4px;box-sizing:border-box;'
                        f'font-family:Avenir,\'Avenir Next\',\'Century Gothic\',\'Segoe UI\',sans-serif;'
                        f'font-size:{m["font_size"]}px;font-weight:{700 if m["bold"] else 400};color:{m["font_color"]};line-height:1.2;">'
                        f'<div>{c["value"]}</div></div>'
                    )
                elif sh == "text":
                    bg_css = "transparent" if m["fill"] == "none" else m["fill"]
                    jc = {"left": "flex-start", "center": "center", "right": "flex-end"}.get(m["align"], "center")
                    ai = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}.get(m["valign"], "center")
                    divs.append(
                        f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
                        f'background:{bg_css};border-radius:4px;display:flex;align-items:{ai};justify-content:{jc};'
                        f'text-align:{m["align"]};padding:2px 6px;box-sizing:border-box;'
                        f'font-family:Avenir,\'Avenir Next\',\'Century Gothic\',\'Segoe UI\',sans-serif;'
                        f'font-size:{m["font_size"]}px;font-weight:{700 if m["bold"] else 400};'
                        f'font-style:{"italic" if m["italic"] else "normal"};color:{m["font_color"]};line-height:1.25;">'
                        f'<div>{c["value"]}</div></div>'
                    )
                else:
                    rad = "7px" if m["rounded"] else "0px"
                    bstyle = "dashed" if m["dashed"] else "solid"
                    jc = {"left": "flex-start", "center": "center", "right": "flex-end"}.get(m["align"], "center")
                    ai = {"top": "flex-start", "middle": "center", "bottom": "flex-end"}.get(m["valign"], "center")
                    pt = m.get("spacing_top", 0)
                    divs.append(
                        f'<div style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px;'
                        f'background:{m["fill"]};border:{m["stroke_width"]}px {bstyle} {m["stroke"]};border-radius:{rad};'
                        f'display:flex;align-items:{ai};justify-content:{jc};text-align:{m["align"]};'
                        f'padding:{pt + 3}px 7px 3px 7px;box-sizing:border-box;'
                        f'font-family:Avenir,\'Avenir Next\',\'Century Gothic\',\'Segoe UI\',sans-serif;'
                        f'font-size:{m["font_size"]}px;font-weight:{700 if m["bold"] else 400};color:{m["font_color"]};line-height:1.22;">'
                        f'<div>{c["value"]}</div></div>'
                    )
            else:
                s = id_map[c["src"]]
                t = id_map[c["dst"]]
                m = c["meta"]
                sx = s["x"] + s["w"] * m["exit_xy"][0]
                sy = s["y"] + s["h"] * m["exit_xy"][1]
                tx = t["x"] + t["w"] * m["entry_xy"][0]
                ty = t["y"] + t["h"] * m["entry_xy"][1]
                pts = [(sx, sy)] + c["waypoints"] + [(tx, ty)]
                if not c["waypoints"] and abs(sx - tx) > 3 and abs(sy - ty) > 3:
                    mx = 0.5 * (sx + tx)
                    pts = [(sx, sy), (mx, sy), (mx, ty), (tx, ty)]
                d_str = "M " + " L ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
                dash = 'stroke-dasharray="5,4"' if m["dashed"] else ""
                svg_edges.append(
                    f'<path d="{d_str}" fill="none" stroke="{m["stroke"]}" stroke-width="{m["stroke_width"]}" '
                    f'{dash} marker-end="url(#arrow)" stroke-linejoin="round" />'
                )
                if c["value"]:
                    if m["label_pos"] is not None:
                        lx, ly = m["label_pos"]
                    elif c["waypoints"]:
                        lx = 0.5 * (c["waypoints"][0][0] + c["waypoints"][-1][0])
                        ly = 0.5 * (c["waypoints"][0][1] + c["waypoints"][-1][1]) - 6
                    else:
                        lx = 0.5 * (pts[0][0] + pts[-1][0])
                        ly = 0.5 * (pts[0][1] + pts[-1][1]) - 8
                    svg_edges.append(
                        f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" '
                        f'font-family="Avenir,Century Gothic,Segoe UI,sans-serif" font-size="10.5" font-weight="700" '
                        f'fill="#1F2937" stroke="#F3F4F6" stroke-width="4" paint-order="stroke">{html.escape(c["value"])}</text>'
                    )

        html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><style>
html,body {{ margin:0; padding:0; background:{self.bg}; width:{self.width}px; height:{self.height}px; overflow:hidden; }}
</style></head><body>
<div style="position:relative;width:{self.width}px;height:{self.height}px;background:{self.bg};">
  {"".join(divs)}
  <svg width="{self.width}" height="{self.height}" style="position:absolute;left:0;top:0;pointer-events:none;">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#374151" />
      </marker>
    </defs>
    {"".join(svg_edges)}
  </svg>
</div>
</body></html>"""

        edge_paths = [
            pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            pathlib.Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            pathlib.Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        ]
        browser = next((p for p in edge_paths if p.exists()), None)
        if browser is None:
            raise RuntimeError("No headless Edge/Chrome found for preview screenshot.")
        with tempfile.TemporaryDirectory(prefix="drawio_prev_") as tmp:
            hpath = pathlib.Path(tmp) / "preview.html"
            hpath.write_text(html_doc, encoding="utf-8")
            cmd = [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--force-device-scale-factor=2",
                f"--window-size={self.width},{self.height}",
                f"--screenshot={out_png}",
                hpath.as_uri(),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)


def build_architecture_drawio() -> tuple[pathlib.Path, pathlib.Path]:
    vis = _build_real_visuals()
    g = DrawioBuilder(width=1680, height=1135, bg="#F3F4F6")

    g.text_box(22, 14, 210, 34, "<b>BRAIN REWIRE v8.0-clean</b>", font_size=15, font_color="#0F2942", align="left")
    g.text_box(
        240, 10, 1200, 36,
        "<b>System Architecture: Continuous-Time Virtual Brain Twin Bridge &amp; Closed-Loop Two-Stage STC Cascade</b>",
        font_size=21, font_color="#111827", align="center",
    )
    g.text_box(
        240, 44, 1200, 22,
        "1,757 Real Human fMRI Scans &middot; 12 Public Cohorts (408 QC Subjects) &middot; TR = 0.555&ndash;3.0 s &middot; Horizons 20 min &rarr; 26 weeks &middot; Patch-1/2/3 Verified",
        font_size=12, font_color="#4B5563", align="center",
    )

    g.text_box(24, 74, 620, 24, "<b>Stage I &mdash; Two-Timescale Continuous-Time Virtual Brain Twin Bridge (Suite A: 25/25 Arms)</b>",
               font_size=13.5, font_color="#0F766E", align="left")
    g.image(655, 67, 505, 38, vis["eq_mou"])
    g.image(1192, 68, 464, 36, vis["eq_cayley"])

    in_fmri = g.rect(24, 110, 336, 222, "<b>Pre-Intervention Human fMRI BOLD</b>",
                     fill="#D5E8D4", stroke="#82B366", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=4)
    g.image(34, 138, 316, 102, vis["axial_prescan"], border="#111827")
    g.rect(36, 246, 152, 24, "Schaefer-200 7-Net", fill="#F8FAFC", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=10.5)
    g.rect(192, 246, 156, 24, "TR = 0.555&ndash;3.0 s", fill="#F8FAFC", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=10.5)
    g.rect(36, 272, 152, 24, "FC<sub>0</sub>, ALFF, Lag-1 Asym", fill="#F8FAFC", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=10.5)
    g.rect(192, 272, 156, 24, "Pre-Scan Only (Patch-2)", fill="#F8FAFC", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=10.5)
    g.text_box(36, 299, 312, 24, "<i>Real sub-cast1 pre-cast axial ALFF z-map (MNI152, z = -4, 24, 52)</i>",
               font_size=9.5, font_color="#374151", align="center")

    in_c0 = g.rect(24, 350, 336, 132, "<b>MICA-MICs Structural Prior C<sub>0</sub> (Static)</b>",
                   fill="#DAE8FC", stroke="#6C8EBF", stroke_width=1.8, font_size=12, valign="top", spacing_top=4)
    g.image(38, 378, 94, 94, vis["c0_heatmap"])
    g.rect(144, 382, 204, 38, "200&times;200 Diffusion Connectome<br/>(50 Healthy Adults)", fill="#F8FAFC", stroke="#6C8EBF", stroke_width=1.0, font_size=10.5)
    g.rect(144, 426, 204, 44, "Ridge Penalty Weights<br/>p<sub>ij</sub> = 1 + 6 exp(&minus;4 C<sub>0,ij</sub> / max C<sub>0</sub>)", fill="#F8FAFC", stroke="#6C8EBF", stroke_width=1.0, font_size=10)

    enc_j0 = g.rect(402, 110, 344, 186, "<b>Slow Directed Effective Generator J<sub>0</sub></b>",
                    fill="#D5E8D4", stroke="#82B366", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=4)
    g.rect(414, 140, 42, 142, "<b>25/25</b><br/>Arms", fill="#ECFDF5", stroke="#82B366", stroke_width=1.1, rounded=False, font_size=10.5)
    g.rect(456, 140, 278, 34, "Structurally Regularized Ridge M(TR)", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)
    g.rect(456, 176, 278, 34, "Spectral Guard (&rho;(M) &le; 0.94, Re &lambda; &ge; 0.08)", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)
    g.rect(456, 212, 278, 34, "Continuous Log: J<sub>0</sub> = Re(log M) / TR", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11, bold=True)
    g.rect(456, 248, 278, 34, "Hurwitz Margin: max Re &lambda;(J<sub>0</sub>) &le; &minus;0.08", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)

    enc_l0 = g.rect(402, 316, 344, 166, "<b>Fast Sub-TR Correlated Input &Sigma;<sub>in,0</sub> = L<sub>0</sub>L<sub>0</sub><sup>T</sup></b>",
                    fill="#DAE8FC", stroke="#6C8EBF", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=4)
    g.rect(414, 346, 42, 122, "<b>0.000</b><br/>Clip", fill="#EFF6FF", stroke="#6C8EBF", stroke_width=1.1, rounded=False, font_size=10.5)
    g.rect(456, 346, 278, 39, "Inverse Lyapunov: &Sigma;<sub>in,0</sub> = &Pi;<sub>&succeq;0</sub>(&minus;(J<sub>0</sub>&Sigma;<sub>0</sub> + &Sigma;<sub>0</sub>J<sub>0</sub><sup>T</sup>))", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=10.5)
    g.rect(456, 387, 278, 39, "Symmetric PSD Matrix Sqrt: L<sub>0</sub> = &Sigma;<sub>in,0</sub><sup>1/2</sup>", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11, bold=True)
    g.rect(456, 428, 278, 40, "Decompose: Local diag(L<sub>0</sub>) + Sub-TR L<sub>0,off</sub>", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)

    lat_twin = g.rect(794, 110, 354, 258, "<b>Personalized Virtual Brain Twin (J<sub>0</sub>, L<sub>0</sub>)</b>",
                      fill="#FFF2CC", stroke="#D6B656", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=4)
    g.image(879, 137, 184, 184, vis["glass_twin"], border="#D6B656")
    g.text_box(802, 323, 338, 38,
               "<b>Real 200-ROI Fitted W<sub>0</sub> Connectome (sub-cast1, top 0.8%)</b><br/><i>Test&ndash;Retest Fingerprinting: <b>94.2%</b> J<sub>0</sub> / <b>98.6%</b> Joint (n = 76)</i>",
               font_size=10, font_color="#374151", align="center")

    hex_cs = g.hexagon(794, 396, 354, 86,
                       "<b>Patch-1 Cayley&ndash;Smith Doubling</b><br/><span style='font-weight:400;font-size:10.5px'>12&ndash;16&times; Smith Squaring &middot; Zero eig() Backprop</span>",
                       fill="#E1D5E7", stroke="#9673A6", font_size=12.5, bold=False)

    dec_img_box = g.rect(1196, 110, 460, 178, "", fill="#FFFFFF", stroke="#B85450", stroke_width=1.2, dashed=True)
    g.image(1210, 116, 198, 166, vis["fc0_recon"])
    g.text_box(
        1414, 118, 234, 162,
        "<b>Exact Held-Out Baseline Fidelity</b><br/><br/>"
        "&bull; Static FC<sub>0</sub> <i>r</i> = <b>0.9539</b> (25/25)<br/>"
        "&bull; Homotopic MAE = <b>0.0453</b><br/>"
        "&nbsp;&nbsp;(4.4&times;&ndash;5.7&times; lower vs. diag-noise)<br/>"
        "&bull; Lag-TR <i>r</i> = <b>0.9423</b><br/>"
        "&bull; Lag-1 Asym <i>r</i> = <b>0.7612</b><br/>"
        "&bull; 0.18 s CPU fit &middot; <b>0.0000</b> PSD clip",
        font_size=10.5, font_color="#1F2937", align="left", valign="middle",
    )

    dec_tr = g.rect(1196, 306, 460, 176, "<b>Exact Continuous-Time TR-Matched Readout Decoder</b>",
                    fill="#F8CECC", stroke="#B85450", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=4)
    g.rect(1208, 336, 48, 134, "<b>Any</b><br/>TR", fill="#FEF2F2", stroke="#B85450", stroke_width=1.1, rounded=False, font_size=10.5)
    g.rect(1256, 336, 388, 32, "Exact Discrete Propagator: M(TR) = exp(J &middot; TR)", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)
    g.rect(1256, 370, 388, 32, "Stationary Zero-Lag FC<sub>0</sub> &amp; Regional ALFF = diag(&Sigma;<sub>0</sub>)", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)
    g.rect(1256, 404, 388, 32, "Directed Lag-1 Asymmetry: M(TR)&Sigma;<sub>0</sub> &minus; &Sigma;<sub>0</sub>M(TR)<sup>T</sup>", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)
    g.rect(1256, 438, 388, 32, "Unbiased Excess Redistribution Variance V&#770;<sub>unbiased</sub>", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, rounded=False, font_size=11)

    g.arrow(in_fmri, enc_j0, exit_xy=(1.0, 0.42), entry_xy=(0.0, 0.50))
    g.arrow(in_fmri, enc_l0, exit_xy=(1.0, 0.78), entry_xy=(0.0, 0.35))
    g.arrow(in_c0, enc_j0, exit_xy=(1.0, 0.35), entry_xy=(0.0, 0.76), waypoints=[(382, 396), (382, 251)])
    g.arrow(enc_j0, lat_twin, exit_xy=(1.0, 0.50), entry_xy=(0.0, 0.36))
    g.arrow(enc_l0, lat_twin, exit_xy=(1.0, 0.45), entry_xy=(0.0, 0.75), waypoints=[(768, 391), (768, 304)])
    g.arrow(lat_twin, hex_cs, exit_xy=(0.5, 1.0), entry_xy=(0.5, 0.0))
    g.arrow(hex_cs, dec_tr, exit_xy=(1.0, 0.5), entry_xy=(0.0, 0.75))
    g.arrow(dec_tr, dec_img_box, exit_xy=(0.5, 0.0), entry_xy=(0.5, 1.0))

    g.rect(24, 504, 1632, 2, "", fill="#CBD5E1", stroke="#CBD5E1", stroke_width=0.5, rounded=False)
    g.text_box(24, 514, 515, 24,
               "<b>Stage II &mdash; Closed-Loop STC-Inspired Cascade &amp; Nested Gate</b>",
               font_size=13.5, font_color="#B91C1C", align="left")
    g.image(742, 509, 535, 56, vis["eq_stc"])

    stim_box = g.rect(24, 570, 336, 224, "<b>A Priori Perturbation Physics u<sub>t</sub><sup>ext</sup></b>",
                      fill="#FFF2CC", stroke="#D6B656", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=4)
    g.image(34, 598, 316, 136, vis["linresp_glass"], border="#D6B656")
    g.text_box(34, 736, 316, 52,
               "<b>Frozen-J<sub>0</sub> Linear Response: &Delta;x = &minus;J<sub>0</sub><sup>&minus;1</sup> b<sub>stim</sub></b><br/>"
               "<i>Real ds008064 LH DLPFC rTMS propagation (MNI [&minus;44,40,29])<br/>Strict a priori anatomical targeting &middot; Zero post-scan peeking</i>",
               font_size=9.8, font_color="#374151", align="center")

    sched_box = g.rect(24, 810, 336, 142, "<b>Pulsed vs. Continuous Duty Schedules</b>",
                       fill="#FFF2CC", stroke="#D6B656", stroke_width=1.8, font_size=12, valign="top", spacing_top=4)
    g.rect(36, 840, 312, 28, "Acute Single-Session: 20&ndash;60 min (cTBS, 1 Hz rTMS, Motor, NF)", fill="#FFFFFF", stroke="#D6B656", stroke_width=1.0, rounded=False, font_size=10)
    g.rect(36, 872, 312, 28, "Multi-Week Pulsed: 30&ndash;60 min/d + 23 h rest (7 d &ndash; 26 w)", fill="#FFFFFF", stroke="#D6B656", stroke_width=1.0, rounded=False, font_size=10)
    g.rect(36, 904, 312, 36, "Continuous 24/7 Disuse: 14 d Arm Cast + 10 d Rebound<br/>ETD-Projective Macro-Cycle Integrator (182 d rel err 9.3&times;10<sup>&minus;4</sup>)", fill="#FFFFFF", stroke="#D6B656", stroke_width=1.0, rounded=False, font_size=9.8)

    gram_box = g.rect(396, 586, 284, 294, "<b>Closed-Loop Gram PSD Bridge</b>",
                      fill="#EAECEF", stroke="#6B7280", stroke_width=1.8, font_size=12.5, valign="top", spacing_top=6)
    g.image(404, 618, 268, 72, vis["eq_gram"])
    g.rect(410, 698, 256, 48, "Coupled Effective Wiring<br/>J<sub>t</sub> = &minus;diag(d<sub>0</sub>) + diag(g<sub>t</sub>)(W<sub>0</sub> &odot; R<sub>t</sub>)", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, font_size=10.5)
    g.rect(410, 754, 256, 48, "<b>Patch-1 Cayley&ndash;Smith Active Solve</b><br/>J<sub>t</sub>&Sigma;<sub>t</sub><sup>act</sup> + &Sigma;<sub>t</sub><sup>act</sup>J<sub>t</sub><sup>T</sup> + B<sub>t</sub>B<sub>t</sub><sup>T</sup> = 0", fill="#E1D5E7", stroke="#9673A6", stroke_width=1.2, font_size=10.5)
    g.rect(410, 810, 256, 54, "Exact Fixed Point at Rest (a<sub>t</sub> = 1)<br/><i>Gram B<sub>t</sub>B<sub>t</sub><sup>T</sup> guarantees SPD &forall;(R<sub>t</sub>, g<sub>t</sub>, u<sub>t</sub>)<br/>Zero eigenvalue clipping at any step</i>", fill="#FFFFFF", stroke="#6B7280", stroke_width=1.0, font_size=10)

    stc_outer = g.rect(738, 570, 472, 382, "<b>Closed-Loop 4-State STC-Inspired Cascade (ETD-Midpoint ODE)</b>",
                       fill="#F8CECC", stroke="#B85450", stroke_width=2.0, font_size=12.5, valign="top", spacing_top=5)

    g.rect(754, 602, 440, 152, "<b>Fast Labile Tagging &amp; Homeostatic Scaling (Hours)</b>",
           fill="#FFF5F5", stroke="#B85450", stroke_width=1.2, font_size=11.5, valign="top", spacing_top=4)
    n_z = g.ellipse(776, 632, 118, 48, "<b>Fast Tag z<sub>t</sub></b><br/><span style='font-size:10px'>&tau;<sub>z</sub> = 1.0 h</span>",
                    fill="#FFFFFF", stroke="#B85450", font_size=11, bold=False)
    n_bcm = g.rect(916, 636, 118, 40, "<b>Directed BCM</b><br/>&Phi;<sub>ij</sub>(a<sub>t</sub>, &theta;<sub>M</sub>; &rho;)",
                   fill="#FEF2F2", stroke="#B85450", stroke_width=1.1, font_size=10.3)
    n_g = g.ellipse(1054, 632, 122, 48, "<b>Homeostasis g<sub>t</sub></b><br/><span style='font-size:10px'>&tau;<sub>g</sub> = 3.0 h</span>",
                    fill="#FFFFFF", stroke="#B85450", font_size=11, bold=False)
    g.rect(780, 688, 396, 26, "Labile Tag ODE:  &tau;<sub>z</sub> dz<sub>ij</sub>/dt = &eta; &Phi;<sub>ij</sub> &minus; z<sub>ij</sub>   (early-LTP/LTD)", fill="#FFFFFF", stroke="#6B7280", stroke_width=0.9, rounded=False, font_size=10.3)
    g.rect(780, 718, 396, 26, "Nodal Gain ODE:  &tau;<sub>g</sub> d&ell;<sub>i</sub>/dt = &minus;&gamma;(a<sub>i</sub> &minus; 1) &minus; &ell;<sub>i</sub>,  g<sub>i</sub> = e<sup>&ell;<sub>i</sub></sup>  (&gt;90% overnight)", fill="#FFFFFF", stroke="#6B7280", stroke_width=0.9, rounded=False, font_size=10.1)

    g.rect(754, 770, 440, 166, "<b>Slow Structural Capture &amp; Metaplasticity (Days &rarr; Weeks)</b>",
           fill="#FFF5F5", stroke="#B85450", stroke_width=1.2, font_size=11.5, valign="top", spacing_top=4)
    n_c = g.ellipse(776, 800, 118, 48, "<b>Capture c<sub>t</sub></b><br/><span style='font-size:10px'>&tau;<sub>c</sub> = 7.0 d</span>",
                    fill="#FFFFFF", stroke="#B85450", font_size=11, bold=False)
    n_oja = g.rect(916, 804, 118, 40, "Oja Norm H<sub>ij</sub><br/>&amp; Decay &lambda;<sub>rec</sub>",
                   fill="#FEF2F2", stroke="#B85450", stroke_width=1.1, font_size=10.3)
    n_th = g.ellipse(1054, 800, 122, 48, "<b>Threshold &theta;<sub>M</sub></b><br/><span style='font-size:10px'>&tau;<sub>&theta;</sub> = 56.0 d</span>",
                     fill="#FFFFFF", stroke="#B85450", font_size=11, bold=False)
    g.rect(780, 860, 396, 28, "Consolidation ODE:  &tau;<sub>c</sub> dc<sub>ij</sub>/dt = &alpha; z<sub>ij</sub> &minus; &beta; H<sub>ij</sub>(R<sub>t</sub>, g<sub>t</sub>) &minus; &lambda;<sub>rec</sub> c<sub>ij</sub>", fill="#FFFFFF", stroke="#6B7280", stroke_width=0.9, rounded=False, font_size=10.2)
    g.rect(780, 894, 396, 30, "<b>Effective Multiplicative Coupling Gain:  R<sub>t,ij</sub> = clip<sub>smooth</sub>(1 + z<sub>t,ij</sub> + c<sub>t,ij</sub>)</b>", fill="#FFFBEB", stroke="#D6B656", stroke_width=1.2, rounded=False, font_size=10.3)

    g.arrow(n_bcm, n_z, exit_xy=(0.0, 0.5), entry_xy=(1.0, 0.5), stroke="#B85450", stroke_width=1.5)
    g.arrow(n_z, n_c, label="α", exit_xy=(0.0, 0.5), entry_xy=(0.0, 0.5),
            waypoints=[(763, 656), (763, 824)], label_pos=(763, 762), stroke="#B85450", stroke_width=1.9)
    g.arrow(n_oja, n_c, exit_xy=(0.0, 0.5), entry_xy=(1.0, 0.5), stroke="#B85450", stroke_width=1.5)
    g.arrow(n_th, n_bcm, exit_xy=(1.0, 0.5), entry_xy=(0.5, 0.0),
            waypoints=[(1186, 824), (1186, 622), (975, 622)], stroke="#B85450", stroke_width=1.3, dashed=True)

    adj_box = g.rect(1248, 570, 408, 96, "<b>Patch-1 Reverse-Mode Adjoint VJP</b>",
                     fill="#E1D5E7", stroke="#9673A6", stroke_width=1.8, font_size=12, valign="top", spacing_top=4)
    g.image(1258, 594, 240, 66, vis["eq_adj"])
    g.text_box(1502, 596, 148, 62,
               "<b>Zero eig() VJP</b><br/>Max rel err vs. FD:<br/><b>4.02&times;10<sup>&minus;8</sup></b> (&le;10<sup>&minus;7</sup>)",
               font_size=10.3, font_color="#1F2937", align="left")

    inv_box = g.rect(1248, 680, 408, 86, "<b>SEM-Whitened 6-Model Nested Gate (M<sub>0</sub> &subset; &hellip; &subset; M<sub>5</sub>)</b>",
                     fill="#EAECEF", stroke="#6B7280", stroke_width=1.8, font_size=11.5, valign="top", spacing_top=4)
    g.text_box(1254, 706, 396, 54,
               "Winner: <b>M3_STC_Core (&eta;, &alpha;, &gamma;)</b> &mdash; BIC, Coded &amp; Chen&ndash;Chen EBIC<br/>"
               "J7 &Delta;&chi;<sup>2</sup> = <b>+47.10</b> &middot; J11 = <b>+38.26</b> &middot; N=250 Perm <b>p = 0.0040</b> &middot; <b>0/6</b> Ctrl FA",
               font_size=10.1, font_color="#111827", align="center")

    out_box = g.rect(1248, 780, 408, 172, "<b>Predicted Multi-Horizon Rewiring (&Delta;FC<sub>0</sub>, &Delta;ALFF)</b>",
                     fill="#FFF2CC", stroke="#D6B656", stroke_width=1.8, font_size=12, valign="top", spacing_top=4)
    g.image(1260, 806, 384, 140, vis["cast_traj"])

    g.arrow(stim_box, gram_box, exit_xy=(1.0, 0.50), entry_xy=(0.0, 0.36))
    g.arrow(sched_box, gram_box, exit_xy=(1.0, 0.45), entry_xy=(0.0, 0.80), waypoints=[(378, 874), (378, 821)])
    g.arrow(lat_twin, gram_box, label="Frozen Twin (J0, L0)", exit_xy=(0.0, 0.90), entry_xy=(0.65, 0.0),
            waypoints=[(774, 342), (774, 494), (580, 494)], label_pos=(665, 488),
            stroke="#0F766E", stroke_width=1.9, dashed=True)
    g.arrow(gram_box, stc_outer, label="Activity a_t", exit_xy=(1.0, 0.42), entry_xy=(0.0, 0.37),
            label_pos=(709, 697), stroke="#111827", stroke_width=2.0)
    g.arrow(stc_outer, gram_box, label="Closed-Loop Feedback (R_t, g_t)", exit_xy=(0.35, 1.0), entry_xy=(0.50, 1.0),
            waypoints=[(903, 968), (538, 968)], label_pos=(720, 962), stroke="#B91C1C", stroke_width=2.0)
    g.arrow(stc_outer, adj_box, exit_xy=(1.0, 0.13), entry_xy=(0.0, 0.50))
    g.arrow(stc_outer, inv_box, exit_xy=(1.0, 0.40), entry_xy=(0.0, 0.50))
    g.arrow(stc_outer, out_box, exit_xy=(1.0, 0.77), entry_xy=(0.0, 0.50))
    g.arrow(adj_box, inv_box, exit_xy=(0.5, 1.0), entry_xy=(0.5, 0.0), stroke="#9673A6", stroke_width=1.5)
    g.arrow(inv_box, out_box, exit_xy=(0.5, 1.0), entry_xy=(0.5, 0.0), stroke="#4B5563", stroke_width=1.5)

    g.rect(24, 988, 1186, 38,
           "&bull; <b>Two-Timescale Virtual Brain Twin Bridge (Stage I):</b> Couples continuous-time Hurwitz <i>J</i><sub>0</sub> with full-PSD sub-TR <i>L</i><sub>0</sub> via Patch-1 Cayley&ndash;Smith doubling (25/25 arms, 0.0000 clip, <i>r</i> = 0.954, lag-1 asym <i>r</i> = 0.761, <b>98.6%</b> fingerprinting vs. 89.0% static carry-forward).",
           fill="#D5E8D4", stroke="#82B366", stroke_width=0.8, rounded=True, arc_size=18, font_size=10.8, align="left")
    g.rect(24, 1032, 1186, 38,
           "&bull; <b>STC-Inspired Closed-Loop 4-State Cascade (Stage II):</b> Fast labile tag (&tau;<sub>z</sub>=1 h) + slow structural capture (&tau;<sub>c</sub>=7 d) + fast homeostasis (&tau;<sub>g</sub>=3 h) + BCM threshold (&tau;<sub>&theta;</sub>=56 d) reconcile 20 min acute stimulation with 14 d casting and 26 w training via ETD-Projective macro-cycling.",
           fill="#F8CECC", stroke="#B85450", stroke_width=0.8, rounded=True, arc_size=18, font_size=10.8, align="left")
    g.rect(24, 1076, 1186, 38,
           "&bull; <b>Pre-Registered Audit Verdict (Audits 1&ndash;5):</b> M3_STC_Core wins BIC/EBIC unanimously (N=250 perm <i>p</i> = 0.0040; 0/6 control FA; +5.6%/+5.2% ds006693 DiD), while honestly documenting boundaries: modest LOIO, 1/11 single-arm power, 0/3 untouched Tgt MSE, and pooled single-scan swap null.",
           fill="#FFF2CC", stroke="#D6B656", stroke_width=0.8, rounded=True, arc_size=18, font_size=10.8, align="left")

    g.rect(1248, 988, 408, 126,
           "<b>Locked V8 Constants &amp; Audit Proof</b><br/>"
           "&bull; <b>Timescales (Gate A):</b> &tau;<sub>z</sub> = 1 h, &tau;<sub>c</sub> = 7 d, &tau;<sub>g</sub> = 3 h, &tau;<sub>&theta;</sub> = 56 d<br/>"
           "&bull; <b>Joint-11 M3 Fit:</b> &eta; = 1.485, &alpha; = 3.687, &gamma; = 1.978 (100% CI)<br/>"
           "&bull; <b>Adjoint VJP Error:</b> 4.02&times;10<sup>&minus;8</sup> &middot; <b>182 d ETD:</b> 9.25&times;10<sup>&minus;4</sup><br/>"
           "&bull; <b>Integrity:</b> 8 SHA-256 frozen modules &middot; 11/11 pytest PASS",
           fill="#FFFFFF", stroke="#4B5563", stroke_width=1.4, rounded=True, font_size=10.8, align="left", valign="middle")

    out_drawio = REPO_ROOT / "results/master_figures/brain_rewire_v8_architecture.drawio"
    out_preview = REPO_ROOT / "results/master_figures/brain_rewire_v8_architecture_preview.png"
    out_drawio.parent.mkdir(parents=True, exist_ok=True)
    out_drawio.write_text(g.to_drawio_xml(), encoding="utf-8")
    g.render_exact_html_preview(out_preview)
    print(f"[DrawIO] Saved editable diagram -> {out_drawio} ({out_drawio.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"[DrawIO] Saved exact preview PNG -> {out_preview} ({out_preview.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_drawio, out_preview


if __name__ == "__main__":
    build_architecture_drawio()
