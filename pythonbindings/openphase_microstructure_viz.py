#!/usr/bin/env python3
"""
OpenPhase Microstructure Analysis Suite — Auto-Plotting & Interactive HTML Dashboard.

Reads any directory produced by OpenPhase's MicrostructureAnalyzer / MicrostructurePostProcess
and generates:
  - Publication-grade figures (PNG / SVG / PDF) for all present analysis modules
  - A self-contained interactive HTML report (MicrostructureReport.html)
  - Optional HDF5 .dream3d conversion from .dream3d.json + .bin bundles (when h5py is installed)

Usage:
  python3 openphase_microstructure_viz.py <analysis_dir> [--out <report_dir>] [--format png] [--dream3d]
"""

import argparse
import base64
import csv
import glob
import html
import json
import math
import os
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def _setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })


def _read_csv_rows(path):
    rows = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            parsed = {}
            for k, v in r.items():
                if k is None:
                    continue
                k = k.strip()
                v = (v or "").strip()
                try:
                    parsed[k] = float(v)
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
    return rows


def _latest_matching(directory, pattern):
    files = sorted(glob.glob(os.path.join(directory, pattern)))
    return files[-1] if files else None


def _encode_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def _mackenzie_cubic_pdf(theta_deg):
    """Exact Mackenzie (1958) random cubic disorientation PDF (per degree)."""
    t = np.radians(theta_deg)
    pdf = np.zeros_like(t, dtype=float)
    s2 = math.sqrt(2.0)
    a = s2 - 1.0
    for idx, th in enumerate(t):
        if th <= 0.0 or th >= math.radians(62.80):
            continue
        c1 = 1.0 - math.cos(th)
        if th <= math.pi / 4.0:
            pdf[idx] = (2.0 / 15.0) * (1.0 - math.cos(th)) * 180.0 / math.pi * (15.0 * 12.0 / math.pi)
            # Exact simplified: (24/pi)*(1 - cos th) for th <= 45 deg
            pdf[idx] = (24.0 / math.pi) * c1 * (math.pi / 180.0)
        else:
            R = math.tan(0.5 * th)
            if R <= a:
                frac = 1.0
            else:
                n = 28
                dphi = (math.pi / 4.0) / n
                area = 0.0
                for ip in range(n):
                    phi = (ip + 0.5) * dphi
                    cp, sp = math.cos(phi), math.sin(phi)
                    u_max = sp / math.sqrt(1.0 + sp * sp)
                    du = u_max / n
                    for iu in range(n):
                        u = (iu + 0.5) * du
                        s = math.sqrt(max(0.0, 1.0 - u * u))
                        x, y, z = R * s * cp, R * s * sp, R * u
                        if x <= a and (x + y + z) <= 1.0:
                            area += du * dphi
                frac = area / (math.pi / 12.0)
            pdf[idx] = (24.0 / math.pi) * c1 * max(0.0, frac) * (math.pi / 180.0)
    return pdf


def _cubic_ipf_rgb(phi1, Phi, phi2, ref=(0.0, 0.0, 1.0)):
    """Exact cubic standard stereographic triangle IPF RGB from Bunge Euler radians."""
    c1, s1 = np.cos(phi1), np.sin(phi1)
    c, s = np.cos(Phi), np.sin(Phi)
    c2, s2 = np.cos(phi2), np.sin(phi2)
    # Passive matrix g (sample -> crystal) applied to ref=(0,0,1) gives column 2:
    # (sin(Phi)*sin(phi2), sin(Phi)*cos(phi2), cos(Phi))
    hx = np.abs(s * s2)
    hy = np.abs(s * c2)
    hz = np.abs(c)
    arr = np.sort(np.stack([hx, hy, hz], axis=-1), axis=-1)
    cy, cx, cz = arr[..., 0], arr[..., 1], arr[..., 2]
    r = np.maximum(0.0, cz - cx)
    g = np.maximum(0.0, cx - cy)
    b = np.maximum(0.0, cy)
    rgb = np.sqrt(np.stack([r, g, b], axis=-1))
    mx = np.maximum(np.max(rgb, axis=-1, keepdims=True), 1e-12)
    return np.clip(rgb / mx, 0.0, 1.0)


def plot_morphology(analysis_dir, report, out_dir, fmt):
    grains_csv = _latest_matching(analysis_dir, "Grains_*.csv")
    morph = report.get("morphology", {})
    if not grains_csv and not morph:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax0, ax1 = axes

    if grains_csv:
        rows = _read_csv_rows(grains_csv)
        diams = np.array([
            r.get("equiv_diameter", r.get("EquivDiameter", 0.0))
            for r in rows if r.get("equiv_diameter", r.get("EquivDiameter", 0.0)) > 0
        ])
        if len(diams) > 0:
            mean_d = float(np.mean(diams))
            u = diams / max(mean_d, 1e-30)
            ax0.hist(u, bins=min(25, max(8, len(u) // 3)), density=True,
                     color="#3b82f6", alpha=0.65, edgecolor="#1e3a8a", label=f"OpenPhase (N={len(u)})")
            xs = np.linspace(0.02, max(2.6, float(np.max(u)) * 1.1), 200)
            sf = morph.get("size_fit", {})
            sig = sf.get("lognormal_sigma", float(np.std(np.log(np.maximum(u, 1e-9)))))
            if sig > 1e-4:
                mu = -0.5 * sig * sig
                ln_pdf = np.exp(-0.5 * ((np.log(xs) - mu) / sig) ** 2) / (xs * sig * math.sqrt(2 * math.pi))
                ax0.plot(xs, ln_pdf, color="#dc2626", lw=2.0, label=f"Log-Normal ($\\sigma$={sig:.2f})")
            ax0.axvline(1.0, color="#111827", ls=":", lw=1.2, label="Mean $\\langle D \\rangle$")
            ax0.set_xlabel("Normalized Grain Diameter $D / \\langle D \\rangle$")
            ax0.set_ylabel("Probability Density")
            ax0.set_title("Normalized Grain Size Distribution")
            ax0.legend(frameon=False, fontsize=8.5)
    else:
        ax0.text(0.5, 0.5, "No per-grain CSV found", ha="center", va="center")
        ax0.set_title("Grain Size Distribution")

    # Right panel: Zingg shape classes or key diameter quantiles
    zingg = morph.get("shape", {}).get("zingg", {})
    if zingg and sum(zingg.values()) > 0:
        labels = ["Equiaxed", "Prolate", "Oblate", "Bladed"]
        vals = [zingg.get(k.lower(), 0) for k in labels]
        colors = ["#10b981", "#3b82f6", "#f59e0b", "#ef4444"]
        bars = ax1.bar(labels, vals, color=colors, edgecolor="#1f2937", alpha=0.85)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.02 * max(vals), f"{int(v)}",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax1.set_ylabel("Grain Count")
        ax1.set_title("Zingg 3D/2D Grain Shape Classification")
    else:
        ax1.axis("off")

    fig.tight_layout()
    out_path = os.path.join(out_dir, f"panel_morphology.{fmt}")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_crystallography(analysis_dir, report, out_dir, fmt):
    cryst = report.get("crystallography", {})
    bnd_csv = _latest_matching(analysis_dir, "Boundaries_*.csv")
    if not cryst and not bnd_csv:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    ax0, ax1 = axes

    if bnd_csv:
        rows = _read_csv_rows(bnd_csv)
        angles = np.array([
            r.get("disorientation_deg", r.get("DisorientationDeg", 0.0))
            for r in rows if r.get("area", r.get("Area", 0.0)) > 0
        ])
        weights = np.array([
            r.get("area", r.get("Area", 1.0))
            for r in rows if r.get("area", r.get("Area", 0.0)) > 0
        ])
        if len(angles) > 0:
            ax0.hist(angles, bins=24, range=(0, max(65.0, float(np.max(angles)) + 2.0)),
                     weights=weights, density=True, color="#6366f1", alpha=0.65,
                     edgecolor="#312e81", label="Area-weighted MAD")
            th = np.linspace(0.5, 62.7, 200)
            ax0.plot(th, _mackenzie_cubic_pdf(th), color="#dc2626", lw=2.0, label="Mackenzie (1958)")
            ax0.set_xlabel("Disorientation Angle $\\theta$ [deg]")
            ax0.set_ylabel("Probability Density [deg$^{-1}$]")
            ax0.set_title("Misorientation Angle Distribution (MAD)")
            ax0.legend(frameon=False, fontsize=8.5)
    else:
        ax0.text(0.5, 0.5, "No Boundaries CSV found", ha="center", va="center")
        ax0.set_title("Misorientation Distribution")

    # Right panel: Herring inverted energies if available, else GB character breakdown
    herring = cryst.get("herring_inversion", {})
    energies = herring.get("energies", [])
    if energies:
        names = [e["class"] for e in energies]
        vals = [e["rel_energy"] for e in energies]
        errs = [e.get("std_err", 0.0) for e in energies]
        ax1.bar(names, vals, yerr=errs, capsize=4, color="#0ea5e9", edgecolor="#0c4a6e", alpha=0.85)
        ax1.axhline(1.0, color="#6b7280", ls="--", lw=1.1)
        ax1.set_ylabel("Relative Energy $\\gamma / \\gamma_{\\mathrm{ref}}$")
        ax1.set_title(f"Herring GB Energy Inversion (N={herring.get('junctions_used', 0)} TJs)")
    else:
        cats = ["LAGB", "HAGB", "Total CSL", "Sigma3"]
        vals = [
            cryst.get("lagb_area_frac", 0.0) * 100.0,
            cryst.get("hagb_area_frac", 0.0) * 100.0,
            cryst.get("total_csl_area_frac", 0.0) * 100.0,
            cryst.get("sigma3_area_frac", 0.0) * 100.0,
        ]
        ax1.bar(cats, vals, color=["#60a5fa", "#2563eb", "#f59e0b", "#ef4444"], edgecolor="#1f2937")
        ax1.set_ylabel("Boundary Area Fraction [%]")
        ax1.set_title("Grain Boundary Character Breakdown")

    fig.tight_layout()
    out_path = os.path.join(out_dir, f"panel_crystallography.{fmt}")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_spatial_spectral(analysis_dir, report, out_dir, fmt):
    s2_csv = _latest_matching(analysis_dir, "S2_*.csv")
    sk_csv = _latest_matching(analysis_dir, "StructureFactor_*.csv") or _latest_matching(analysis_dir, "Sk_*.csv")
    if not s2_csv and not sk_csv:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax0, ax1 = axes

    if s2_csv:
        rows = _read_csv_rows(s2_csv)
        r = [row.get("radius", row.get("Radius", 0.0)) for row in rows]
        s2 = [row.get("S2_radial", row.get("S2_Radial", 0.0)) for row in rows]
        if r:
            ax0.plot(r, s2, color="#2563eb", lw=2.2, marker="o", ms=3.5, label="$S_2(r)$")
            ax0.set_xlabel("Lag Distance $r$")
            ax0.set_ylabel("$S_2(r)$")
            ax0.set_title("FFTW3 Two-Point Autocorrelation $S_2(r)$")
            ax0.legend(frameon=False)
    else:
        ax0.axis("off")

    if sk_csv:
        rows = _read_csv_rows(sk_csv)
        k = [row.get("k", row.get("Wavenumber", 0.0)) for row in rows]
        sk = [row.get("S_k", row.get("Sk_Radial", 0.0)) for row in rows]
        if k:
            ax1.semilogy(k, np.maximum(sk, 1e-18), color="#7c3aed", lw=2.2, label="$S(k)$")
            ax1.set_xlabel("Wavenumber $k$")
            ax1.set_ylabel("Structure Factor $S(k)$")
            ax1.set_title("3D/2D Isotropic Structure Factor $S(k)$")
            ax1.legend(frameon=False)
    else:
        ax1.axis("off")

    fig.tight_layout()
    out_path = os.path.join(out_dir, f"panel_spatial_spectral.{fmt}")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_homogenization(report, out_dir, fmt):
    hom = report.get("homogenization", {})
    if not hom:
        return None

    has_k = "conductivity" in hom
    has_e = "elasticity" in hom
    if not has_k and not has_e:
        return None

    ncols = int(has_k) + int(has_e)
    fig, axes = plt.subplots(1, ncols, figsize=(5.8 * ncols, 4.2))
    if ncols == 1:
        axes = [axes]
    ax_idx = 0

    if has_k:
        ax = axes[ax_idx]; ax_idx += 1
        k = hom["conductivity"]
        labels = ["Wiener\nLower", "HS\nLower", "FFT $K_{\\mathrm{iso}}$", "HS\nUpper", "Wiener\nUpper"]
        vals = [k["wiener_lower"], k["hs_lower"], k["isotropic_avg"], k["hs_upper"], k["wiener_upper"]]
        cols = ["#94a3b8", "#60a5fa", "#16a34a", "#60a5fa", "#94a3b8"]
        bars = ax.bar(labels, vals, color=cols, edgecolor="#1f2937", alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3g}", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylabel("Effective Conductivity")
        ax.set_title(f"FFT Homogenized Conductivity (iter={k['iterations']})")

    if has_e:
        ax = axes[ax_idx]
        e = hom["elasticity"]
        x = np.arange(2)
        w = 0.16
        ax.bar(x - 2*w, [e["reuss_bulk"]/1e9, e["reuss_shear"]/1e9], w, label="Reuss", color="#94a3b8")
        ax.bar(x - 1*w, [e["hs_bulk_lower"]/1e9, e["hs_shear_lower"]/1e9], w, label="HS-", color="#60a5fa")
        ax.bar(x,       [e["bulk_modulus"]/1e9, e["shear_modulus"]/1e9], w, label="FFT Eff.", color="#16a34a", edgecolor="#14532d")
        ax.bar(x + 1*w, [e["hs_bulk_upper"]/1e9, e["hs_shear_upper"]/1e9], w, label="HS+", color="#2563eb")
        ax.bar(x + 2*w, [e["voigt_bulk"]/1e9, e["voigt_shear"]/1e9], w, label="Voigt", color="#475569")
        ax.set_xticks(x)
        ax.set_xticklabels(["Bulk Modulus $K$", "Shear Modulus $G$"])
        ax.set_ylabel("Modulus [GPa]")
        ax.set_title(f"FFT Elastic Homogenization ($\\nu$={e['poissons_ratio']:.3f})")
        ax.legend(frameon=False, fontsize=8, ncol=3)

    fig.tight_layout()
    out_path = os.path.join(out_dir, f"panel_homogenization.{fmt}")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_kinetics(analysis_dir, out_dir, fmt):
    sum_csv = os.path.join(analysis_dir, "MicrostructureSummary.csv")
    if not os.path.exists(sum_csv):
        return None
    rows = _read_csv_rows(sum_csv)
    if len(rows) < 2:
        return None

    times = [r.get("time", r.get("Time", r.get("tStep", i))) for i, r in enumerate(rows)]
    dmean = [r.get("mean_diam", r.get("MeanDiameter", 0.0)) * 1e6 for r in rows]
    ngrn = [r.get("active_grains", r.get("ActiveGrains", 0.0)) for r in rows]

    fig, ax1 = plt.subplots(figsize=(8.0, 4.0))
    l1 = ax1.plot(times, dmean, color="#2563eb", lw=2.2, marker="o", ms=4, label="Mean Diameter $\\langle D \\rangle$")
    ax1.set_xlabel("Simulation Time [s]")
    ax1.set_ylabel("Mean Equivalent Diameter [$\\mu$m]", color="#2563eb")
    ax2 = ax1.twinx()
    l2 = ax2.plot(times, ngrn, color="#dc2626", lw=2.0, ls="--", marker="s", ms=4, label="Active Grain Count $N(t)$")
    ax2.set_ylabel("Active Grain Count $N(t)$", color="#dc2626")
    ax2.spines["top"].set_visible(False)
    lines = l1 + l2
    ax1.legend(lines, [l.get_label() for l in lines], frameon=False, loc="best")
    ax1.set_title("Microstructure Coarsening & Grain Growth Kinetics")
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"panel_kinetics.{fmt}")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_ebsd_ang(analysis_dir, out_dir, fmt):
    ang_file = _latest_matching(analysis_dir, "EBSD_*.ang")
    if not ang_file:
        return None
    xs, ys, p1s, Ps, p2s = [], [], [], [], []
    with open(ang_file, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) >= 5:
                p1s.append(float(parts[0]))
                Ps.append(float(parts[1]))
                p2s.append(float(parts[2]))
                xs.append(float(parts[3]))
                ys.append(float(parts[4]))
    if not xs:
        return None
    ux = np.unique(np.round(xs, 12))
    uy = np.unique(np.round(ys, 12))
    nx, ny = len(ux), len(uy)
    if nx * ny != len(xs) or nx < 2 or ny < 2:
        return None
    rgb = _cubic_ipf_rgb(np.array(p1s), np.array(Ps), np.array(p2s))
    img = rgb.reshape(ny, nx, 3)

    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.imshow(img, origin="lower", interpolation="nearest")
    ax.set_title(f"Virtual EBSD IPF-Z ({os.path.basename(ang_file)})")
    ax.set_xlabel("X [voxels]")
    ax.set_ylabel("Y [voxels]")
    ax.grid(False)
    fig.tight_layout()
    out_path = os.path.join(out_dir, f"panel_ebsd_ipfz.{fmt}")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def convert_dream3d_bundle_to_h5(meta_json_path):
    """Converts an OpenPhase .dream3d.json + .bin bundle to a native HDF5 .dream3d file (requires h5py)."""
    try:
        import h5py
    except ImportError:
        return None

    with open(meta_json_path, "r") as f:
        meta = json.load(f)
    base_dir = os.path.dirname(meta_json_path)
    out_h5 = meta_json_path.replace(".dream3d.json", ".dream3d")
    nx, ny, nz = meta["Dimensions"]

    with h5py.File(out_h5, "w") as hf:
        dc = hf.create_group("DataContainers/ImageDataContainer")
        geom = dc.create_group("_SIMPL_GEOMETRY")
        geom.create_dataset("DIMENSIONS", data=np.array([nx, ny, nz], dtype=np.int64))
        geom.create_dataset("SPACING", data=np.array(meta["Spacing"], dtype=np.float32))
        geom.create_dataset("ORIGIN", data=np.array(meta["Origin"], dtype=np.float32))
        cd = dc.create_group("CellData")
        for name, spec in meta["CellData"].items():
            raw = np.fromfile(os.path.join(base_dir, spec["file"]), dtype=spec["dtype"])
            comps = int(spec["components"])
            shape = (nz, ny, nx, comps) if comps > 1 else (nz, ny, nx)
            cd.create_dataset(name, data=raw.reshape(shape))
    return out_h5


def _build_html_dashboard(report, figures, analysis_dir, out_html):
    cards = []
    grid = report.get("grid", {})
    if grid:
        cards.append(("Grid", f"{grid.get('Nx',0)}×{grid.get('Ny',0)}×{grid.get('Nz',0)}", f"dx = {grid.get('dx',0):.3g} m"))
    morph = report.get("morphology", {})
    if morph:
        cards.append(("Active Grains", str(morph.get("active_grains", 0)), f"ASTM G = {morph.get('intercepts',{}).get('ASTM_G',0):.2f}"))
        cards.append(("Mean Diameter", f"{morph.get('diameter',{}).get('mean',0):.4g}", f"D50 = {morph.get('diameter',{}).get('median',0):.4g}"))
    topo = report.get("topology", {})
    if topo:
        cards.append(("Boundaries / TJs", f"{topo.get('num_boundaries',0)} / {topo.get('num_triple_junctions',0)}",
                      f"Dihedral = {topo.get('mean_dihedral_deg',0):.1f}°"))
    cryst = report.get("crystallography", {})
    if cryst:
        cards.append(("Mean Disorientation", f"{cryst.get('mean_disorientation_deg',0):.2f}°",
                      f"Texture J = {cryst.get('texture_index_J',1):.2f}"))
    hom = report.get("homogenization", {})
    if "conductivity" in hom:
        cards.append(("Eff. Conductivity", f"{hom['conductivity'].get('isotropic_avg',0):.4g}",
                      f"Bounds OK: {hom['conductivity'].get('bounds_satisfied', False)}"))
    if "elasticity" in hom:
        e = hom["elasticity"]
        cards.append(("Eff. Bulk / Shear", f"{e.get('bulk_modulus',0)/1e9:.2f} / {e.get('shear_modulus',0)/1e9:.2f} GPa",
                      f"ν = {e.get('poissons_ratio',0):.3f}"))

    card_html = "\n".join(
        f'<div class="card"><div class="label">{html.escape(k)}</div>'
        f'<div class="value">{html.escape(v)}</div>'
        f'<div class="sub">{html.escape(s)}</div></div>'
        for k, v, s in cards
    )

    fig_html = []
    for title, path in figures:
        if path and os.path.exists(path) and path.lower().endswith(".png"):
            b64 = _encode_image_b64(path)
            fig_html.append(
                f'<section class="panel"><h2>{html.escape(title)}</h2>'
                f'<img src="data:image/png;base64,{b64}" alt="{html.escape(title)}"/></section>'
            )

    raw_json = html.escape(json.dumps(report, indent=2))
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>OpenPhase Microstructure Analysis Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         margin: 0; padding: 24px; background: #f8fafc; color: #0f172a; }}
  header {{ max-width: 1200px; margin: 0 auto 20px; border-bottom: 2px solid #e2e8f0; padding-bottom: 12px; }}
  h1 {{ margin: 0 0 4px; font-size: 1.7rem; color: #1e293b; }}
  .meta {{ color: #64748b; font-size: 0.9rem; }}
  .cards {{ max-width: 1200px; margin: 0 auto 24px; display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
           padding: 14px 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.06); }}
  .card .label {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: .04em; color: #64748b; }}
  .card .value {{ font-size: 1.35rem; font-weight: 700; color: #0f172a; margin: 4px 0; }}
  .card .sub {{ font-size: 0.82rem; color: #475569; }}
  .panel {{ max-width: 1200px; margin: 0 auto 22px; background: #ffffff; border: 1px solid #e2e8f0;
            border-radius: 10px; padding: 16px 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.05); }}
  .panel h2 {{ margin: 0 0 12px; font-size: 1.15rem; color: #1e293b; }}
  .panel img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  details {{ max-width: 1200px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0;
             border-radius: 10px; padding: 14px 18px; }}
  summary {{ cursor: pointer; font-weight: 600; color: #334155; }}
  pre {{ background: #0f172a; color: #e2e8f0; padding: 14px; border-radius: 8px;
         overflow-x: auto; font-size: 0.82rem; }}
</style>
</head>
<body>
<header>
  <h1>OpenPhase Microstructure Analysis Dashboard</h1>
  <div class="meta">Source: {html.escape(os.path.abspath(analysis_dir))} &bull;
    TimeStep: {report.get('time_step', 0)} &bull; Time: {report.get('time', 0.0):.6g}</div>
</header>
<div class="cards">{card_html}</div>
{''.join(fig_html)}
<details>
  <summary>Full JSON Snapshot Report</summary>
  <pre>{raw_json}</pre>
</details>
</body>
</html>
"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_html


def generate_report(analysis_dir, out_dir=None, fmt="png", convert_dream3d=False):
    _setup_style()
    out_dir = out_dir or os.path.join(analysis_dir, "Report")
    os.makedirs(out_dir, exist_ok=True)

    json_file = _latest_matching(analysis_dir, "MicrostructureReport_*.json")
    if not json_file:
        json_file = _latest_matching(analysis_dir, "*.json")
    report = {}
    if json_file:
        with open(json_file, "r") as f:
            report = json.load(f)

    figures = []
    p = plot_ebsd_ang(analysis_dir, out_dir, fmt)
    if p:
        figures.append(("Virtual EBSD Orientation Map (IPF-Z)", p))
    p = plot_morphology(analysis_dir, report, out_dir, fmt)
    if p:
        figures.append(("Grain Size Distribution & Morphology", p))
    p = plot_crystallography(analysis_dir, report, out_dir, fmt)
    if p:
        figures.append(("Crystallography, Misorientation & GB Energies", p))
    p = plot_spatial_spectral(analysis_dir, report, out_dir, fmt)
    if p:
        figures.append(("FFTW3 Two-Point Correlation & Structure Factor", p))
    p = plot_homogenization(report, out_dir, fmt)
    if p:
        figures.append(("FFT Effective Property Homogenization & Bounds", p))
    p = plot_kinetics(analysis_dir, out_dir, fmt)
    if p:
        figures.append(("Temporal Evolution & Coarsening Kinetics", p))

    if convert_dream3d:
        for d3 in sorted(glob.glob(os.path.join(analysis_dir, "*.dream3d.json"))):
            h5 = convert_dream3d_bundle_to_h5(d3)
            if h5:
                print(f"Converted DREAM.3D HDF5: {h5}")

    out_html = os.path.join(out_dir, "MicrostructureReport.html")
    _build_html_dashboard(report, figures, analysis_dir, out_html)
    print(f"Generated {len(figures)} figure(s) and interactive dashboard: {out_html}")
    return out_html, figures


def main():
    ap = argparse.ArgumentParser(description="OpenPhase Microstructure Auto-Plotting & HTML Dashboard")
    ap.add_argument("analysis_dir", help="Directory containing OpenPhase MicrostructureAnalysis outputs")
    ap.add_argument("--out", default=None, help="Output directory for figures & HTML report")
    ap.add_argument("--format", default="png", choices=["png", "svg", "pdf"], help="Figure format")
    ap.add_argument("--dream3d", action="store_true", help="Convert .dream3d.json bundles to HDF5 .dream3d")
    args = ap.parse_args()
    generate_report(args.analysis_dir, args.out, args.format, args.dream3d)


if __name__ == "__main__":
    main()
