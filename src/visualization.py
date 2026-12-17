"""
Matplotlib plotting helpers and animation builders for the LPBF digital twin.
All figures use a white background, Times New Roman text, STIX math,
large bold data labels, and explicit spacing to avoid text overlap.
"""

import os
import io
import base64
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from .materials import ALLOYS
from .geometries import COMPONENTS, build_component_mask
from .validation import eagar_tsai_melt_pool


PALETTE = ["#1B4F72", "#922B21", "#117A65", "#7D3C98", "#B9770E", "#2E4053"]
MARKERS = ["o", "s", "^", "D", "P", "X"]


def configure_q1_matplotlib() -> None:
    """Apply consistent Times New Roman and STIX formatting across all figures."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.weight": "bold",
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.2,
        "legend.fontsize": 9.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _bold_ticks(ax) -> None:
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")
        tick.set_fontname("Times New Roman")


def plot_process_window(out_dir: str) -> str:
    """Plot energy-density process window and diffusivity vs. stress susceptibility."""
    configure_q1_matplotlib()
    alloy_keys = list(ALLOYS.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    ax1.axvspan(150, 320, color="#E8F8F5", alpha=0.65, label="Conduction-Optimal LED Band")
    ax1.axhspan(45, 115, color="#FEF9E7", alpha=0.55, label="Standard LPBF VED Band")

    offsets_a = {
        "Ti-6Al-4V": (-72, 46),
        "AlSi10Mg": (18, -42),
        "IN718": (118, -18),
        "SS316L": (112, 26),
        "IN625": (62, 50),
        "CuCr1Zr": (-108, -48),
    }

    for i, a_key in enumerate(alloy_keys):
        p = ALLOYS[a_key]
        ax1.scatter(
            p["LED"], p["VED"], s=170, color=PALETTE[i], marker=MARKERS[i],
            edgecolors="black", linewidth=1.1, zorder=5, label=a_key
        )
        dx, dy = offsets_a[a_key]
        ax1.annotate(
            f"{a_key}\n({p['P']:.0f} W, {p['v']:.0f} mm/s)",
            xy=(p["LED"], p["VED"]),
            xytext=(p["LED"] + dx, p["VED"] + dy),
            fontsize=9.5, fontweight="bold", color=PALETTE[i],
            ha="center", family="Times New Roman",
            arrowprops=dict(arrowstyle="-", color=PALETTE[i], lw=0.9, alpha=0.85),
        )

    ax1.set_xlabel(r"Linear Energy Density, $\mathrm{LED} = P/v\ (\mathrm{J/m})$")
    ax1.set_ylabel(r"Volumetric Energy Density, $\mathrm{VED}\ (\mathrm{J/mm^3})$")
    ax1.set_title("(a) Multi-Alloy LPBF Process Parameter Space")
    ax1.set_xlim(30, 920)
    ax1.set_ylim(-5, 360)
    _bold_ticks(ax1)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.96, ncol=2, fontsize=9.0)

    offsets_b = {
        "Ti-6Al-4V": (1.22, 0.35),
        "IN718": (1.24, 0.05),
        "IN625": (1.24, 0.15),
        "SS316L": (1.24, -0.15),
        "AlSi10Mg": (0.68, 0.72),
        "CuCr1Zr": (0.66, -0.95),
    }
    for i, a_key in enumerate(alloy_keys):
        p = ALLOYS[a_key]
        x_val = p["alpha_th"] * 1e6
        y_val = p["thermo_elastic_idx"]
        sz = p["sigma_y"] * 0.28
        ax2.scatter(
            x_val, y_val, s=sz, color=PALETTE[i], marker=MARKERS[i],
            edgecolors="black", linewidth=1.1, zorder=5
        )
        mul_x, add_y = offsets_b[a_key]
        ax2.annotate(
            f"{a_key}\n($\\sigma_y={p['sigma_y']:.0f}$ MPa)",
            xy=(x_val, y_val),
            xytext=(x_val * mul_x, y_val + add_y),
            fontsize=9.5, fontweight="bold", color=PALETTE[i], family="Times New Roman",
            arrowprops=dict(arrowstyle="-", color=PALETTE[i], lw=0.9, alpha=0.85),
        )

    ax2.set_xscale("log")
    ax2.set_xlabel(r"Thermal Diffusivity $\alpha = k/(\rho c_p)\ (\mathrm{mm^2/s,\ log\ scale})$")
    ax2.set_ylabel(r"Thermo-Elastic Index $E \alpha_{\mathrm{CTE}} \Delta T_m / \sigma_y$")
    ax2.set_title("(b) Thermophysical Diffusivity vs. Stress Susceptibility")
    ax2.set_xlim(3.0, 165.0)
    ax2.set_ylim(0.7, 9.5)
    _bold_ticks(ax2)

    plt.tight_layout(pad=1.6)
    fpath = os.path.join(out_dir, "Fig_Process_Window_MultiAlloy.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_experimental_validation(df_val, out_dir: str) -> str:
    """Plot un-fudged 3D Eagar-Tsai predictions against literature benchmarks."""
    configure_q1_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    exp_vals = df_val["Experimental"].values
    sim_vals = df_val["Eagar-Tsai Physics"].values
    err_vals = df_val["Rel. Error (%)"].values
    b_labels = [
        f"{r['Benchmark']}: {r['Alloy']} ({'W' if 'Width' in r['Quantity'] else 'D'})"
        for _, r in df_val.iterrows()
    ]

    lim_v = [0, max(exp_vals.max(), sim_vals.max()) * 1.18]
    ax1.plot(lim_v, lim_v, "k--", lw=1.4, label="1:1 Exact Agreement")
    ax1.fill_between(lim_v, [l * 0.90 for l in lim_v], [l * 1.10 for l in lim_v], color="#D4EFDF", alpha=0.55, label=r"$\pm 10\%$ Band")
    ax1.fill_between(lim_v, [l * 0.80 for l in lim_v], [l * 1.20 for l in lim_v], color="#FEF9E7", alpha=0.45, label=r"$\pm 20\%$ Band")

    offsets = {
        "B1": (-28, 12),
        "B2": (10, -14),
        "B3": (-30, 12),
        "B4": (12, -12),
        "B5": (-30, 12),
        "B6": (14, -4),
    }
    for i, row in df_val.iterrows():
        ax1.scatter(
            row["Experimental"], row["Eagar-Tsai Physics"],
            s=120, color=PALETTE[i % len(PALETTE)], marker=MARKERS[i % len(MARKERS)],
            edgecolors="black", lw=1.0, zorder=5
        )
        dx, dy = offsets.get(row["Benchmark"], (8, 8))
        ax1.annotate(
            row["Benchmark"],
            xy=(row["Experimental"], row["Eagar-Tsai Physics"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=10.0, fontweight="bold", family="Times New Roman",
            arrowprops=dict(arrowstyle="-", lw=0.8, color="gray"),
        )

    ax1.set_xlabel(r"Published Experimental Value ($\mu\mathrm{m}$)")
    ax1.set_ylabel(r"Eagar-Tsai 3D Physics Prediction ($\mu\mathrm{m}$)")
    ax1.set_title(f"(a) Un-Fudged Literature Parity ({len(df_val)} Benchmarks)")
    ax1.set_xlim(lim_v)
    ax1.set_ylim(lim_v)
    _bold_ticks(ax1)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=9.5)

    bars = ax2.barh(b_labels, err_vals, color="#1F618D", edgecolor="black", lw=0.9, height=0.58)
    ax2.axvline(10.0, color="#B9770E", linestyle=":", lw=1.8, label="10% Conduction Reference")
    ax2.axvline(20.0, color="#C0392B", linestyle="--", lw=1.8, label="20% High-Pe Ceiling")
    for b, e in zip(bars, err_vals):
        ax2.text(e + 0.45, b.get_y() + b.get_height() / 2, f"{e:.2f}%",
                 va="center", fontsize=10.0, fontweight="bold", family="Times New Roman")
    ax2.set_xlim(0, 26.5)
    ax2.set_xlabel("Relative Prediction Error (%)")
    ax2.set_title(f"(b) Benchmark Error (Mean = {err_vals.mean():.2f}%, Max = {err_vals.max():.2f}%)")
    _bold_ticks(ax2)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=9.2)
    ax2.invert_yaxis()

    plt.tight_layout(pad=1.6)
    fpath = os.path.join(out_dir, "Fig_Experimental_Validation_UnFudged.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_multiparameter_sweeps(out_dir: str) -> str:
    """Plot laser power, scan speed, and preheat sensitivity sweeps across all 6 alloys."""
    configure_q1_matplotlib()
    alloy_keys = list(ALLOYS.keys())
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    p_scales = np.linspace(0.75, 1.25, 9)
    v_scales = np.linspace(0.70, 1.30, 9)
    t_pre_shifts = np.array([298.0, 353.0, 423.0, 473.0, 523.0])

    for i, a_key in enumerate(alloy_keys):
        p = ALLOYS[a_key]
        widths_p = [
            eagar_tsai_melt_pool(
                p["P"] * ps, p["v"], p["d_spot"], p["T_pre"], p["T_l"],
                p["rho"], p["cp"], p["k"], p["A_abs"], p["L_f"]
            )[0]
            for ps in p_scales
        ]
        depths_v = [
            eagar_tsai_melt_pool(
                p["P"], p["v"] * vs, p["d_spot"], p["T_pre"], p["T_l"],
                p["rho"], p["cp"], p["k"], p["A_abs"], p["L_f"]
            )[1]
            for vs in v_scales
        ]
        norm_h_pre = []
        for t0 in t_pre_shifts:
            hs = p["rho"] * p["cp"] * (p["T_l"] - t0) + p["rho"] * p["L_f"]
            sig_b = (p["d_spot"] * 1e-6) / 4.0
            nh = (p["A_abs"] * p["P"]) / (hs * np.sqrt(np.pi * p["alpha_th"] * (p["v"] * 1e-3) * (sig_b**3)))
            norm_h_pre.append(nh)

        ax1.plot(p_scales * 100, widths_p, marker=MARKERS[i], color=PALETTE[i], lw=2.2, ms=5.5, label=a_key)
        ax2.plot(v_scales * 100, depths_v, marker=MARKERS[i], color=PALETTE[i], lw=2.2, ms=5.5, label=a_key)
        ax3.plot(t_pre_shifts, norm_h_pre, marker=MARKERS[i], color=PALETTE[i], lw=2.2, ms=5.5, label=a_key)

    ax1.axvline(100, color="gray", ls=":", lw=1.2)
    ax1.set_xlabel(r"Laser Power Scaling ($\%$ of Nominal $P_0$)")
    ax1.set_ylabel(r"Eagar-Tsai Melt Pool Width ($\mu\mathrm{m}$)")
    ax1.set_title("(a) Power Sensitivity Across 6 Alloys")
    _bold_ticks(ax1)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=8.8)

    ax2.axvline(100, color="gray", ls=":", lw=1.2)
    ax2.set_xlabel(r"Scan Speed Scaling ($\%$ of Nominal $v_0$)")
    ax2.set_ylabel(r"Eagar-Tsai Melt Pool Depth ($\mu\mathrm{m}$)")
    ax2.set_title("(b) Scan Speed Sensitivity Across 6 Alloys")
    _bold_ticks(ax2)

    ax3.set_xlabel(r"Baseplate Preheat Temperature $T_0\ (\mathrm{K})$")
    ax3.set_ylabel(r"Normalized Enthalpy $\Delta H / h_s$")
    ax3.set_title("(c) Preheat Effect on Enthalpy Coupling")
    _bold_ticks(ax3)

    plt.tight_layout(pad=1.6)
    fpath = os.path.join(out_dir, "FigS_MultiParameter_Alloy_Sweeps.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_component_geometries_gallery(out_dir: str) -> str:
    """Plot 2D level-set solid fraction masks phi(x,y) for all 6 geometries."""
    configure_q1_matplotlib()
    xg = np.linspace(0.0, 1.0, 65)
    XX, YY = np.meshgrid(xg, xg)
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, (cid, meta) in zip(axes.flat, COMPONENTS.items()):
        phi, (ax_c, ay_c) = build_component_mask(cid, XX, YY, sigma_smooth=0.9)
        im = ax.imshow(phi, origin="lower", extent=[0, 12, 0, 12], cmap="cividis", vmin=0.0, vmax=1.0)
        ax.contour(XX * 12, YY * 12, phi, levels=[0.5], colors="white", linewidths=1.2)
        ax.scatter([ax_c * 12], [ay_c * 12], c="#E74C3C", s=85, marker="*", edgecolors="white", zorder=6)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(r"$\phi(\mathbf{x})$", fontsize=10.5, fontweight="bold")
        cb.ax.tick_params(labelsize=9.5)
        ax.set_title(f"{meta['label']}\n({cid})", fontsize=11.0, fontweight="bold", pad=6)
        ax.set_xlabel(r"$x\ (\mathrm{mm})$", fontsize=10.5)
        ax.set_ylabel(r"$y\ (\mathrm{mm})$", fontsize=10.5)
        _bold_ticks(ax)

    fig.suptitle(r"Immersed-Boundary Level-Set Solid Fraction $\phi(\mathbf{x})$ Across 6 Industrial Components",
                 fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.8, w_pad=1.4)
    fpath = os.path.join(out_dir, "FigS_Component_Masks_Gallery.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_36_heatmaps(df_36, out_dir: str) -> str:
    """Plot 6x6 stress-ratio and distortion qualification heatmaps with large bold text."""
    configure_q1_matplotlib()
    alloy_keys = list(ALLOYS.keys())
    piv_sr = df_36.pivot(index="Alloy", columns="Component", values="sigma_vM / sigma_y").loc[alloy_keys]
    piv_u = df_36.pivot(index="Alloy", columns="Component", values="u_max (um)").loc[alloy_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.0), dpi=300)
    fig.patch.set_facecolor("white")

    short_cols = [c.replace(" ", "\n") for c in piv_sr.columns]

    vmax_sr = max(1.05, float(piv_sr.values.max()) * 1.05)
    im1 = ax1.imshow(piv_sr.values, cmap="YlOrRd", aspect="auto", vmin=0.0, vmax=vmax_sr)
    ax1.set_xticks(range(len(short_cols)))
    ax1.set_xticklabels(short_cols, fontsize=9.2, fontweight="bold")
    ax1.set_yticks(range(len(alloy_keys)))
    ax1.set_yticklabels(alloy_keys, fontsize=10.5, fontweight="bold")
    for i in range(len(alloy_keys)):
        for j in range(len(short_cols)):
            val = piv_sr.values[i, j]
            ax1.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=10.2,
                     color="white" if val > 0.62 * vmax_sr else "black", fontweight="bold", family="Times New Roman")
    cb1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
    cb1.set_label(r"$\sigma_{\mathrm{vM},\max} / \sigma_y$", fontsize=11.0, fontweight="bold")
    cb1.ax.tick_params(labelsize=9.5)
    ax1.set_title(r"(a) Residual Stress-to-Yield Ratio ($\sigma_{\mathrm{vM}} / \sigma_y$)")

    im2 = ax2.imshow(piv_u.values, cmap="PuBuGn", aspect="auto")
    ax2.set_xticks(range(len(short_cols)))
    ax2.set_xticklabels(short_cols, fontsize=9.2, fontweight="bold")
    ax2.set_yticks(range(len(alloy_keys)))
    ax2.set_yticklabels(alloy_keys, fontsize=10.5, fontweight="bold")
    for i in range(len(alloy_keys)):
        for j in range(len(short_cols)):
            val = piv_u.values[i, j]
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=10.2,
                     color="white" if val > piv_u.values.max() * 0.62 else "black", fontweight="bold", family="Times New Roman")
    cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03)
    cb2.set_label(r"Max Distortion $u_{\max}\ (\mu\mathrm{m})$", fontsize=11.0, fontweight="bold")
    cb2.ax.tick_params(labelsize=9.5)
    ax2.set_title(r"(b) Maximum Thermo-Mechanical Distortion ($\mu\mathrm{m}$)")

    fig.suptitle(r"Complete 36-Configuration ($6\ \mathrm{Alloys} \times 6\ \mathrm{Components}$) Digital Twin Qualification Matrix",
                 fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95], w_pad=2.0)
    fpath = os.path.join(out_dir, "Fig_36Config_Qualification_Heatmaps.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_fno_metrics_and_alloy_summary(out_dir: str) -> tuple[str, str]:
    """
    Generate two summary bar/multi-metric charts strictly from the verified executed
    notebook outputs (Table 4 field metrics + Table 5 alloy aggregates) with large bold text.
    """
    configure_q1_matplotlib()

    # 1. Field accuracy & speedup summary
    fields = [r"Temperature $T$", r"Gradient $|\nabla T|$", r"Stress $\sigma_{\mathrm{vM}}$", r"Distortion $|\mathbf{u}|$"]
    r2_vals = [0.91391, 0.96410, 0.95677, 0.96285]
    l2_errs = [6.09, 18.21, 18.85, 17.22]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.0), dpi=300)
    fig.patch.set_facecolor("white")

    b1 = ax1.bar(fields, r2_vals, color=["#1B4F72", "#117A65", "#922B21", "#7D3C98"], edgecolor="black", lw=1.0, width=0.58)
    ax1.set_ylim(0.80, 1.02)
    ax1.set_ylabel(r"Unseen Validation $R^2$")
    ax1.set_title(r"(a) Coefficient of Determination ($R^2$)")
    ax1.tick_params(axis="x", rotation=18)
    _bold_ticks(ax1)
    for b, v in zip(b1, r2_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    b2 = ax2.bar(fields, l2_errs, color=["#1B4F72", "#117A65", "#922B21", "#7D3C98"], edgecolor="black", lw=1.0, width=0.58)
    ax2.set_ylim(0, 24.0)
    ax2.set_ylabel(r"Unseen Relative $L_2$ Error (%)")
    ax2.set_title(r"(b) Spatial Relative $L_2$ Error")
    ax2.tick_params(axis="x", rotation=18)
    _bold_ticks(ax2)
    for b, v in zip(b2, l2_errs):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.55, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    methods = ["FEniCSx FEM\n(32x32 LU)", "FNO Twin\n(Single)", "FNO Twin\n(Batched)"]
    times_ms = [15.35, 5.32, 1.60]
    b3 = ax3.bar(methods, times_ms, color=["#2E4053", "#1F618D", "#117A65"], edgecolor="black", lw=1.0, width=0.52)
    ax3.set_yscale("log")
    ax3.set_ylim(0.2, 80.0)
    ax3.set_ylabel("Wall-Clock Time per Solve (ms, log)")
    ax3.set_title("(c) Inference Speedup Benchmark")
    _bold_ticks(ax3)
    for b, tv in zip(b3, times_ms):
        spd = 15.35 / tv
        lbl = f"{tv:.2f} ms\n(1.0x)" if spd < 1.1 else f"{tv:.2f} ms\n({spd:.1f}x faster)"
        ax3.text(b.get_x() + b.get_width() / 2, tv * 1.28, lbl, ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    plt.tight_layout(pad=1.6)
    f_metrics = os.path.join(out_dir, "Fig_FNO_Field_Metrics_Summary.png")
    plt.savefig(f_metrics, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # 2. Alloy-level aggregate summary (from verified Table 5)
    alloys = ["Ti-6Al-4V", "IN718", "IN625", "SS316L", "AlSi10Mg", "CuCr1Zr"]
    t_means = [937.02, 808.52, 794.55, 763.95, 993.42, 1099.13]
    s_means = [71.48, 105.43, 138.57, 144.48, 51.90, 104.73]
    u_means = [1.21, 1.14, 1.60, 1.66, 3.52, 3.95]
    pdas_means = [0.95, 1.19, 1.30, 1.17, 0.94, 1.22]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        (axes[0, 0], t_means, r"Mean Peak Temperature $T_{\max}$ (K)", "(a) Alloy Mean Peak Temperature", (600, 1250), "{:.1f}"),
        (axes[0, 1], s_means, r"Mean Peak von Mises Stress $\sigma_{\mathrm{vM},\max}$ (MPa)", "(b) Alloy Mean Residual Stress", (0, 175), "{:.1f}"),
        (axes[1, 0], u_means, r"Mean Maximum Distortion $u_{\max}$ ($\mu\mathrm{m}$)", "(c) Alloy Mean Distortion", (0, 4.8), "{:.2f}"),
        (axes[1, 1], pdas_means, r"Mean PDAS $\lambda_1$ ($\mu\mathrm{m}$)", "(d) Estimated Primary Dendrite Arm Spacing", (0.6, 1.55), "{:.2f}"),
    ]

    for ax, vals, ylabel, title, ylim, fmt in panels:
        bars = ax.bar(alloys, vals, color=PALETTE, edgecolor="black", lw=1.0, width=0.58)
        ax.set_ylim(ylim)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        _bold_ticks(ax)
        span = ylim[1] - ylim[0]
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.025 * span, fmt.format(v),
                    ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    fig.suptitle("Alloy-Level Digital Twin Aggregate Response (Mean Across All 6 Engineering Geometries)",
                 fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.8, w_pad=1.6)
    f_alloy = os.path.join(out_dir, "Fig_Alloy_Aggregate_Summary.png")
    plt.savefig(f_alloy, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return f_metrics, f_alloy


def plot_full_field_comparison(
    XX: np.ndarray, YY: np.ndarray, gt_fields: np.ndarray, pred_fields: np.ndarray, phi_s: np.ndarray,
    alloy_label: str, comp_label: str, out_dir: str, lx_mm: float = 12.0, ly_mm: float = 12.0
) -> str:
    """Plot 4x3 full-field FEM vs FNO comparison with large bold STIX/Times labels."""
    configure_q1_matplotlib()
    fig, axes = plt.subplots(4, 3, figsize=(13.2, 13.8), dpi=300)
    fig.patch.set_facecolor("white")

    cmaps = ["inferno", "plasma", "magma", "viridis"]
    titles_row = [
        r"Temperature $T\ (\mathrm{K})$",
        r"Thermal Gradient $|\nabla T|\ (\times 10^5\ \mathrm{K/m})$",
        r"von Mises Stress $\sigma_{\mathrm{vM}}\ (\mathrm{MPa})$",
        r"Distortion $|\mathbf{u}|\ (\mu\mathrm{m})$",
    ]
    extent = [0, lx_mm, 0, ly_mm]

    for r in range(4):
        gt, pr = gt_fields[r], pred_fields[r]
        er = np.abs(pr - gt)
        vmin, vmax = gt.min(), gt.max()

        im0 = axes[r, 0].imshow(gt, origin="lower", extent=extent, cmap=cmaps[r], vmin=vmin, vmax=vmax)
        im1 = axes[r, 1].imshow(pr, origin="lower", extent=extent, cmap=cmaps[r], vmin=vmin, vmax=vmax)
        im2 = axes[r, 2].imshow(er, origin="lower", extent=extent, cmap="Reds", vmin=0, vmax=max(er.max(), 1e-6))

        for c_i, im in enumerate([im0, im1, im2]):
            axes[r, c_i].contour(XX * 1e3, YY * 1e3, phi_s, levels=[0.5], colors="cyan", linewidths=1.0, linestyles="--")
            cb = fig.colorbar(im, ax=axes[r, c_i], fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=9.0)
            axes[r, c_i].set_xlabel(r"$x\ (\mathrm{mm})$", fontsize=10.0)
            axes[r, c_i].set_ylabel(r"$y\ (\mathrm{mm})$", fontsize=10.0)
            _bold_ticks(axes[r, c_i])

        rel_l2 = np.linalg.norm(pr - gt) / (np.linalg.norm(gt) + 1e-12) * 100.0
        axes[r, 0].set_title(f"FEniCSx FEM — {titles_row[r]}", fontsize=10.2)
        axes[r, 1].set_title(f"NeuralOperator FNO — {titles_row[r]}", fontsize=10.2)
        axes[r, 2].set_title(f"Abs. Error (Rel. $L_2 = {rel_l2:.2f}\\%$)", fontsize=10.2)

    fig.suptitle(f"Full-Field FEniCSx Ground Truth vs. NeuralOperator FNO ({alloy_label} — {comp_label})",
                 fontsize=13.0, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98], h_pad=1.5, w_pad=1.2)
    fpath = os.path.join(out_dir, "Fig_FEniCSx_vs_FNO_FullField.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_component_gallery_stress(XX: np.ndarray, YY: np.ndarray, Y_pred_all: np.ndarray, X_all: np.ndarray, nom_lookup: dict, out_dir: str, lx_mm: float = 12.0, ly_mm: float = 12.0) -> str:
    """Plot 6-component flagship von Mises residual stress gallery."""
    configure_q1_matplotlib()
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.8), dpi=300)
    fig.patch.set_facecolor("white")
    extent = [0, lx_mm, 0, ly_mm]

    flagship_pairs = [
        ("IN718", "C1_Turbine_Airfoil"),
        ("CuCr1Zr", "C2_Rocket_Manifold"),
        ("Ti-6Al-4V", "C3_Biomedical_Bracket"),
        ("AlSi10Mg", "C4_Suspension_Bracket"),
        ("SS316L", "C5_Heat_Exchanger"),
        ("IN625", "C6_NIST_Bridge"),
    ]
    for ax, (a_k, c_k) in zip(axes.flat, flagship_pairs):
        idx = nom_lookup[(a_k, c_k)]
        svm, phi = Y_pred_all[idx, 2], X_all[idx, 2]
        im = ax.imshow(svm, origin="lower", extent=extent, cmap="magma")
        ax.contour(XX * 1e3, YY * 1e3, phi, levels=[0.5], colors="white", linewidths=1.2)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(r"$\sigma_{\mathrm{vM}}$ (MPa)", fontsize=10.0, fontweight="bold")
        cb.ax.tick_params(labelsize=9.0)
        ax.set_title(f"{COMPONENTS[c_k]['label']}\n({a_k} | Max $\\sigma_{{\\mathrm{{vM}}}} = {svm.max():.0f}$ MPa)", fontsize=10.8)
        ax.set_xlabel(r"$x\ (\mathrm{mm})$", fontsize=10.0)
        ax.set_ylabel(r"$y\ (\mathrm{mm})$", fontsize=10.0)
        _bold_ticks(ax)

    fig.suptitle(r"NeuralOperator FNO Predicted von Mises Stress Across 6 Industrial LPBF Components",
                 fontsize=13.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.8, w_pad=1.4)
    fpath = os.path.join(out_dir, "Fig_Component_Gallery_Stress.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def plot_closed_loop_control(fno_model, X_all, Y_mean, Y_std, X_mean, X_std, nom_lookup, out_dir: str) -> str:
    """Plot real-time closed-loop laser power sweep with non-overlapping outside/upper legend."""
    import torch
    configure_q1_matplotlib()
    alloy_keys = list(ALLOYS.keys())
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    p_scales = np.linspace(0.82, 1.18, 13)
    for i, a_key in enumerate(alloy_keys):
        p = ALLOYS[a_key]
        idx_base = nom_lookup[(a_key, "C1_Turbine_Airfoil")]
        x_base = X_all[idx_base:idx_base + 1].copy()
        t_curve, s_curve = [], []
        with torch.no_grad():
            for ps in p_scales:
                x_mod = x_base.copy()
                x_mod[:, 5, :, :] = (p["VED"] * ps) / 150.0
                x_mod[:, 3, :, :] = np.clip(x_base[:, 3, :, :] * ps, 0.0, 1.3)
                xn = (x_mod - X_mean) / X_std
                yp_m = fno_model(torch.tensor(xn, dtype=torch.float32)).numpy()[0] * Y_std[0] + Y_mean[0]
                solid = x_base[0, 2] > 0.5
                t_curve.append(yp_m[0, solid].max())
                s_curve.append(yp_m[2, solid].max() / p["sigma_y"])
        ax1.plot(p_scales * 100, t_curve, marker=MARKERS[i], color=PALETTE[i], lw=2.2, ms=5.5, label=a_key)
        ax2.plot(p_scales * 100, s_curve, marker=MARKERS[i], color=PALETTE[i], lw=2.2, ms=5.5, label=a_key)

    ax1.axvline(100, color="gray", ls=":", lw=1.2)
    ax1.set_xlabel(r"Laser Power Modulation ($\%$ of Nominal $P_0$)")
    ax1.set_ylabel(r"FNO Predicted Peak Temperature $T_{\max}\ (\mathrm{K})$")
    ax1.set_title("(a) Real-Time Digital Twin Thermal Sensitivity")
    _bold_ticks(ax1)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=9.0)

    ax2.axhline(1.0, color="#C0392B", ls="--", lw=1.6, label=r"Yield Limit ($\sigma_{\mathrm{vM}}/\sigma_y = 1$)")
    ax2.axvline(100, color="gray", ls=":", lw=1.2)
    ax2.set_xlabel(r"Laser Power Modulation ($\%$ of Nominal $P_0$)")
    ax2.set_ylabel(r"Normalized Stress Ratio ($\sigma_{\mathrm{vM},\max} / \sigma_y$)")
    ax2.set_title("(b) Closed-Loop Stress Mitigation Envelope")
    ax2.set_ylim(0.0, 1.15)
    _bold_ticks(ax2)
    ax2.legend(loc="center left", ncol=2, frameon=True, facecolor="white", fontsize=8.8)

    plt.tight_layout(pad=1.6)
    fpath = os.path.join(out_dir, "Fig_DigitalTwin_Process_Control.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return fpath


def render_animations(solver, Y_pred_all, nom_lookup, X_all, out_dir: str) -> tuple[str, str]:
    """Render 2D transient laser scan GIF and 3D rotating field surface GIF."""
    configure_q1_matplotlib()
    extent = [0, solver.lx * 1e3, 0, solver.ly * 1e3]

    hist_out = solver.solve_coupled("IN718", "C1_Turbine_Airfoil", P_scale=1.0, v_scale=1.0, n_steps=16, return_history=True)
    T_hist = hist_out["T_history"]
    phi_a = hist_out["phi"]
    T_liq = ALLOYS["IN718"]["T_l"]

    frames_2d = []
    T_vmin, T_vmax = ALLOYS["IN718"]["T_pre"], max(f.max() for f in T_hist)
    peak_trace = []

    for step_i, Tf in enumerate(T_hist):
        dTy, dTx = np.gradient(Tf, solver.ly / solver.ny, solver.lx / solver.nx)
        G_f = np.sqrt(dTx**2 + dTy**2) / 1e5 * phi_a
        peak_trace.append(Tf.max())

        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.1), dpi=130)
        fig.patch.set_facecolor("white")

        im1 = ax1.imshow(Tf, origin="lower", extent=extent, cmap="inferno", vmin=T_vmin, vmax=T_vmax)
        ax1.contour(solver.XX * 1e3, solver.YY * 1e3, phi_a, levels=[0.5], colors="white", linewidths=1.1)
        if Tf.max() >= T_liq:
            ax1.contour(solver.XX * 1e3, solver.YY * 1e3, Tf, levels=[T_liq], colors="cyan", linewidths=1.5)
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03, label=r"$T\ (\mathrm{K})$")
        ax1.set_title(f"FEniCSx Thermal Field ($t = {(step_i+1)*1.4:.1f}$ ms)")
        ax1.set_xlabel(r"$x\ (\mathrm{mm})$")
        ax1.set_ylabel(r"$y\ (\mathrm{mm})$")
        _bold_ticks(ax1)

        im2 = ax2.imshow(G_f, origin="lower", extent=extent, cmap="plasma", vmin=0, vmax=max(G_f.max(), 4.0))
        ax2.contour(solver.XX * 1e3, solver.YY * 1e3, phi_a, levels=[0.5], colors="white", linewidths=1.1)
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.03, label=r"$|\nabla T|\ (10^5\ \mathrm{K/m})$")
        ax2.set_title(r"Instantaneous Thermal Gradient $|\nabla T|$")
        ax2.set_xlabel(r"$x\ (\mathrm{mm})$")
        ax2.set_ylabel(r"$y\ (\mathrm{mm})$")
        _bold_ticks(ax2)

        ax3.plot(np.arange(1, step_i + 2) * 1.4, peak_trace, "o-", color="#922B21", lw=2.2, ms=4.5)
        ax3.axhline(T_liq, color="#1F618D", ls="--", lw=1.4, label=f"Liquidus $T_l = {T_liq:.0f}$ K")
        ax3.set_xlim(0, len(T_hist) * 1.4 + 1.0)
        ax3.set_ylim(T_vmin * 0.9, T_vmax * 1.12)
        ax3.set_xlabel("Scan Time (ms)")
        ax3.set_ylabel(r"Peak Temperature $T_{\max}\ (\mathrm{K})$")
        ax3.set_title(r"Live Digital Twin $T_{\max}$ Telemetry")
        ax3.legend(loc="lower right", fontsize=9.0, frameon=True, facecolor="white")
        _bold_ticks(ax3)

        fig.suptitle(f"Animation 1: Transient LPBF Laser Scan — IN718 Turbine Airfoil (Step {step_i+1}/{len(T_hist)})",
                     fontsize=11.5, fontweight="bold", y=1.02)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames_2d.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    gif1_path = os.path.join(out_dir, "Anim1_2D_Transient_LPBF_Scan.gif")
    frames_2d[0].save(gif1_path, save_all=True, append_images=frames_2d[1:], duration=240, loop=0)

    idx_3d = nom_lookup[("Ti-6Al-4V", "C3_Biomedical_Bracket")]
    T_3d, S_3d = Y_pred_all[idx_3d, 0], Y_pred_all[idx_3d, 2]

    frames_3d = []
    for ang in np.linspace(25, 385, 18, endpoint=False):
        fig = plt.figure(figsize=(11.2, 4.8), dpi=130)
        fig.patch.set_facecolor("white")

        ax1 = fig.add_subplot(1, 2, 1, projection="3d")
        ax1.set_facecolor("white")
        ax1.plot_surface(solver.XX * 1e3, solver.YY * 1e3, T_3d, cmap="inferno", edgecolor="none", antialiased=True)
        ax1.view_init(elev=30, azim=ang)
        ax1.set_xlabel(r"$x\ (\mathrm{mm})$", fontsize=9.5, fontweight="bold")
        ax1.set_ylabel(r"$y\ (\mathrm{mm})$", fontsize=9.5, fontweight="bold")
        ax1.set_zlabel(r"$T\ (\mathrm{K})$", fontsize=9.5, fontweight="bold")
        ax1.set_title(r"3D FNO Temperature Field $T(x,y)$", fontsize=10.8, fontweight="bold")

        ax2 = fig.add_subplot(1, 2, 2, projection="3d")
        ax2.set_facecolor("white")
        ax2.plot_surface(solver.XX * 1e3, solver.YY * 1e3, S_3d, cmap="magma", edgecolor="none", antialiased=True)
        ax2.view_init(elev=30, azim=ang)
        ax2.set_xlabel(r"$x\ (\mathrm{mm})$", fontsize=9.5, fontweight="bold")
        ax2.set_ylabel(r"$y\ (\mathrm{mm})$", fontsize=9.5, fontweight="bold")
        ax2.set_zlabel(r"$\sigma_{\mathrm{vM}}\ (\mathrm{MPa})$", fontsize=9.5, fontweight="bold")
        ax2.set_title(r"3D FNO von Mises Stress $\sigma_{\mathrm{vM}}(x,y)$", fontsize=10.8, fontweight="bold")

        fig.suptitle(f"Animation 2: 3D Digital Twin — Ti-6Al-4V Biomedical Bracket (Azimuth {ang%360:.0f} deg)",
                     fontsize=11.5, fontweight="bold", y=0.98)
        plt.tight_layout()
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        frames_3d.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE))

    gif2_path = os.path.join(out_dir, "Anim2_3D_DigitalTwin_Fields.gif")
    frames_3d[0].save(gif2_path, save_all=True, append_images=frames_3d[1:], duration=220, loop=0)
    return gif1_path, gif2_path


def gif_to_html(path: str, caption: str) -> str:
    """Encode GIF as standalone HTML image block for Jupyter notebooks."""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return (
        '<div style="background:white;padding:10px;border:1px solid #ddd;border-radius:6px;text-align:center;margin:8px 0;">'
        f'<img src="data:image/gif;base64,{b64}" style="max-width:100%;height:auto;" />'
        f'<p style="font-family:Times New Roman,serif;font-size:14px;color:#222;margin-top:6px;"><b>{caption}</b></p>'
        "</div>"
    )
