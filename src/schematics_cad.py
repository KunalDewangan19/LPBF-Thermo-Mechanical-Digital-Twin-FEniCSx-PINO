"""
Generates pure-white-background, Times New Roman schematic diagrams
(Graphical Abstract, Figure 1 Research Workflow) and 3D extruded metallic CAD
renders of the six industrial LPBF geometries.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LightSource
from scipy import ndimage

from .geometries import COMPONENTS, build_component_mask


def _apply_tnr_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def _draw_box(ax, x, y, w, h, title, body, edge="#1B4F72", fill="#F8FAFC", hdr_fill="#1B4F72", title_size=11.5, body_size=9.5):
    """Draw a rounded card with a colored header bar and crisp Times New Roman text."""
    outer = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.5, edgecolor=edge, facecolor=fill, zorder=2
    )
    ax.add_patch(outer)

    hdr_h = min(0.058, h * 0.28)
    hdr = mpatches.FancyBboxPatch(
        (x, y + h - hdr_h), w, hdr_h,
        boxstyle="round,pad=0.012,rounding_size=0.014",
        linewidth=1.2, edgecolor=edge, facecolor=hdr_fill, zorder=3
    )
    ax.add_patch(hdr)

    ax.text(
        x + w / 2, y + h - hdr_h / 2, title,
        ha="center", va="center", fontsize=title_size, fontweight="bold",
        color="white", family="Times New Roman", zorder=4
    )
    ax.text(
        x + w / 2, y + (h - hdr_h) / 2, body,
        ha="center", va="center", fontsize=body_size, fontweight="bold",
        color="#1C2833", family="Times New Roman", linespacing=1.35, zorder=4
    )


def _draw_arrow(ax, x0, y0, x1, y1, color="#1B4F72", lw=2.0):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.65", color=color, lw=lw),
        zorder=5
    )


def render_graphical_abstract(out_dir: str) -> str:
    """Render 16:9 Graphical Abstract on pure white background with Times New Roman."""
    _apply_tnr_style()
    fig = plt.figure(figsize=(16.0, 9.0), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.96])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("white")

    # Top title banner
    ax.text(
        0.50, 0.955,
        "Multi-Alloy Thermo-Mechanical Digital Twin for Laser Powder Bed Fusion (FEniCSx + NeuralOperator FNO)",
        ha="center", va="center", fontsize=16.5, fontweight="bold", color="#111827", family="Times New Roman"
    )
    ax.plot([0.03, 0.97], [0.92, 0.92], color="#CBD5E1", lw=1.4)

    # Column Headers
    for cx, lbl, col in [
        (0.165, "1. Multi-Alloy & CAD Inputs", "#1B4F72"),
        (0.500, "2. Coupled Physics & SciML Core", "#117A65"),
        (0.835, "3. Digital Twin Outputs & Validation", "#7D3C98"),
    ]:
        ax.text(cx, 0.885, lbl, ha="center", va="center", fontsize=14, fontweight="bold", color=col, family="Times New Roman")

    # Column 1: Alloys + CAD thumbnails
    _draw_box(
        ax, 0.035, 0.56, 0.26, 0.28,
        "Six Structural LPBF Alloys",
        "Ti-6Al-4V   |   IN718   |   IN625\n"
        "SS316L   |   AlSi10Mg   |   CuCr1Zr\n\n"
        r"Diffusivity $\alpha_{\mathrm{th}}: 4.51 - 78.60\ \mathrm{mm^2/s}$" + "\n" +
        r"Process: $P, v, h, t, T_0, \mathrm{VED}, \Delta H / h_s$",
        edge="#1B4F72", hdr_fill="#1B4F72", title_size=12, body_size=10.5
    )

    # Mini CAD thumbnails inside a bottom-left card
    cad_card = mpatches.FancyBboxPatch(
        (0.035, 0.08), 0.26, 0.42,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.5, edgecolor="#1B4F72", facecolor="#F8FAFC", zorder=2
    )
    ax.add_patch(cad_card)
    hdr_c = mpatches.FancyBboxPatch(
        (0.035, 0.445), 0.26, 0.055,
        boxstyle="round,pad=0.012,rounding_size=0.014",
        linewidth=1.2, edgecolor="#1B4F72", facecolor="#1B4F72", zorder=3
    )
    ax.add_patch(hdr_c)
    ax.text(0.165, 0.472, "Six Industrial CAD Geometries", ha="center", va="center",
            fontsize=12, fontweight="bold", color="white", family="Times New Roman", zorder=4)

    xg = np.linspace(0, 1, 65)
    XX, YY = np.meshgrid(xg, xg)
    comp_items = list(COMPONENTS.items())
    for idx, (cid, meta) in enumerate(comp_items):
        r, c = divmod(idx, 3)
        sub_ax = fig.add_axes([0.050 + c * 0.080, 0.305 - r * 0.135, 0.068, 0.105])
        phi, _ = build_component_mask(cid, XX, YY, sigma_smooth=0.8)
        sub_ax.imshow(phi, origin="lower", cmap="cividis", vmin=0, vmax=1)
        sub_ax.contour(phi, levels=[0.5], colors="white", linewidths=0.8)
        sub_ax.set_title(meta["short"], fontsize=8.8, fontweight="bold", family="Times New Roman", pad=2)
        sub_ax.axis("off")

    ax.text(0.165, 0.102, r"Input Tensor: $\mathbf{X} \in \mathbb{R}^{7 \times 33 \times 33}$ (7 Physics Channels)",
            ha="center", va="center", fontsize=10.2, fontweight="bold", color="#1B4F72", family="Times New Roman", zorder=10)

    # Column 2: FEniCSx + FNO
    _draw_box(
        ax, 0.365, 0.54, 0.27, 0.30,
        "FEniCSx Coupled PDE Engine",
        "Transient Nonlinear Heat Conduction\n"
        r"Moving Gaussian $Q_{\mathrm{laser}} + c_{p,\mathrm{eff}}(T)$" + "\n"
        "Sequentially Coupled Inherent-Strain\n"
        r"$\nabla \cdot \boldsymbol{\sigma} = \mathbf{0}$ + J2 Radial-Return Cap" + "\n"
        "144 Multi-Regime Solves (dolfinx + PETSc)",
        edge="#117A65", hdr_fill="#117A65", title_size=12, body_size=10.5
    )

    _draw_box(
        ax, 0.365, 0.08, 0.27, 0.37,
        "NeuralOperator 2D FNO Surrogate",
        "3-Layer Fourier Neural Operator\n"
        r"$\mathrm{FFT} \rightarrow R_\ell \cdot \mathcal{F}(v_\ell) \rightarrow \mathrm{IFFT}$" + "\n"
        "75,880 Parameters  |  85 Epochs\n"
        "Physics-Informed Sobolev Loss:\n"
        r"$\mathcal{L} = \mathcal{L}_{L_2} + 0.35\mathcal{L}_{H^1} + 0.50\mathcal{L}_{\phi}$" + "\n"
        "Upgraded v2.0: 4 Layers, (12,12) Modes",
        edge="#0E6251", hdr_fill="#0E6251", title_size=12, body_size=10.5
    )

    # Arrows between columns 1 -> 2 -> 3
    _draw_arrow(ax, 0.305, 0.70, 0.358, 0.70, color="#1B4F72", lw=2.2)
    _draw_arrow(ax, 0.305, 0.28, 0.358, 0.28, color="#1B4F72", lw=2.2)
    _draw_arrow(ax, 0.500, 0.532, 0.500, 0.462, color="#117A65", lw=2.4)

    # Column 3: Outputs, Validation, Speedup
    _draw_box(
        ax, 0.70, 0.57, 0.265, 0.27,
        "4 Simultaneous Physical Fields",
        r"Temperature $T$: $R^2 = 0.914$ (6.09% $L_2$)" + "\n" +
        r"Thermal Gradient $|\nabla T|$: $R^2 = 0.964$" + "\n" +
        r"von Mises Stress $\sigma_{\mathrm{vM}}$: $R^2 = 0.957$" + "\n" +
        r"Distortion $|\mathbf{u}|$: $R^2 = 0.963$",
        edge="#7D3C98", hdr_fill="#7D3C98", title_size=12, body_size=10.5
    )

    _draw_box(
        ax, 0.70, 0.29, 0.265, 0.23,
        "36-Config Matrix & Validation",
        "6 Alloys x 6 Components Qualified\n"
        r"Eagar-Tsai vs. NIST IN625 & Ti-6Al-4V" + "\n"
        "Un-Fudged Width Err: 0.01% (Ti64) & 2.44%",
        edge="#922B21", hdr_fill="#922B21", title_size=12, body_size=10.2
    )

    _draw_box(
        ax, 0.70, 0.08, 0.265, 0.16,
        "Real-Time Digital Twin Speedup",
        "1.60 ms / Part (Batched)  |  9.6x Speedup\n"
        "Closed-Loop Power Sweep (<2 ms/eval)",
        edge="#B9770E", hdr_fill="#B9770E", title_size=12, body_size=10.5
    )

    _draw_arrow(ax, 0.648, 0.34, 0.692, 0.68, color="#7D3C98", lw=2.0)
    _draw_arrow(ax, 0.648, 0.26, 0.692, 0.40, color="#922B21", lw=2.0)
    _draw_arrow(ax, 0.648, 0.16, 0.692, 0.16, color="#B9770E", lw=2.0)

    fpath = os.path.join(out_dir, "Graphical_Abstract.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return fpath


def render_figure1_workflow(out_dir: str) -> str:
    """Render Figure 1 (Complete Research Methodology Schematic) on pure white background with Times New Roman."""
    _apply_tnr_style()
    fig = plt.figure(figsize=(14.5, 10.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_facecolor("white")

    ax.text(
        0.50, 0.968,
        "Figure 1: Integrated FEniCSx Finite Element & Physics-Informed FNO Digital Twin Workflow",
        ha="center", va="center", fontsize=15.5, fontweight="bold", color="#111827", family="Times New Roman"
    )

    # Tier 1
    _draw_box(
        ax, 0.04, 0.74, 0.43, 0.18,
        "Stage 1A: Multi-Alloy Material & Process Database",
        "6 Alloys: Ti-6Al-4V, IN718, IN625, SS316L, AlSi10Mg, CuCr1Zr\n"
        r"Thermophysical Constants: $\rho, c_p, k, T_s, T_l, L_f, A, E, \nu, \alpha_{\mathrm{CTE}}, \sigma_y$" + "\n"
        r"LPBF Parameters & Indices: $P, v, h, t, T_0, \mathrm{VED}, \mathrm{LED}, \Delta H/h_s, \Pi_{\mathrm{TE}}$",
        edge="#1B4F72", hdr_fill="#1B4F72", title_size=12, body_size=10.2
    )
    _draw_box(
        ax, 0.53, 0.74, 0.43, 0.18,
        "Stage 1B: Immersed-Boundary CAD Component Suite",
        "6 Engineering Cross-Sections (12 mm x 12 mm Build Domain):\n"
        "C1 Turbine Airfoil | C2 Rocket Manifold | C3 Biomedical Bracket\n"
        r"C4 Suspension Bracket | C5 Heat Exchanger | C6 NIST Bridge ($\phi \in [0.02, 1]$)",
        edge="#1B4F72", hdr_fill="#1B4F72", title_size=12, body_size=10.2
    )

    # Tier 2
    _draw_box(
        ax, 0.04, 0.49, 0.43, 0.18,
        "Stage 2A: FEniCSx Transient Nonlinear Heat Conduction",
        r"Moving Gaussian Laser $Q_{\mathrm{laser}}(\mathbf{x}, t)$ + Powder Contrast $k(\mathbf{x})$" + "\n"
        r"Apparent Latent Heat Capacity $c_{p,\mathrm{app}}(T)$ & Robin Loss $h_{\mathrm{eff}}$" + "\n"
        "Compiled UFL Forms + PETSc Direct LU KSP (1089 Thermal DOFs)",
        edge="#117A65", hdr_fill="#117A65", title_size=12, body_size=10.2
    )
    _draw_box(
        ax, 0.53, 0.49, 0.43, 0.18,
        "Stage 2B: Coupled Inherent-Strain J2 Mechanics",
        r"Thermal Eigenstrain $\varepsilon_{\mathrm{th}} = \alpha_{\mathrm{CTE}}\Delta T_{\mathrm{eff}}$; Baseplate Clamp $\mathbf{u} = \mathbf{0}$" + "\n"
        r"Variational Equilibrium $\nabla \cdot \boldsymbol{\sigma} = \mathbf{0}$ (2178 Vector DOFs)" + "\n"
        "J2 Radial-Return Cap (4% Hardening) | 144 Solves (120 Train / 24 Val)",
        edge="#117A65", hdr_fill="#117A65", title_size=12, body_size=10.2
    )

    # Tier 3
    _draw_box(
        ax, 0.08, 0.25, 0.84, 0.17,
        "Stage 3: Physics-Informed Sobolev (H1) Fourier Neural Operator (neuralop.models.FNO)",
        r"7-Channel Input $\mathbf{X}(x/L_x, y/L_y, \phi, Q_{\mathrm{norm}}, \log\alpha_{\mathrm{th}}, \mathrm{VED}, \Pi_{\mathrm{TE}})$"
        r" $\longrightarrow$ Lifting $\mathcal{P}$ $\longrightarrow$ Spectral Layers $\mathcal{F}^{-1}(R_\ell \cdot \mathcal{F}(v_\ell)) + W_\ell v_\ell$ $\longrightarrow$ Projection $\mathcal{Q}$" + "\n"
        r"Simultaneous 4-Field Output $\hat{\mathbf{Y}} = [T, |\nabla T|, \sigma_{\mathrm{vM}}, |\mathbf{u}|]$  |  Sobolev Loss: $\mathcal{L}_{L_2} + 0.35\mathcal{L}_{H^1} + 0.50\mathcal{L}_{\phi}$" + "\n"
        "v1.0 Baseline: 3 Layers, (8,8) Modes, 75,880 Params  |  v2.0 Upgrade: 4 Layers, (12,12) Modes + L2-FNO & U-Net Ablations",
        edge="#7D3C98", hdr_fill="#7D3C98", title_size=12, body_size=10.3
    )

    # Tier 4
    _draw_box(
        ax, 0.04, 0.03, 0.28, 0.15,
        "Stage 4A: 36-Config Qualification",
        r"6x6 Matrix: $\sigma_{\mathrm{vM}}/\sigma_y$, $u_{\max}$, $\dot{T}$, $\lambda_1$" + "\n"
        "Identifies Critical Stress Hotspots\n"
        "in Bridges, Manifolds & Fillets",
        edge="#922B21", hdr_fill="#922B21", title_size=11.2, body_size=9.8
    )
    _draw_box(
        ax, 0.36, 0.03, 0.28, 0.15,
        "Stage 4B: Experimental Validation",
        "Un-Fudged 3D Eagar-Tsai Integral\n"
        "vs. NIST AMB2018-02 (IN625) &\n"
        "Dilip et al. (Ti-6Al-4V) Single Tracks",
        edge="#922B21", hdr_fill="#922B21", title_size=11.2, body_size=9.8
    )
    _draw_box(
        ax, 0.68, 0.03, 0.28, 0.15,
        "Stage 4C: Real-Time Digital Twin",
        "1.60 ms/Part Batched (9.6x Speedup)\n"
        "Closed-Loop Laser Power Sweeps\n"
        "2D Transient & 3D Field Animations",
        edge="#B9770E", hdr_fill="#B9770E", title_size=11.2, body_size=9.8
    )

    # Arrows connecting tiers
    _draw_arrow(ax, 0.255, 0.732, 0.255, 0.682, color="#1B4F72", lw=2.2)
    _draw_arrow(ax, 0.745, 0.732, 0.255, 0.682, color="#1B4F72", lw=1.8)
    _draw_arrow(ax, 0.478, 0.580, 0.522, 0.580, color="#117A65", lw=2.4)
    _draw_arrow(ax, 0.745, 0.482, 0.500, 0.432, color="#117A65", lw=2.2)
    _draw_arrow(ax, 0.255, 0.482, 0.460, 0.432, color="#117A65", lw=1.8)

    _draw_arrow(ax, 0.28, 0.242, 0.18, 0.192, color="#7D3C98", lw=2.2)
    _draw_arrow(ax, 0.50, 0.242, 0.50, 0.192, color="#7D3C98", lw=2.2)
    _draw_arrow(ax, 0.72, 0.242, 0.82, 0.192, color="#7D3C98", lw=2.2)

    fpath = os.path.join(out_dir, "Fig1_Research_Workflow.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return fpath


def render_cad_industrial_suite(out_dir: str) -> str:
    """Render 3D extruded metallic CAD models of all 6 industrial LPBF geometries."""
    _apply_tnr_style()
    fig = plt.figure(figsize=(16.2, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    N = 120
    xg = np.linspace(0.0, 1.0, N)
    XX, YY = np.meshgrid(xg, xg)
    Xmm, Ymm = XX * 12.0, YY * 12.0

    # Pair each component with its flagship engineering alloy tint
    cad_specs = [
        ("C1_Turbine_Airfoil",    "IN718 (Nickel Superalloy)",        "#9AA5B1"),
        ("C2_Rocket_Manifold",    "CuCr1Zr (Copper-Chromium)",        "#C87D55"),
        ("C3_Biomedical_Bracket", "Ti-6Al-4V (Grade 23 ELI)",         "#7B8D9E"),
        ("C4_Suspension_Bracket", "AlSi10Mg (Aluminum Alloy)",        "#AEB6BF"),
        ("C5_Heat_Exchanger",     "SS316L (Stainless Steel)",         "#85929E"),
        ("C6_NIST_Bridge",        "IN625 (Metrology Benchmark)",      "#6D7F91"),
    ]

    ls = LightSource(azdeg=315, altdeg=45)

    for idx, (cid, alloy_txt, hex_col) in enumerate(cad_specs):
        ax = fig.add_subplot(2, 3, idx + 1, projection="3d")
        ax.set_facecolor("white")
        phi, _ = build_component_mask(cid, XX, YY, sigma_smooth=0.6)
        solid = phi >= 0.48
        # Build crisp 3.0 mm extruded CAD height profile with chamfered top edges
        Z_cad = ndimage.gaussian_filter(solid.astype(float) * 3.0, sigma=0.55)
        Z_cad = np.where(Z_cad > 0.35, np.clip(Z_cad, 0.0, 3.0), np.nan)

        rgb = plt.matplotlib.colors.to_rgb(hex_col)
        facecolors = np.zeros((N, N, 3))
        facecolors[:, :, 0], facecolors[:, :, 1], facecolors[:, :, 2] = rgb
        shaded = ls.shade_rgb(facecolors, np.nan_to_num(Z_cad, nan=0.0), vert_exag=1.5)

        ax.plot_surface(
            Xmm, Ymm, Z_cad,
            facecolors=shaded, rstride=1, cstride=1,
            linewidth=0, antialiased=True, shade=False
        )
        # Draw baseplate reference outline at z=0
        ax.plot([0, 12, 12, 0, 0], [0, 0, 12, 12, 0], [0, 0, 0, 0, 0], color="#475569", lw=1.0, ls="--")
        ax.view_init(elev=48, azim=-58)
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 12)
        ax.set_zlim(0, 4.0)
        ax.set_xlabel("x (mm)", fontsize=10.5, fontweight="bold", labelpad=6, family="Times New Roman")
        ax.set_ylabel("y (mm)", fontsize=10.5, fontweight="bold", labelpad=6, family="Times New Roman")
        ax.set_zlabel("z (mm)", fontsize=10.5, fontweight="bold", labelpad=4, family="Times New Roman")
        ax.tick_params(labelsize=9.0)
        ax.set_title(f"({chr(97+idx)}) {COMPONENTS[cid]['label']}\n[{alloy_txt}]",
                     fontsize=12.0, fontweight="bold", pad=10, family="Times New Roman")
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False

    fig.suptitle(
        "3D Extruded CAD Models of the Six Industrial LPBF Geometries (12 mm x 12 mm x 3 mm)",
        fontsize=15.5, fontweight="bold", y=0.985, family="Times New Roman"
    )
    fig.subplots_adjust(left=0.04, right=0.95, top=0.91, bottom=0.06, wspace=0.24, hspace=0.34)
    fpath = os.path.join(out_dir, "Fig_CAD_Industrial_Components.png")
    plt.savefig(fpath, dpi=300, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    return fpath
