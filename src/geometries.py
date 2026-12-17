"""
Parametric immersed-boundary level-set definitions for 6 industrial LPBF components.
"""

import numpy as np
import pandas as pd
from scipy import ndimage


COMPONENTS = {
    "C1_Turbine_Airfoil": {
        "label": "Aerospace Turbine Airfoil",
        "short": "Turbine Airfoil",
        "app": "High-Pressure Gas Turbine Blade",
        "crit_metric": "Leading-edge thermal shock & creep",
    },
    "C2_Rocket_Manifold": {
        "label": "Rocket Cooling Manifold",
        "short": "Rocket Manifold",
        "app": "Regenerative Thrust Chamber Wall",
        "crit_metric": "Thin-wall channel distortion",
    },
    "C3_Biomedical_Bracket": {
        "label": "Biomedical Lattice Bracket",
        "short": "Biomedical Bracket",
        "app": "Patient-Specific Orthopedic Implant",
        "crit_metric": "Arch springback & fatigue stress",
    },
    "C4_Suspension_Bracket": {
        "label": "Automotive Suspension Bracket",
        "short": "Suspension Bracket",
        "app": "Lightweight EV Chassis Mount",
        "crit_metric": "Pocket stress concentration",
    },
    "C5_Heat_Exchanger": {
        "label": "Micro-Channel Heat Exchanger",
        "short": "Heat Exchanger",
        "app": "High-Flux Thermal Management Plate",
        "crit_metric": "Fin warpage & channel closure",
    },
    "C6_NIST_Bridge": {
        "label": "NIST AM-Bench Bridge Artifact",
        "short": "NIST Bridge",
        "app": "Metrology & Residual Stress Standard",
        "crit_metric": "Bridge leg deflection & peak stress",
    },
}


def build_component_mask(comp_id: str, X_norm: np.ndarray, Y_norm: np.ndarray, sigma_smooth: float = 0.65):
    """
    Build smooth immersed-boundary solid fraction phi in [0.02, 1.0] on normalized [0,1]^2.
    Returns (phi, (anchor_x, anchor_y)).
    """
    x, y = X_norm, Y_norm
    if comp_id == "C1_Turbine_Airfoil":
        xc = (x - 0.12) / 0.78
        valid = (xc >= 0.0) & (xc <= 1.0)
        xc_c = np.clip(xc, 0.0, 1.0)
        yt = 0.24 * (
            0.2969 * np.sqrt(xc_c + 1e-6)
            - 0.1260 * xc_c
            - 0.3516 * xc_c**2
            + 0.2843 * xc_c**3
            - 0.1015 * xc_c**4
        ) / 0.20
        yc = 0.45 + 0.14 * np.sin(np.pi * xc_c)
        solid = valid & (np.abs(y - yc) <= yt)
        hole1 = ((x - 0.34) ** 2 + (y - 0.56) ** 2) < 0.055**2
        hole2 = ((x - 0.56) ** 2 + (y - 0.57) ** 2) < 0.045**2
        base = (y <= 0.14) & (x >= 0.15) & (x <= 0.85)
        support = ((np.abs(x - 0.30) <= 0.04) & (y <= 0.50)) | ((np.abs(x - 0.65) <= 0.04) & (y <= 0.50))
        mask = (solid & (~hole1) & (~hole2)) | base | support
        anchor = (0.45, 0.58)
    elif comp_id == "C2_Rocket_Manifold":
        r = np.sqrt((x - 0.50) ** 2 + (y + 0.12) ** 2)
        shell = (r >= 0.38) & (r <= 0.88) & (y >= 0.08) & (y <= 0.90) & (x >= 0.10) & (x <= 0.90)
        channels = np.zeros_like(shell, dtype=bool)
        for ang in np.linspace(0.32 * np.pi, 0.68 * np.pi, 4):
            cx = 0.50 + 0.63 * np.cos(ang)
            cy = -0.12 + 0.63 * np.sin(ang)
            channels |= ((x - cx) ** 2 + (y - cy) ** 2) < 0.052**2
        base = (y <= 0.12) & (x >= 0.12) & (x <= 0.88)
        mask = (shell & (~channels)) | base
        anchor = (0.50, 0.64)
    elif comp_id == "C3_Biomedical_Bracket":
        outer = ((x - 0.50) ** 2 / 0.40**2 + (y - 0.25) ** 2 / 0.62**2) <= 1.0
        inner = ((x - 0.50) ** 2 / 0.18**2 + (y - 0.20) ** 2 / 0.26**2) <= 1.0
        arch = outer & (~inner) & (y >= 0.08)
        pores = np.zeros_like(arch, dtype=bool)
        for px, py in [(0.26, 0.42), (0.50, 0.68), (0.74, 0.42)]:
            pores |= ((x - px) ** 2 + (y - py) ** 2) < 0.055**2
        flange = (y <= 0.16) & (x >= 0.10) & (x <= 0.90)
        mask = (arch & (~pores)) | flange
        anchor = (0.50, 0.54)
    elif comp_id == "C4_Suspension_Bracket":
        l_body = (
            ((x >= 0.12) & (x <= 0.88) & (y >= 0.08) & (y <= 0.36))
            | ((x >= 0.12) & (x <= 0.42) & (y >= 0.08) & (y <= 0.88))
            | ((x >= 0.12) & (x <= 0.88) & (y >= 0.08) & (y <= 0.92 - 0.68 * (x - 0.12)))
        )
        pocket1 = ((x - 0.30) ** 2 + (y - 0.54) ** 2) < 0.075**2
        pocket2 = ((x - 0.56) ** 2 + (y - 0.28) ** 2) < 0.075**2
        mask = l_body & (~pocket1) & (~pocket2)
        anchor = (0.36, 0.44)
    elif comp_id == "C5_Heat_Exchanger":
        plate = (x >= 0.10) & (x <= 0.90) & (y >= 0.08) & (y <= 0.88)
        slots = np.zeros_like(plate, dtype=bool)
        for sx in [0.24, 0.41, 0.59, 0.76]:
            slots |= (np.abs(x - sx) < 0.042) & (y >= 0.22) & (y <= 0.76)
        mask = plate & (~slots)
        anchor = (0.50, 0.52)
    elif comp_id == "C6_NIST_Bridge":
        deck = (x >= 0.08) & (x <= 0.92) & (y >= 0.54) & (y <= 0.86)
        legs = np.zeros_like(deck, dtype=bool)
        for lx, lw in [(0.14, 0.06), (0.32, 0.045), (0.50, 0.055), (0.68, 0.045), (0.86, 0.06)]:
            legs |= (np.abs(x - lx) <= lw) & (y >= 0.06) & (y <= 0.56)
        base = (y <= 0.10) & (x >= 0.08) & (x <= 0.92)
        mask = deck | legs | base
        anchor = (0.50, 0.72)
    else:
        raise ValueError(f"Unknown component {comp_id}")

    phi = ndimage.gaussian_filter(mask.astype(float), sigma=sigma_smooth)
    phi = np.clip(phi, 0.02, 1.0)
    return phi, anchor


def build_component_table() -> pd.DataFrame:
    """Return formatted component summary DataFrame (Table 2)."""
    return pd.DataFrame([
        {
            "Component ID": k,
            "Engineering Name": v["label"],
            "Target Industrial Application": v["app"],
            "Primary Qualification Criterion": v["crit_metric"],
        }
        for k, v in COMPONENTS.items()
    ])
