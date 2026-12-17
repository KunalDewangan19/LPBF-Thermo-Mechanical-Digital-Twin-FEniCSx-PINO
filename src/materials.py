"""
Multi-alloy thermophysical, elastic-plastic, and LPBF process parameter database.
"""

import numpy as np
import pandas as pd


ALLOYS = {
    "Ti-6Al-4V": {
        "full_name": "Ti-6Al-4V (Grade 23 ELI)",
        "sector": "Aerospace & Biomedical",
        "rho": 4430.0,
        "cp": 560.0,
        "k": 21.9,
        "T_s": 1877.0,
        "T_l": 1933.0,
        "T_v": 3560.0,
        "L_f": 286e3,
        "A_abs": 0.42,
        "E": 113.8e9,
        "nu": 0.342,
        "alpha_cte": 8.6e-6,
        "sigma_y": 1050.0,
        "sigma_uts": 1180.0,
        "P": 195.0,
        "v": 1000.0,
        "h": 100.0,
        "t": 30.0,
        "d_spot": 100.0,
        "T_pre": 473.0,
        "scan_strategy": "67 deg Rotated Stripe (5 mm)",
        "gas": "Argon (99.999%, O2 < 100 ppm)",
        "post_ht": "Stress Relief 650 C / 2 h (Vacuum)",
        "pdas_C": 42.0,
        "pdas_n": 0.33,
    },
    "IN718": {
        "full_name": "Inconel 718 (UNS N07718)",
        "sector": "Gas Turbine & Rocket Propulsion",
        "rho": 8190.0,
        "cp": 545.0,
        "k": 24.8,
        "T_s": 1533.0,
        "T_l": 1609.0,
        "T_v": 3188.0,
        "L_f": 210e3,
        "A_abs": 0.45,
        "E": 200.0e9,
        "nu": 0.294,
        "alpha_cte": 13.0e-6,
        "sigma_y": 760.0,
        "sigma_uts": 1050.0,
        "P": 285.0,
        "v": 960.0,
        "h": 110.0,
        "t": 40.0,
        "d_spot": 75.0,
        "T_pre": 353.0,
        "scan_strategy": "67 deg Rotated Stripe (10 mm)",
        "gas": "Argon (99.999%, O2 < 50 ppm)",
        "post_ht": "AMS 5662 Sol. 980 C/1h + DA 720/620 C",
        "pdas_C": 55.0,
        "pdas_n": 0.34,
    },
    "IN625": {
        "full_name": "Inconel 625 (NIST AM-Bench Ref.)",
        "sector": "Aerospace, Marine & Metrology",
        "rho": 8440.0,
        "cp": 560.0,
        "k": 21.3,
        "T_s": 1563.0,
        "T_l": 1623.0,
        "T_v": 3200.0,
        "L_f": 227e3,
        "A_abs": 0.43,
        "E": 205.0e9,
        "nu": 0.278,
        "alpha_cte": 12.8e-6,
        "sigma_y": 640.0,
        "sigma_uts": 920.0,
        "P": 195.0,
        "v": 800.0,
        "h": 100.0,
        "t": 20.0,
        "d_spot": 100.0,
        "T_pre": 353.0,
        "scan_strategy": "67 deg Rotated Bidirectional",
        "gas": "Argon (99.999%, O2 < 100 ppm)",
        "post_ht": "Stress Relief 870 C / 1 h (Vacuum)",
        "pdas_C": 52.0,
        "pdas_n": 0.33,
    },
    "SS316L": {
        "full_name": "AISI 316L Stainless Steel",
        "sector": "Chemical, Nuclear & Tooling",
        "rho": 7990.0,
        "cp": 550.0,
        "k": 23.5,
        "T_s": 1648.0,
        "T_l": 1673.0,
        "T_v": 3090.0,
        "L_f": 272e3,
        "A_abs": 0.40,
        "E": 193.0e9,
        "nu": 0.290,
        "alpha_cte": 16.5e-6,
        "sigma_y": 520.0,
        "sigma_uts": 640.0,
        "P": 260.0,
        "v": 900.0,
        "h": 100.0,
        "t": 30.0,
        "d_spot": 100.0,
        "T_pre": 353.0,
        "scan_strategy": "90 deg Chessboard (5x5 mm islands)",
        "gas": "Nitrogen / Argon (O2 < 200 ppm)",
        "post_ht": "Stress Relief 650 C / 2 h (Furnace Cool)",
        "pdas_C": 60.0,
        "pdas_n": 0.35,
    },
    "AlSi10Mg": {
        "full_name": "AlSi10Mg (EN AC-43000)",
        "sector": "Automotive & Thermal Management",
        "rho": 2670.0,
        "cp": 910.0,
        "k": 145.0,
        "T_s": 830.0,
        "T_l": 870.0,
        "T_v": 2740.0,
        "L_f": 397e3,
        "A_abs": 0.28,
        "E": 70.0e9,
        "nu": 0.330,
        "alpha_cte": 20.5e-6,
        "sigma_y": 275.0,
        "sigma_uts": 410.0,
        "P": 250.0,
        "v": 1200.0,
        "h": 130.0,
        "t": 30.0,
        "d_spot": 100.0,
        "T_pre": 423.0,
        "scan_strategy": "67 deg Rotated Stripe (7 mm)",
        "gas": "Argon (99.999%, O2 < 100 ppm)",
        "post_ht": "Stress Relief / T5 300 C / 2 h (Air Cool)",
        "pdas_C": 38.0,
        "pdas_n": 0.32,
    },
    "CuCr1Zr": {
        "full_name": "CuCr1Zr (UNS C18150)",
        "sector": "Rocket Nozzles & High-Flux Heat Exchangers",
        "rho": 8890.0,
        "cp": 415.0,
        "k": 290.0,
        "T_s": 1343.0,
        "T_l": 1358.0,
        "T_v": 2835.0,
        "L_f": 205e3,
        "A_abs": 0.24,
        "E": 128.0e9,
        "nu": 0.340,
        "alpha_cte": 17.0e-6,
        "sigma_y": 260.0,
        "sigma_uts": 450.0,
        "P": 440.0,
        "v": 550.0,
        "h": 90.0,
        "t": 30.0,
        "d_spot": 100.0,
        "T_pre": 373.0,
        "scan_strategy": "67 deg Meander + Contour Remelt",
        "gas": "Argon (99.999%, O2 < 50 ppm)",
        "post_ht": "Sol. 1000 C/1h WQ + Age 580 C/5h AC",
        "pdas_C": 46.0,
        "pdas_n": 0.33,
    },
}


def compute_derived_metrics(alloys: dict = ALLOYS) -> dict:
    """Populate derived thermal diffusivity, VED, LED, normalized enthalpy, Peclet number, and thermo-elastic index."""
    for p in alloys.values():
        p["alpha_th"] = p["k"] / (p["rho"] * p["cp"])
        p["VED"] = p["P"] / (p["v"] * (p["h"] * 1e-3) * (p["t"] * 1e-3))
        p["LED"] = p["P"] / (p["v"] * 1e-3)
        h_s = p["rho"] * p["cp"] * (p["T_l"] - p["T_pre"]) + p["rho"] * p["L_f"]
        sigma_b = (p["d_spot"] * 1e-6) / 4.0
        p["norm_H"] = (p["A_abs"] * p["P"]) / (
            h_s * np.sqrt(np.pi * p["alpha_th"] * (p["v"] * 1e-3) * (sigma_b**3))
        )
        p["peclet"] = (p["v"] * 1e-3) * (p["d_spot"] * 1e-6 / 2.0) / (2.0 * p["alpha_th"])
        p["thermo_elastic_idx"] = (p["E"] * p["alpha_cte"] * (p["T_s"] - p["T_pre"])) / (p["sigma_y"] * 1e6)
    return alloys


compute_derived_metrics(ALLOYS)


def build_property_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return formatted DataFrames for Table 1A (material properties) and Table 1B (process parameters)."""
    t1a_rows = []
    t1b_rows = []
    for name, p in ALLOYS.items():
        t1a_rows.append({
            "Alloy": name,
            "Density (kg/m3)": f"{p['rho']:.0f}",
            "cp (J/kg.K)": f"{p['cp']:.0f}",
            "k (W/m.K)": f"{p['k']:.1f}",
            "Diffusivity (mm2/s)": f"{p['alpha_th']*1e6:.2f}",
            "Ts (K)": f"{p['T_s']:.0f}",
            "Tl (K)": f"{p['T_l']:.0f}",
            "Lf (kJ/kg)": f"{p['L_f']/1e3:.0f}",
            "A": f"{p['A_abs']:.2f}",
            "E (GPa)": f"{p['E']/1e9:.1f}",
            "nu": f"{p['nu']:.3f}",
            "CTE (1e-6/K)": f"{p['alpha_cte']*1e6:.1f}",
            "Yield (MPa)": f"{p['sigma_y']:.0f}",
            "UTS (MPa)": f"{p['sigma_uts']:.0f}",
        })
        t1b_rows.append({
            "Alloy": name,
            "Primary Sector": p["sector"],
            "P (W)": f"{p['P']:.0f}",
            "v (mm/s)": f"{p['v']:.0f}",
            "h (um)": f"{p['h']:.0f}",
            "t (um)": f"{p['t']:.0f}",
            "d_spot (um)": f"{p['d_spot']:.0f}",
            "T0 (K)": f"{p['T_pre']:.0f}",
            "VED (J/mm3)": f"{p['VED']:.1f}",
            "LED (J/m)": f"{p['LED']:.1f}",
            "Norm. Enthalpy": f"{p['norm_H']:.2f}",
            "Peclet": f"{p['peclet']:.2f}",
            "Scan Strategy": p["scan_strategy"],
            "Shielding Gas": p["gas"],
            "Post-Build HT": p["post_ht"],
        })
    return pd.DataFrame(t1a_rows), pd.DataFrame(t1b_rows)
