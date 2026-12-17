"""
Batch driver for the FEniCSx + NeuralOperator LPBF pipeline.
Generates the 216-solve dataset (6 alloys x 6 geometries x 6 process regimes),
trains the Sobolev-H1 FNO alongside L2-FNO and U-Net baselines, runs Eagar-Tsai
validation, and writes CSV tables, 300-DPI figures, and 2D/3D animations.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.materials import ALLOYS, build_property_tables
from src.geometries import COMPONENTS, build_component_table
from src.fem_solver import FEniCSxLPBFSolver
from src.neural_operator import build_fno_model, UNetBaseline, train_operator_model
from src.validation import run_experimental_validation
from src.schematics_cad import (
    render_graphical_abstract,
    render_figure1_workflow,
    render_cad_industrial_suite,
)
from src.visualization import (
    plot_process_window,
    plot_experimental_validation,
    plot_multiparameter_sweeps,
    plot_component_geometries_gallery,
    plot_full_field_comparison,
    plot_component_gallery_stress,
    plot_36_heatmaps,
    plot_closed_loop_control,
    render_animations,
)


REGIMES = [
    ("Low-VED", 0.80, 1.18, 0.0),
    ("Mid-Low", 0.90, 1.08, 0.0),
    ("Nominal", 1.00, 1.00, 0.0),
    ("High-VED", 1.12, 0.90, 0.0),
    ("High-Power-Pre", 1.18, 0.95, 50.0),
    ("Eco-Low-Pre", 0.88, 1.00, -30.0),
]


def main():
    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "outputs"))
    fig_dir = os.path.join(out_dir, "figures")
    tab_dir = os.path.join(out_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    np.random.seed(42)
    torch.manual_seed(42)

    df_props, df_params = build_property_tables()
    df_comps = build_component_table()
    df_props.to_csv(os.path.join(tab_dir, "Table1A_Material_Properties.csv"), index=False)
    df_params.to_csv(os.path.join(tab_dir, "Table1B_Process_Parameters.csv"), index=False)
    df_comps.to_csv(os.path.join(tab_dir, "Table2_Industrial_Components.csv"), index=False)

    df_val = run_experimental_validation()
    df_val.to_csv(os.path.join(tab_dir, "Table4_Experimental_Validation.csv"), index=False)

    render_graphical_abstract(fig_dir)
    render_figure1_workflow(fig_dir)
    render_cad_industrial_suite(fig_dir)
    plot_process_window(fig_dir)
    plot_experimental_validation(df_val, fig_dir)
    plot_multiparameter_sweeps(fig_dir)
    plot_component_geometries_gallery(fig_dir)

    solver = FEniCSxLPBFSolver(nx=48, ny=48)
    alloy_keys = list(ALLOYS.keys())
    comp_keys = list(COMPONENTS.keys())

    X_list, Y_list, meta_list = [], [], []
    for a_key in alloy_keys:
        p = ALLOYS[a_key]
        for c_key in comp_keys:
            for r_name, ps, vs, dT0 in REGIMES:
                out = solver.solve_coupled(a_key, c_key, P_scale=ps, v_scale=vs, preheat_delta=dT0, n_steps=8)
                Q_norm = (out["Q"] / (out["Q"].max() + 1e-12)) * (ps / vs)
                alpha_norm = np.full_like(out["phi"], np.log10(p["alpha_th"] * 1e6) / 2.0)
                ved_norm = np.full_like(out["phi"], (p["VED"] * ps / vs) / 150.0)
                te_norm = np.full_like(out["phi"], (p["T_pre"] + dT0) / 500.0 + 0.1 * p["thermo_elastic_idx"])

                x_sample = np.stack([
                    solver.Xn, solver.Yn, out["phi"], Q_norm, alpha_norm, ved_norm, te_norm
                ], axis=0).astype(np.float32)

                y_sample = np.stack([
                    out["T"], out["gradT"] / 1e5, out["sigma_vM"], out["u_mag"]
                ], axis=0).astype(np.float32)

                X_list.append(x_sample)
                Y_list.append(y_sample)
                meta_list.append({"alloy": a_key, "comp": c_key, "regime": r_name, "fem_time_s": out["solve_time_s"]})

    X_all = np.stack(X_list, axis=0)
    Y_all = np.stack(Y_list, axis=0)

    idx_all = np.arange(len(meta_list))
    val_mask = np.array([
        (alloy_keys.index(m["alloy"]) + comp_keys.index(m["comp"])) % 3 == 0 and m["regime"] in ("Low-VED", "High-VED")
        for m in meta_list
    ])
    train_idx = idx_all[~val_mask]
    val_idx = idx_all[val_mask]

    fno_sob = train_operator_model(build_fno_model(), X_all, Y_all, train_idx, val_idx, epochs=180, lam_h1=0.40, lam_mask=0.55)
    fno_l2 = train_operator_model(build_fno_model(), X_all, Y_all, train_idx, val_idx, epochs=180, lam_h1=0.0, lam_mask=0.0)
    unet_res = train_operator_model(UNetBaseline(), X_all, Y_all, train_idx, val_idx, epochs=180, lam_h1=0.40, lam_mask=0.55)

    nom_lookup = {(m["alloy"], m["comp"]): i for i, m in enumerate(meta_list) if m["regime"] == "Nominal"}

    rows_36 = []
    Y_pred_all = fno_sob["Y_pred"]
    for a_key in alloy_keys:
        p = ALLOYS[a_key]
        for c_key in comp_keys:
            idx = nom_lookup[(a_key, c_key)]
            yp = Y_pred_all[idx]
            solid = X_all[idx, 2] > 0.5
            T_max = float(yp[0, solid].max())
            G_max = float(yp[1, solid].max() * 1e5)
            T_dot = G_max * (p["v"] * 1e-3) * 0.18
            pdas = p["pdas_C"] * (max(T_dot, 1e3) ** (-p["pdas_n"]))
            svm_max = float(yp[2, solid].max())
            u_max = float(yp[3, solid].max())
            sr = svm_max / p["sigma_y"]
            status = "PASS (Optimal)" if sr <= 0.75 and u_max <= 45.0 else ("PASS (SR Recommended)" if sr <= 0.98 and u_max <= 85.0 else "CAUTION (Preheat/Support)")
            rows_36.append({
                "Alloy": a_key,
                "Component": COMPONENTS[c_key]["label"],
                "T_max (K)": round(T_max, 1),
                "G_max (1e5 K/m)": round(G_max / 1e5, 2),
                "Cooling Rate (1e5 K/s)": round(T_dot / 1e5, 2),
                "PDAS (um)": round(pdas, 2),
                "sigma_vM,max (MPa)": round(svm_max, 1),
                "sigma_vM / sigma_y": round(sr, 2),
                "u_max (um)": round(u_max, 2),
                "Qualification": status,
            })

    df_36 = pd.DataFrame(rows_36)
    df_36.to_csv(os.path.join(tab_dir, "Table3_36Config_DigitalTwin.csv"), index=False)

    s_idx = nom_lookup[("IN718", "C1_Turbine_Airfoil")]
    plot_full_field_comparison(solver.XX, solver.YY, Y_all[s_idx], Y_pred_all[s_idx], X_all[s_idx, 2], "IN718", "Turbine Airfoil", fig_dir)
    plot_component_gallery_stress(solver.XX, solver.YY, Y_pred_all, X_all, nom_lookup, fig_dir)
    plot_36_heatmaps(df_36, fig_dir)
    plot_closed_loop_control(fno_sob["model"], X_all, fno_sob["Y_mean"], fno_sob["Y_std"], fno_sob["X_mean"], fno_sob["X_std"], nom_lookup, fig_dir)
    render_animations(solver, Y_pred_all, nom_lookup, X_all, fig_dir)

    summary = {
        "n_solves": len(meta_list),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "mean_fem_ms": float(np.mean([m["fem_time_s"] for m in meta_list]) * 1e3),
        "fno_single_ms": fno_sob["single_ms"],
        "fno_batch_ms": fno_sob["batch_ms"],
        "sobolev_fno_metrics": fno_sob["val_metrics"],
        "l2_fno_metrics": fno_l2["val_metrics"],
        "unet_metrics": unet_res["val_metrics"],
    }
    with open(os.path.join(out_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Pipeline complete. Outputs written to:", out_dir)


if __name__ == "__main__":
    main()
