# FEniCSx + NeuralOperator Digital Twin for Multi-Alloy LPBF

Coupled finite element solver (`dolfinx` + `PETSc`) and 2D Fourier Neural Operator (`neuralop.models.FNO`) codebase for predicting transient thermal fields, thermal gradients, von Mises residual stress, and part distortion across six LPBF alloys and six engineering geometries.

## Scope

- **Alloys (`src/materials.py`)**: `Ti-6Al-4V`, `IN718`, `IN625`, `SS316L`, `AlSi10Mg`, and `CuCr1Zr`.
- **Geometries (`src/geometries.py`)**: Turbine airfoil (`C1`), rocket cooling manifold (`C2`), biomedical lattice bracket (`C3`), suspension bracket (`C4`), micro-channel heat exchanger (`C5`), and NIST AM-Bench cantilever bridge (`C6`).
- **FEM solver (`src/fem_solver.py`)**: Backward-Euler heat conduction with apparent heat capacity $c_{p,\mathrm{app}}(T)$ coupled sequentially to 2D plane-strain inherent-strain elasticity with J2 radial-return capping.
- **Operator surrogate (`src/neural_operator.py`)**: 2D FNO trained with an $L_2 + H^1$ Sobolev loss, alongside an $L_2$-only FNO and a 2D U-Net baseline.
- **Experimental validation (`src/validation.py`)**: Numerical 3D Eagar–Tsai quadrature benchmarked against NIST AM-Bench `AMB2018-02` (`IN625`) and `Ti-6Al-4V` single-track measurements without per-case empirical scaling.
- **Figures and CAD renders (`src/schematics_cad.py`, `src/visualization.py`)**: 300-DPI plots in Times New Roman, 3D extruded CAD views, multi-parameter sweeps, and 2D/3D GIF animations.

## Repository Layout

```text
lpbf-fenicsx-fno-digital-twin/
├── src/
│   ├── materials.py
│   ├── geometries.py
│   ├── fem_solver.py
│   ├── neural_operator.py
│   ├── validation.py
│   ├── visualization.py
│   └── schematics_cad.py
├── scripts/
│   └── run_full_pipeline.py
├── notebooks/
│   └── LPBF_FEniCSx_NeuralOperator_DigitalTwin_Q1_Upgraded.ipynb
├── manuscript/
│   ├── Manuscript_Main_Q1.md
│   └── Manuscript_Supplementary_Q1.md
├── tests/
│   └── test_physics_and_validation.py
├── environment.yml
└── requirements.txt
```

## Usage

### Local unit and analytical validation tests
Standard Python dependencies (`numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`, `torch`) are sufficient to run the material, geometry, validation, and loss tests:
```bash
python -m unittest discover -s tests -v
```

### Full FEniCSx + NeuralOperator pipeline (Linux / Docker / Colab)
```bash
conda env create -f environment.yml
conda activate lpbf-fenicsx-fno
python scripts/run_full_pipeline.py
```
Alternatively, open `notebooks/LPBF_FEniCSx_NeuralOperator_DigitalTwin_Q1_Upgraded.ipynb` in a Linux/Colab environment with `dolfinx` and `neuraloperator` installed and run all cells.
