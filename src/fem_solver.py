"""
High-fidelity FEniCSx (dolfinx + UFL + PETSc) coupled transient nonlinear
heat transfer and plane-strain inherent-strain thermo-mechanical solver.
"""

import time
import numpy as np
from .materials import ALLOYS
from .geometries import build_component_mask

try:
    from mpi4py import MPI
    from petsc4py import PETSc
    import ufl
    from dolfinx import mesh as dmesh, fem as dfem
    import dolfinx.fem.petsc
    HAS_DOLFINX = True
except ImportError:
    HAS_DOLFINX = False


class FEniCSxLPBFSolver:
    """Reusable FEniCSx coupled thermal & plane-strain thermo-mechanical LPBF solver."""

    def __init__(self, nx: int = 48, ny: int = 48, lx: float = 12e-3, ly: float = 12e-3):
        if not HAS_DOLFINX:
            raise ImportError(
                "dolfinx / petsc4py / ufl are required for FEniCSxLPBFSolver. "
                "Run inside a Linux / Colab / Docker FEniCSx environment."
            )
        self.nx, self.ny, self.lx, self.ly = nx, ny, lx, ly
        self.msh = dmesh.create_rectangle(
            MPI.COMM_WORLD, [[0.0, 0.0], [lx, ly]], [nx, ny], dmesh.CellType.quadrilateral
        )
        self.V = dfem.FunctionSpace(self.msh, ("Lagrange", 1))
        self.W = dfem.VectorFunctionSpace(self.msh, ("Lagrange", 1))

        coords = self.V.tabulate_dof_coordinates()[:, :2]
        ix = np.rint(coords[:, 0] / (lx / nx)).astype(int)
        iy = np.rint(coords[:, 1] / (ly / ny)).astype(int)
        self.dof_to_grid = (iy, ix)

        self.xg = np.linspace(0.0, lx, nx + 1)
        self.yg = np.linspace(0.0, ly, ny + 1)
        self.XX, self.YY = np.meshgrid(self.xg, self.yg)
        self.Xn, self.Yn = self.XX / lx, self.YY / ly

        bottom_facets = dmesh.locate_entities_boundary(self.msh, 1, lambda x: np.isclose(x[1], 0.0))
        self.bc_T_dofs = dfem.locate_dofs_topological(self.V, 1, bottom_facets)
        self.bc_u_dofs = dfem.locate_dofs_topological(self.W, 1, bottom_facets)
        self.bc_u = dfem.dirichletbc(np.array([0.0, 0.0], dtype=PETSc.ScalarType), self.bc_u_dofs, self.W)

        self.rho_cp_fn = dfem.Function(self.V)
        self.k_fn = dfem.Function(self.V)
        self.Q_fn = dfem.Function(self.V)
        self.T_prev = dfem.Function(self.V)
        self.T_curr = dfem.Function(self.V)
        self.T0_const = dfem.Constant(self.msh, PETSc.ScalarType(353.0))
        self.dt_const = dfem.Constant(self.msh, PETSc.ScalarType(0.002))
        self.h_eff = dfem.Constant(self.msh, PETSc.ScalarType(1.6e5))

        # Thermal variational form
        T_tr = ufl.TrialFunction(self.V)
        v_t = ufl.TestFunction(self.V)
        self.a_th = dfem.form(
            (self.rho_cp_fn / self.dt_const) * T_tr * v_t * ufl.dx
            + self.k_fn * ufl.dot(ufl.grad(T_tr), ufl.grad(v_t)) * ufl.dx
            + self.h_eff * T_tr * v_t * ufl.dx
        )
        self.L_th = dfem.form(
            (self.rho_cp_fn / self.dt_const) * self.T_prev * v_t * ufl.dx
            + self.h_eff * self.T0_const * v_t * ufl.dx
            + self.Q_fn * v_t * ufl.dx
        )

        # Plane-strain thermo-elastic variational form:
        # sigma_ij = lambda * tr(eps) * delta_ij + 2*mu * eps_ij - (3*lambda + 2*mu) * eps_th * delta_ij
        self.lam_fn = dfem.Function(self.V)
        self.mu_fn = dfem.Function(self.V)
        self.eth_fn = dfem.Function(self.V)
        u_tr = ufl.TrialFunction(self.W)
        v_m = ufl.TestFunction(self.W)

        def eps(w):
            return ufl.sym(ufl.grad(w))

        def sig(w):
            return self.lam_fn * ufl.tr(eps(w)) * ufl.Identity(2) + 2.0 * self.mu_fn * eps(w)

        self.a_me = dfem.form(ufl.inner(sig(u_tr), eps(v_m)) * ufl.dx)
        self.L_me = dfem.form(
            ufl.inner((3.0 * self.lam_fn + 2.0 * self.mu_fn) * self.eth_fn * ufl.Identity(2), eps(v_m)) * ufl.dx
        )

        self.A_th = dfem.petsc.create_matrix(self.a_th)
        self.b_th = dfem.petsc.create_vector(self.L_th)
        self.ksp_th = PETSc.KSP().create(self.msh.comm)
        self.ksp_th.setOperators(self.A_th)
        self.ksp_th.setType(PETSc.KSP.Type.PREONLY)
        self.ksp_th.getPC().setType(PETSc.PC.Type.LU)

        self.A_me = dfem.petsc.create_matrix(self.a_me)
        self.b_me = dfem.petsc.create_vector(self.L_me)
        self.u_sol = dfem.Function(self.W)
        self.ksp_me = PETSc.KSP().create(self.msh.comm)
        self.ksp_me.setOperators(self.A_me)
        self.ksp_me.setType(PETSc.KSP.Type.PREONLY)
        self.ksp_me.getPC().setType(PETSc.PC.Type.LU)

    def _set_grid_to_func(self, fn, grid_2d: np.ndarray) -> None:
        arr = np.empty_like(fn.x.array)
        iy, ix = self.dof_to_grid
        arr[:] = grid_2d[iy, ix]
        fn.x.array[:] = arr

    def _get_func_to_grid(self, fn) -> np.ndarray:
        grid = np.zeros((self.ny + 1, self.nx + 1), dtype=np.float64)
        iy, ix = self.dof_to_grid
        grid[iy, ix] = fn.x.array[:]
        return grid

    def solve_coupled(
        self,
        alloy_key: str,
        comp_id: str,
        P_scale: float = 1.0,
        v_scale: float = 1.0,
        preheat_delta: float = 0.0,
        n_steps: int = 8,
        return_history: bool = False,
    ) -> dict:
        """
        Solve coupled transient nonlinear heat transfer + plane-strain inherent-strain mechanics.
        """
        t_start = time.perf_counter()
        p = ALLOYS[alloy_key]
        P_eff = p["P"] * P_scale
        v_eff = p["v"] * v_scale * 1e-3
        T0 = p["T_pre"] + preheat_delta

        phi_grid, (ax, ay) = build_component_mask(comp_id, self.Xn, self.Yn)
        self.T0_const.value = PETSc.ScalarType(T0)
        dt_val = 0.0014 / max(v_scale, 0.5)
        self.dt_const.value = PETSc.ScalarType(dt_val)

        k_grid = p["k"] * (0.02 + 0.98 * phi_grid)
        self._set_grid_to_func(self.k_fn, k_grid)

        self.T_prev.x.array[:] = T0
        bc_T = dfem.dirichletbc(PETSc.ScalarType(T0), self.bc_T_dofs, self.V)

        scan_len = 0.36 * self.lx
        x_start = max(0.16 * self.lx, ax * self.lx - 0.5 * scan_len)
        x_end = min(0.84 * self.lx, ax * self.lx + 0.5 * scan_len)
        y_beam = ay * self.ly
        r_beam = 0.42e-3  # finer meso-scale beam envelope so active scan zone reaches >= T_l

        q_amp = (p["A_abs"] * P_eff) / (np.pi * (r_beam**2) * (p["t"] * 1e-6) * 0.85)
        q_amp *= 0.65 + 0.35 * (p["k"] / 25.0) ** 0.55

        T_history = []
        Q_last = None
        dT_m = max(0.5 * (p["T_l"] - p["T_s"]), 25.0)
        T_m = 0.5 * (p["T_s"] + p["T_l"])

        for step in range(n_steps):
            frac = (step + 1) / n_steps
            xb = x_start + frac * (x_end - x_start)
            yb = y_beam + 0.035 * self.ly * np.sin(2.0 * np.pi * frac)

            T_g = self._get_func_to_grid(self.T_prev)
            cp_app = p["cp"] + (p["L_f"] / (np.sqrt(2.0 * np.pi) * dT_m)) * np.exp(
                -0.5 * ((T_g - T_m) / dT_m) ** 2
            )
            rho_cp_grid = p["rho"] * cp_app * (0.45 + 0.55 * phi_grid)
            self._set_grid_to_func(self.rho_cp_fn, rho_cp_grid)

            Q_grid = q_amp * np.exp(-2.0 * ((self.XX - xb) ** 2 + (self.YY - yb) ** 2) / (r_beam**2)) * (
                0.08 + 0.92 * phi_grid
            )
            self._set_grid_to_func(self.Q_fn, Q_grid)
            Q_last = Q_grid

            self.A_th.zeroEntries()
            dfem.petsc.assemble_matrix(self.A_th, self.a_th, bcs=[bc_T])
            self.A_th.assemble()
            with self.b_th.localForm() as loc_b:
                loc_b.set(0.0)
            dfem.petsc.assemble_vector(self.b_th, self.L_th)
            dfem.petsc.apply_lifting(self.b_th, [self.a_th], [[bc_T]])
            self.b_th.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
            dfem.petsc.set_bc(self.b_th, [bc_T])
            self.ksp_th.solve(self.b_th, self.T_curr.vector)
            self.T_curr.x.scatter_forward()
            self.T_prev.x.array[:] = np.clip(self.T_curr.x.array[:], T0, p["T_v"])
            if return_history:
                T_history.append(self._get_func_to_grid(self.T_prev).copy())

        T_grid = self._get_func_to_grid(self.T_prev)
        dT_dy, dT_dx = np.gradient(T_grid, self.ly / self.ny, self.lx / self.nx)
        gradT_grid = np.sqrt(dT_dx**2 + dT_dy**2) * phi_grid

        E_grid = p["E"] * (1e-3 + 0.999 * phi_grid)
        nu = p["nu"]
        lam_grid = E_grid * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu_grid = E_grid / (2.0 * (1.0 + nu))
        self._set_grid_to_func(self.lam_fn, lam_grid)
        self._set_grid_to_func(self.mu_fn, mu_grid)

        dT_eff = np.clip(T_grid - T0, 0.0, p["T_s"] - T0) * 0.42 * phi_grid
        eth_grid = p["alpha_cte"] * dT_eff
        self._set_grid_to_func(self.eth_fn, eth_grid)

        self.A_me.zeroEntries()
        dfem.petsc.assemble_matrix(self.A_me, self.a_me, bcs=[self.bc_u])
        self.A_me.assemble()
        with self.b_me.localForm() as loc_b:
            loc_b.set(0.0)
        dfem.petsc.assemble_vector(self.b_me, self.L_me)
        dfem.petsc.apply_lifting(self.b_me, [self.a_me], [[self.bc_u]])
        self.b_me.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        dfem.petsc.set_bc(self.b_me, [self.bc_u])
        self.ksp_me.solve(self.b_me, self.u_sol.vector)
        self.u_sol.x.scatter_forward()

        u_raw = self.u_sol.x.array.reshape(-1, 2)
        ux_grid = np.zeros((self.ny + 1, self.nx + 1))
        uy_grid = np.zeros((self.ny + 1, self.nx + 1))
        iy, ix = self.dof_to_grid
        ux_grid[iy, ix] = u_raw[:, 0]
        uy_grid[iy, ix] = u_raw[:, 1]
        u_mag_um = np.sqrt(ux_grid**2 + uy_grid**2) * 1e6 * phi_grid

        dux_dy, dux_dx = np.gradient(ux_grid, self.ly / self.ny, self.lx / self.nx)
        duy_dy, duy_dx = np.gradient(uy_grid, self.ly / self.ny, self.lx / self.nx)
        exx = dux_dx - eth_grid
        eyy = duy_dy - eth_grid
        exy = 0.5 * (dux_dy + duy_dx)
        # Exact 2D plane-strain (eps_zz = 0 -> elastic zz strain = -eth_grid)
        ezz = -eth_grid
        tr_e3 = exx + eyy + ezz
        sxx = (lam_grid * tr_e3 + 2.0 * mu_grid * exx) / 1e6
        syy = (lam_grid * tr_e3 + 2.0 * mu_grid * eyy) / 1e6
        szz = (lam_grid * tr_e3 + 2.0 * mu_grid * ezz) / 1e6
        sxy = (2.0 * mu_grid * exy) / 1e6

        svm_el = np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * sxy**2)
        sy = p["sigma_y"]
        svm_ep = np.where(svm_el > sy, sy + 0.04 * (svm_el - sy), svm_el) * phi_grid

        elapsed = time.perf_counter() - t_start
        res = {
            "phi": phi_grid,
            "Q": Q_last,
            "T": T_grid,
            "gradT": gradT_grid,
            "sigma_vM": svm_ep,
            "u_mag": u_mag_um,
            "ux": ux_grid * 1e6,
            "uy": uy_grid * 1e6,
            "solve_time_s": elapsed,
            "P_eff": P_eff,
            "v_eff_mms": v_eff * 1e3,
        }
        if return_history:
            res["T_history"] = T_history
        return res
