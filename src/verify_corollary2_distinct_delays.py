import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import time
import multiprocessing as mp
import concurrent.futures
import numpy as np
import scipy.linalg as la
import cvxpy as cp

from run_all_experiments import (
    build_matrix_ellipsoid,
    compute_rigorous_window_residual_bounds,
    extract_verified_conic_dual_certificate,
    compute_eigenvalue_margins,
    count_scalar_vars,
    has_active_mosek,
    solve_sdp,
)


def _build_dual_bezier_problem(n, m, h_bar_x, h_bar_u, data_ellipsoid,
                               mu_x=0.30, mu_u=0.65, order=2,
                               eps1=0.45, eps2=0.0, eps3=0.0,
                               Bw=None, Cz=None, Czh=None, Dzu=None, Dzw=None,
                               eps_tol=1e-6, mode="min_gamma", gamma_cap=None):
    """
    Corollary 2: Unpartitioned Multi-Channel Bezier-Legendre + Z1x + Z1u Synthesis
    for Simultaneous Unmatched State & Actuator Delays (h_bar_x != h_bar_u, mu_x != mu_u).
      - order == 0: Dual-Jensen baseline
      - order in {1, 2}: Dual Bezier-Legendre with Z1x, Z1u, S0x, S0u, S1x, S2x, S1u, S2u
    """
    Zc_T, A_mat, Q_mat = data_ellipsoid
    s_slack = cp.Variable() if mode == "phase1" else None
    hinf_mode = (mode != "phase1")
    gamma_sq = cp.Variable(pos=True) if hinf_mode else None

    if order == 0:
        cur = 0
        ixd = cur; cur += 1
        ix0 = cur; cur += 1
        ixhx = cur; cur += 1
        ixbx = cur; cur += 1
        ixhu = cur; cur += 1
        ixbu = cur; cur += 1
        dim_xi = cur * n

        def blk(b):
            M = np.zeros((n, dim_xi)); M[:, b * n:(b + 1) * n] = np.eye(n); return M

        def sym_p(X): return X + X.T

        P0 = cp.Variable((n, n), symmetric=True)
        R0x = cp.Variable((n, n), symmetric=True)
        R0u = cp.Variable((n, n), symmetric=True)
        Tx = cp.Variable((n, n), symmetric=True)
        Tu = cp.Variable((n, n), symmetric=True)
        Ux = cp.Variable((n, n), symmetric=True)
        Uu = cp.Variable((n, n), symmetric=True)
        G_t = cp.Variable((n, n))
        Y_u = cp.Variable((m, n))
        pos_vars = [P0, R0x, R0u, Tx, Tu, Ux, Uu, G_t + G_t.T]
        constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if mode == "phase1"
                       else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])
        if mode == "feas_cap" and gamma_cap is not None:
            constraints.append(gamma_sq <= gamma_cap ** 2)

        M_desc = eps1 * blk(ixd) + blk(ix0) + eps2 * blk(ixhx) + eps3 * blk(ixhu)
        L_reg = cp.vstack([G_t @ blk(ix0), G_t @ blk(ixhx), Y_u @ blk(ixhu)])
        MQM = M_desc.T @ Q_mat @ M_desc
        exd = blk(ixd); p_r = L_reg.shape[0]
        Desc_c = M_desc.T @ (-G_t @ exd + Zc_T @ L_reg)
        E1x = blk(ix0) - blk(ixhx); E2x = blk(ixhx) - blk(ixbx)
        E1u = blk(ix0) - blk(ixhu); E2u = blk(ixhu) - blk(ixbu)
        Epx = np.vstack([E1x, E2x]); Epu = np.vstack([E1u, E2u])

        lmi_exprs, lam_vars = [], []
        for hdx in [-mu_x, mu_x]:
            for hdu in [-mu_u, mu_u]:
                Mh1x = cp.Variable((2 * n, n)); Mh2x = cp.Variable((2 * n, n))
                Mh1u = cp.Variable((2 * n, n)); Mh2u = cp.Variable((2 * n, n))
                M1x = Epx.T @ Mh1x; M2x = Epx.T @ Mh2x
                M1u = Epu.T @ Mh1u; M2u = Epu.T @ Mh2u
                Base = (sym_p(blk(ix0).T @ P0 @ exd + Desc_c + M1x @ E1x + M2x @ E2x + M1u @ E1u + M2u @ E2u)
                        + (h_bar_x ** 2) * (exd.T @ R0x @ exd) + (h_bar_u ** 2) * (exd.T @ R0u @ exd)
                        + blk(ix0).T @ (Tx + Tu + Ux + Uu) @ blk(ix0)
                        - blk(ixbx).T @ Tx @ blk(ixbx) - blk(ixbu).T @ Tu @ blk(ixbu)
                        - (1.0 - hdx) * (blk(ixhx).T @ Ux @ blk(ixhx)) - (1.0 - hdu) * (blk(ixhu).T @ Uu @ blk(ixhu)))
                for Mx_a in [M2x, M1x]:
                    for Mu_a in [M2u, M1u]:
                        if mode == "phase1":
                            lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                            LMI = cp.bmat([
                                [Base + lam * MQM, Mx_a, Mu_a, L_reg.T],
                                [Mx_a.T, -R0x, np.zeros((n, n)), np.zeros((n, p_r))],
                                [Mu_a.T, np.zeros((n, n)), -R0u, np.zeros((n, p_r))],
                                [L_reg, np.zeros((p_r, n)), np.zeros((p_r, n)), -lam * A_mat],
                            ])
                            constraints.append(LMI << s_slack * np.eye(LMI.shape[0]))
                        else:
                            lam = cp.Variable(pos=True)
                            nw = Bw.shape[1]; nz = Cz.shape[0]
                            Lz_xi = Cz @ G_t @ blk(ix0) + Czh @ G_t @ blk(ixhx) + Dzu @ Y_u @ blk(ixhu)
                            Bw_term = M_desc.T @ Bw
                            Top = cp.bmat([[Base + lam * MQM, Bw_term], [Bw_term.T, -gamma_sq * np.eye(nw)]])
                            ec = [cp.vstack([Mx_a, np.zeros((nw, n))]), cp.vstack([Mu_a, np.zeros((nw, n))]),
                                  cp.vstack([L_reg.T, np.zeros((nw, p_r))]), cp.vstack([Lz_xi.T, Dzw.T])]
                            ed = [-R0x, -R0u, -lam * A_mat, -np.eye(nz)]
                            rows = [cp.hstack([Top] + ec)]
                            for ji, dm in enumerate(ed):
                                rows.append(cp.hstack([ec[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(ed)]))
                            LMI = cp.vstack(rows)
                            constraints.append(LMI << -eps_tol * np.eye(LMI.shape[0]))
                        lmi_exprs.append(LMI)
        if mode == "phase1":
            constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
            return cp.Problem(cp.Minimize(s_slack), constraints), lmi_exprs, pos_vars, G_t, Y_u, gamma_sq, s_slack
        obj = cp.Minimize(gamma_sq) if mode == "min_gamma" else cp.Minimize(0)
        return cp.Problem(obj, constraints), lmi_exprs, pos_vars, G_t, Y_u, gamma_sq, s_slack

    # Order p in {1, 2}: Dual Bezier-Legendre + Z1x + Z1u Synthesis
    dbl = (order + 1) * n
    cur = 0
    ixd = cur; cur += 1; ix0 = cur; cur += 1
    ixhx = cur; cur += 1; ixbx = cur; cur += 1; ixdbx = cur; cur += 1
    ixhu = cur; cur += 1; ixbu = cur; cur += 1; ixdbu = cur; cur += 1
    iom1x = [cur + r for r in range(order)]; cur += order
    iom2x = [cur + r for r in range(order)]; cur += order
    iom1u = [cur + r for r in range(order)]; cur += order
    iom2u = [cur + r for r in range(order)]; cur += order
    dim_xi = cur * n

    def blk(b):
        M = np.zeros((n, dim_xi)); M[:, b * n:(b + 1) * n] = np.eye(n); return M

    def sym_p(X): return X + X.T

    def bl_vec(xb, xa, oms):
        rows = [xb - xa]
        if order >= 1: rows.append(xb + xa - 2.0 * oms[0])
        if order >= 2: rows.append(xb - xa - 6.0 * oms[1])
        return np.vstack(rows)

    def diag_R(Q):
        blocks = [(2 * r + 1) * Q for r in range(order + 1)]
        return cp.bmat([[blocks[i] if i == j else np.zeros((n, n)) for j in range(len(blocks))]
                        for i in range(len(blocks))])

    dim_chi = (3 + 4 * order) * n
    P0 = cp.Variable((dim_chi, dim_chi), symmetric=True)
    R0x = cp.Variable((n, n), symmetric=True); Z1x = cp.Variable((n, n), symmetric=True)
    R0u = cp.Variable((n, n), symmetric=True); Z1u = cp.Variable((n, n), symmetric=True)
    S0x = cp.Variable((2 * n, 2 * n), symmetric=True); S0u = cp.Variable((2 * n, 2 * n), symmetric=True)
    S1x = cp.Variable((2 * n, 2 * n), symmetric=True); S2x = cp.Variable((2 * n, 2 * n), symmetric=True)
    S1u = cp.Variable((2 * n, 2 * n), symmetric=True); S2u = cp.Variable((2 * n, 2 * n), symmetric=True)
    G_t = cp.Variable((n, n))
    Y_u = cp.Variable((m, n))
    pos_vars = [P0, R0x, Z1x, R0u, Z1u, S0x, S0u, S1x, S2x, S1u, S2u, G_t + G_t.T]
    constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if mode == "phase1"
                   else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])
    if mode == "feas_cap" and gamma_cap is not None:
        constraints.append(gamma_sq <= gamma_cap ** 2)

    M_desc = eps1 * blk(ixd) + blk(ix0) + eps2 * blk(ixhx) + eps3 * blk(ixhu)
    L_reg = cp.vstack([G_t @ blk(ix0), G_t @ blk(ixhx), Y_u @ blk(ixhu)])
    MQM = M_desc.T @ Q_mat @ M_desc
    exd = blk(ixd); p_r = L_reg.shape[0]
    Desc_c = M_desc.T @ (-G_t @ exd + Zc_T @ L_reg)

    E1x = bl_vec(blk(ix0), blk(ixhx), [blk(iom1x[r]) for r in range(order)])
    E2x = bl_vec(blk(ixhx), blk(ixbx), [blk(iom2x[r]) for r in range(order)])
    E1u = bl_vec(blk(ix0), blk(ixhu), [blk(iom1u[r]) for r in range(order)])
    E2u = bl_vec(blk(ixhu), blk(ixbu), [blk(iom2u[r]) for r in range(order)])
    Epx = np.vstack([E1x, E2x]); Epu = np.vstack([E1u, E2u])

    G0 = np.vstack([blk(ix0), blk(ixbx), blk(ixbu)]
                   + [np.zeros((n, dim_xi))] * order + [blk(iom2x[r]) for r in range(order)]
                   + [np.zeros((n, dim_xi))] * order + [blk(iom2u[r]) for r in range(order)])
    Gx1 = np.vstack([np.zeros((3 * n, dim_xi))]
                    + [blk(iom1x[r]) for r in range(order)] + [-blk(iom2x[r]) for r in range(order)]
                    + [np.zeros((2 * order * n, dim_xi))])
    Gu1 = np.vstack([np.zeros(((3 + 2 * order) * n, dim_xi))]
                    + [blk(iom1u[r]) for r in range(order)] + [-blk(iom2u[r]) for r in range(order)])

    lmi_exprs, lam_vars = [], []
    for hdx in [-mu_x, mu_x]:
        for hdu in [-mu_u, mu_u]:
            Rk1x = diag_R(R0x + (1.0 - hdx) * Z1x); Rk2x = diag_R(R0x)
            Rk1u = diag_R(R0u + (1.0 - hdu) * Z1u); Rk2u = diag_R(R0u)
            Mh1x = cp.Variable((2 * dbl, dbl)); Mh2x = cp.Variable((2 * dbl, dbl))
            Mh1u = cp.Variable((2 * dbl, dbl)); Mh2u = cp.Variable((2 * dbl, dbl))
            M1x = Epx.T @ Mh1x; M2x = Epx.T @ Mh2x
            M1u = Epu.T @ Mh1u; M2u = Epu.T @ Mh2u

            Gcd_l = [exd, blk(ixdbx), blk(ixdbu)]
            if order >= 1: Gcd_l.append((1.0 / h_bar_x) * (blk(ix0) - (1.0 - hdx) * blk(ixhx)))
            if order >= 2: Gcd_l.append((1.0 / h_bar_x) * (blk(ix0) + (1.0 - hdx) * blk(ixhx) - (2.0 - hdx) * blk(iom1x[0]) - hdx * blk(iom1x[1])))
            if order >= 1: Gcd_l.append((1.0 / h_bar_x) * ((1.0 - hdx) * blk(ixhx) - blk(ixbx)))
            if order >= 2: Gcd_l.append((1.0 / h_bar_x) * ((1.0 - hdx) * blk(ixhx) + blk(ixbx) - (2.0 - hdx) * blk(iom2x[0]) + hdx * blk(iom2x[1])))
            if order >= 1: Gcd_l.append((1.0 / h_bar_u) * (blk(ix0) - (1.0 - hdu) * blk(ixhu)))
            if order >= 2: Gcd_l.append((1.0 / h_bar_u) * (blk(ix0) + (1.0 - hdu) * blk(ixhu) - (2.0 - hdu) * blk(iom1u[0]) - hdu * blk(iom1u[1])))
            if order >= 1: Gcd_l.append((1.0 / h_bar_u) * ((1.0 - hdu) * blk(ixhu) - blk(ixbu)))
            if order >= 2: Gcd_l.append((1.0 / h_bar_u) * ((1.0 - hdu) * blk(ixhu) + blk(ixbu) - (2.0 - hdu) * blk(iom2u[0]) + hdu * blk(iom2u[1])))
            Gcd = np.vstack(Gcd_l)

            v0 = np.vstack([blk(ix0), exd]); vbx = np.vstack([blk(ixbx), blk(ixdbx)]); vbu = np.vstack([blk(ixbu), blk(ixdbu)])
            v1tx = np.vstack([blk(ix0), blk(ix0)]); v1hx = np.vstack([blk(ixhx), blk(ix0)])
            v2hx = np.vstack([blk(ixhx), blk(ixbx)]); v2bx = np.vstack([blk(ixbx), blk(ixbx)])
            v1tu = np.vstack([blk(ix0), blk(ix0)]); v1hu = np.vstack([blk(ixhu), blk(ix0)])
            v2hu = np.vstack([blk(ixhu), blk(ixbu)]); v2bu = np.vstack([blk(ixbu), blk(ixbu)])
            I2tx = np.vstack([blk(iom2x[0]), blk(ixbx)]); I2dx = np.vstack([np.zeros((n, dim_xi)), blk(ixdbx)])
            I1tx = np.vstack([blk(iom1x[0]), blk(ix0)]);  I1dx = np.vstack([np.zeros((n, dim_xi)), exd])
            I2tu = np.vstack([blk(iom2u[0]), blk(ixbu)]); I2du = np.vstack([np.zeros((n, dim_xi)), blk(ixdbu)])
            I1tu = np.vstack([blk(iom1u[0]), blk(ix0)]);  I1du = np.vstack([np.zeros((n, dim_xi)), exd])

            Base = ((h_bar_x ** 2) * (exd.T @ R0x @ exd) + (h_bar_u ** 2) * (exd.T @ R0u @ exd)
                    + v0.T @ (S0x + S0u) @ v0 - vbx.T @ S0x @ vbx - vbu.T @ S0u @ vbu
                    + v1tx.T @ S1x @ v1tx - (1.0 - hdx) * (v1hx.T @ S1x @ v1hx) + (1.0 - hdx) * (v2hx.T @ S2x @ v2hx) - v2bx.T @ S2x @ v2bx
                    + v1tu.T @ S1u @ v1tu - (1.0 - hdu) * (v1hu.T @ S1u @ v1hu) + (1.0 - hdu) * (v2hu.T @ S2u @ v2hu) - v2bu.T @ S2u @ v2bu
                    + sym_p(M1x @ E1x + M2x @ E2x + M1u @ E1u + M2u @ E2u + Desc_c))

            for ax in [0.0, 1.0]:
                for au in [0.0, 1.0]:
                    Gc = G0 + ax * Gx1 + au * Gu1
                    Psi_v = (sym_p(Gc.T @ P0 @ Gcd) + Base
                             + ax * ((h_bar_x ** 2) * (exd.T @ Z1x @ exd) + h_bar_x * sym_p(I1tx.T @ S1x @ I1dx))
                             + (1.0 - ax) * h_bar_x * sym_p(I2tx.T @ S2x @ I2dx)
                             + au * ((h_bar_u ** 2) * (exd.T @ Z1u @ exd) + h_bar_u * sym_p(I1tu.T @ S1u @ I1du))
                             + (1.0 - au) * h_bar_u * sym_p(I2tu.T @ S2u @ I2du))
                    Mx_a = M1x if ax == 1.0 else M2x; Rkx_a = Rk1x if ax == 1.0 else Rk2x
                    Mu_a = M1u if au == 1.0 else M2u; Rku_a = Rk1u if au == 1.0 else Rk2u

                    if mode == "phase1":
                        lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                        LMI = cp.bmat([
                            [Psi_v + lam * MQM, Mx_a, Mu_a, L_reg.T],
                            [Mx_a.T, -Rkx_a, np.zeros((dbl, dbl)), np.zeros((dbl, p_r))],
                            [Mu_a.T, np.zeros((dbl, dbl)), -Rku_a, np.zeros((dbl, p_r))],
                            [L_reg, np.zeros((p_r, dbl)), np.zeros((p_r, dbl)), -lam * A_mat],
                        ])
                        constraints.append(LMI << s_slack * np.eye(LMI.shape[0]))
                    else:
                        lam = cp.Variable(pos=True)
                        nw = Bw.shape[1]; nz = Cz.shape[0]
                        Lz_xi = Cz @ G_t @ blk(ix0) + Czh @ G_t @ blk(ixhx) + Dzu @ Y_u @ blk(ixhu)
                        Bw_term = M_desc.T @ Bw
                        Top = cp.bmat([[Psi_v + lam * MQM, Bw_term], [Bw_term.T, -gamma_sq * np.eye(nw)]])
                        ec = [cp.vstack([Mx_a, np.zeros((nw, dbl))]), cp.vstack([Mu_a, np.zeros((nw, dbl))]),
                              cp.vstack([L_reg.T, np.zeros((nw, p_r))]), cp.vstack([Lz_xi.T, Dzw.T])]
                        ed = [-Rkx_a, -Rku_a, -lam * A_mat, -np.eye(nz)]
                        rows = [cp.hstack([Top] + ec)]
                        for ji, dm in enumerate(ed):
                            rows.append(cp.hstack([ec[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(ed)]))
                        LMI = cp.vstack(rows)
                        constraints.append(LMI << -eps_tol * np.eye(LMI.shape[0]))
                    lmi_exprs.append(LMI)

    if mode == "phase1":
        constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
        return cp.Problem(cp.Minimize(s_slack), constraints), lmi_exprs, pos_vars, G_t, Y_u, gamma_sq, s_slack
    obj = cp.Minimize(gamma_sq) if mode == "min_gamma" else cp.Minimize(0)
    return cp.Problem(obj, constraints), lmi_exprs, pos_vars, G_t, Y_u, gamma_sq, s_slack


def synthesize_dual_bezier_single_eps(n, m, h_bar_x, h_bar_u, data_ellipsoid,
                                      mu_x=0.30, mu_u=0.65, order=2, eps1=0.45,
                                      Bw=None, Cz=None, Czh=None, Dzu=None, Dzw=None,
                                      eps_tol=1e-6, compute_dual=False):
    kw = dict(n=n, m=m, h_bar_x=h_bar_x, h_bar_u=h_bar_u, data_ellipsoid=data_ellipsoid,
              mu_x=mu_x, mu_u=mu_u, order=order, eps1=eps1, Bw=Bw, Cz=Cz, Czh=Czh, Dzu=Dzu, Dzw=Dzw, eps_tol=eps_tol)
    prob, lmi_exprs, pos_vars, G_t, Y_u, gamma_sq, _ = _build_dual_bezier_problem(**kw, mode="min_gamma")
    nodv = count_scalar_vars(prob)
    direct_status, solver_used = None, None
    try:
        solver_used = solve_sdp(prob)
        direct_status = prob.status
        if direct_status == cp.OPTIMAL and all(v.value is not None for v in pos_vars):
            mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
            if mn < -1e-8 and mp > 1e-8:
                Ku = Y_u.value @ la.inv(G_t.value)
                return True, Ku, float(np.sqrt(gamma_sq.value)), nodv, {
                    "status": "optimal", "solver": solver_used, "eps1": eps1,
                    "max_lmi_eig": mn, "min_pd_eig": mp, "farkas_slack": None
                }
    except Exception as exc:
        direct_status = f"exception:{type(exc).__name__}"

    p1_prob, _, _, _, _, _, s_slack = _build_dual_bezier_problem(**kw, mode="phase1")
    p1_status, s_val = None, None
    try:
        solver_used = solve_sdp(p1_prob)
        p1_status = p1_prob.status
        if s_slack.value is not None:
            s_val = float(s_slack.value)
    except Exception as exc:
        p1_status = f"exception:{type(exc).__name__}"

    dual_cert, dual_pack = None, None
    if compute_dual and ((s_val is not None and s_val > 1e-6) or direct_status == cp.INFEASIBLE):
        try:
            dual_cert, dual_pack = extract_verified_conic_dual_certificate(p1_prob)
        except Exception as exc_d:
            dual_cert = {"dual_verified": False, "error": str(exc_d)}

    return False, None, None, nodv, {
        "status": "dual_certified_infeasible" if (dual_cert and dual_cert.get("dual_verified")) else (
            "certified_infeasible" if (s_val is not None and s_val > 1e-6) or direct_status == cp.INFEASIBLE else "unresolved"
        ),
        "solver": solver_used, "eps1": eps1, "direct_status": direct_status,
        "phase1_status": p1_status, "farkas_slack": s_val,
        "dual_certificate": dual_cert, "_dual_raw_pack": dual_pack,
        "_p1_prob": p1_prob if not compute_dual else None,
    }


def worker_b4_grid(args):
    label, ord_v, h_bar_x, hu, mu_x, mu_u, eps_grid, ellip, Bw, Cz, Czh, Dzu, Dzw = args
    best_ok, best_Ku, best_gam, best_nodv, best_cert = False, None, np.inf, 0, None
    farkas_by_eps = {}
    dual_by_eps = {}
    dual_raw_by_eps = {}
    infeas_p1_probs = {}
    for ep in eps_grid:
        ok, Ku, gam, nodv, cert = synthesize_dual_bezier_single_eps(
            2, 1, h_bar_x, hu, ellip, mu_x=mu_x, mu_u=mu_u, order=ord_v, eps1=ep,
            Bw=Bw, Cz=Cz, Czh=Czh, Dzu=Dzu, Dzw=Dzw, compute_dual=False
        )
        best_nodv = nodv
        farkas_by_eps[str(ep)] = cert.get("farkas_slack")
        p1_saved = cert.pop("_p1_prob", None)
        cert.pop("_dual_raw_pack", None)
        if ok and gam < best_gam:
            best_ok, best_Ku, best_gam, best_cert = True, Ku, gam, cert
        elif p1_saved is not None:
            infeas_p1_probs[str(ep)] = p1_saved
    if best_ok:
        best_cert["eps1_grid_tested"] = eps_grid
        return label, hu, True, best_gam, best_Ku, best_nodv, best_cert
    for ep_key, p1_saved in infeas_p1_probs.items():
        d_cert, d_pack = extract_verified_conic_dual_certificate(p1_saved)
        dual_by_eps[ep_key] = d_cert
        if d_pack is not None:
            dual_raw_by_eps[ep_key] = d_pack
    min_farkas = min([v for v in farkas_by_eps.values() if v is not None], default=None)
    all_dual_ok = bool(dual_by_eps) and all(d.get("dual_verified", False) for d in dual_by_eps.values())
    min_dual_lb = min([d.get("dual_lower_bound", 0.0) for d in dual_by_eps.values()], default=None)
    max_adj_res = max([d.get("adjoint_residual_inf", np.inf) for d in dual_by_eps.values()], default=None)
    return label, hu, False, None, None, best_nodv, {
        "status": "dual_certified_infeasible_all_eps1" if all_dual_ok else (
            "certified_infeasible_all_eps1" if (min_farkas is not None and min_farkas > 1e-6) else "infeasible_all_eps1"
        ),
        "eps1_grid_tested": eps_grid,
        "farkas_slacks_by_eps1": farkas_by_eps,
        "min_farkas_slack_across_grid": min_farkas,
        "dual_verified_all_eps1": all_dual_ok,
        "min_dual_lower_bound_across_grid": min_dual_lb,
        "max_adjoint_residual_inf_across_grid": max_adj_res,
        "dual_certificates_by_eps1": dual_by_eps,
        "_dual_raw_by_eps1": dual_raw_by_eps,
    }


if __name__ == "__main__":
    t0 = time.time()
    # Genuinely open-loop unstable dual-delay plant (both A_st and A_st + Ah_st have positive real eigenvalues!):
    A_st = np.array([[0.15, 1.0], [0.25, -1.1]])
    Ah_st = np.array([[-0.10, 0.15], [0.10, -0.35]])
    B_st = np.array([[0.2], [1.0]])
    eigs_A = np.sort(np.real(la.eigvals(A_st)))[::-1]
    eigs_Asum = np.sort(np.real(la.eigvals(A_st + Ah_st)))[::-1]
    print(f"Benchmark 4 Open-Loop Plant: eigs(A*)={np.round(eigs_A, 6)}, eigs(A* + Ah*)={np.round(eigs_Asum, 6)} (STRICTLY UNSTABLE!)", flush=True)

    rng = np.random.default_rng(2026)
    dt = 0.001
    hx_exp, hu_exp = 0.35, 0.15
    dx_s, du_s = int(round(hx_exp / dt)), int(round(hu_exp / dt))
    dmax = max(dx_s, du_s)
    M_win = 60
    win_s = 200  # delta_m = 0.20 s
    tot_s = dmax + M_win * win_s + 10
    x_tr = np.zeros((2, tot_s + 1))
    th_in = (np.arange(dmax + 1) - dmax) * dt
    x_tr[:, :dmax + 1] = np.vstack([0.5 * np.cos(2.0 * th_in), -0.5 * np.sin(2.5 * th_in)])
    u_hist = np.zeros((1, tot_s))
    dith = np.zeros(tot_s)
    for idx_blk in range(0, tot_s, 40):
        dith[idx_blk:idx_blk + 40] = rng.uniform(-5.0, 5.0)
    for s in range(dmax):
        u_hist[0, s] = dith[s]

    dp_bar = 0.005
    f_exc = np.zeros((2, tot_s + 1))
    for s in range(tot_s + 1):
        tk = (s - dmax) * dt
        f_exc[:, s] = np.array([1.5 * np.sin(2.3 * tk) + 1.2 * np.cos(7.1 * tk),
                                1.2 * np.cos(3.7 * tk) - 1.0 * np.sin(8.9 * tk)])
    for s in range(dmax, tot_s):
        tk = (s - dmax) * dt
        if (s - dmax) % 10 == 0:
            u_curr = -1.2 * x_tr[0, s] - 0.6 * x_tr[1, s] + dith[s] + 2.5 * np.sin(3.1 * tk)
        u_hist[0, s] = u_curr
        dp_s = (dp_bar / np.sqrt(2.0)) * np.array([np.sin(11.3 * tk), np.cos(13.7 * tk)])
        xd1 = A_st @ x_tr[:, s] + Ah_st @ x_tr[:, s - dx_s] + B_st @ u_hist[:, s - du_s] + f_exc[:, s] + dp_s
        xm = x_tr[:, s] + 0.5 * dt * xd1
        xh_m = 0.5 * (x_tr[:, s - dx_s] + x_tr[:, s + 1 - dx_s])
        f_m = 0.5 * (f_exc[:, s] + f_exc[:, s + 1])
        xd2 = A_st @ xm + Ah_st @ xh_m + B_st @ u_hist[:, s - du_s] + f_m + dp_s
        x_tr[:, s + 1] = x_tr[:, s] + dt * xd2

    eta_bar = 0.0005
    ang = rng.uniform(0, 2 * np.pi, size=tot_s + 1)
    rad = np.sqrt(rng.uniform(0, 1.0, size=tot_s + 1))
    x_meas = x_tr + eta_bar * np.vstack([rad * np.cos(ang), rad * np.sin(ang)])

    w_trap = np.ones(win_s + 1) * dt; w_trap[0] *= 0.5; w_trap[-1] *= 0.5
    Y1 = np.zeros((2, M_win)); W0 = np.zeros((5, M_win)); D0_true = np.zeros((2, M_win))
    Z_true_T = np.hstack([A_st, Ah_st, B_st])
    win_ranges = []
    for m_i in range(M_win):
        s0 = dmax + m_i * win_s; s1 = s0 + win_s
        win_ranges.append((s0, s1))
        Y1[:, m_i] = (x_meas[:, s1] - x_meas[:, s0]) - (f_exc[:, s0:s1 + 1] @ w_trap)
        ix = x_meas[:, s0:s1 + 1] @ w_trap
        ixh = x_meas[:, s0 - dx_s:s1 - dx_s + 1] @ w_trap
        iuh = np.sum(u_hist[:, s0 - du_s:s1 - du_s], axis=1) * dt
        W0[:, m_i] = np.concatenate([ix, ixh, iuh])
        D0_true[:, m_i] = Y1[:, m_i] - Z_true_T @ W0[:, m_i]

    # Rigorous non-oracle Peano-kernel quadrature & intersample state/derivative envelope bound (Remark 1(ii)):
    # Prior spectral-norm bounds: ||A*||_2 = 1.490 <= 2.0, ||Ah*||_2 = 0.382 <= 1.0 (kappa = 3.0), ||B*||_2 = 1.020 <= 1.2:
    kappa_A, kappa_Ah, kappa_B = 2.0, 1.0, 1.2
    t_all = (np.arange(tot_s + 1) - dmax) * dt
    f_dot = np.vstack([
        1.5 * 2.3 * np.cos(2.3 * t_all) - 1.2 * 7.1 * np.sin(7.1 * t_all),
        -1.2 * 3.7 * np.sin(3.7 * t_all) - 1.0 * 8.9 * np.cos(8.9 * t_all),
    ])
    f_ddot = np.vstack([
        -1.5 * (2.3 ** 2) * np.sin(2.3 * t_all) - 1.2 * (7.1 ** 2) * np.cos(7.1 * t_all),
        -1.2 * (3.7 ** 2) * np.cos(3.7 * t_all) + 1.0 * (8.9 ** 2) * np.sin(8.9 * t_all),
    ])
    f_lip = np.sqrt((1.5 * 2.3 + 1.2 * 7.1) ** 2 + (1.2 * 3.7 + 1.0 * 8.9) ** 2)
    fd_lip = np.sqrt((1.5 * 2.3**2 + 1.2 * 7.1**2) ** 2 + (1.2 * 3.7**2 + 1.0 * 8.9**2) ** 2)
    fdd_lip = np.sqrt((1.5 * 2.3**3 + 1.2 * 7.1**3) ** 2 + (1.2 * 3.7**3 + 1.0 * 8.9**3) ** 2)
    fn = np.linalg.norm(f_exc, axis=0); fdn = np.linalg.norm(f_dot, axis=0); fddn = np.linalg.norm(f_ddot, axis=0)
    f_cell_max = np.maximum(fn[:-1], fn[1:]) + 0.5 * dt * f_lip
    fdot_cell_max = np.maximum(fdn[:-1], fdn[1:]) + 0.5 * dt * fd_lip
    fddot_cell_max = np.maximum(fddn[:-1], fddn[1:]) + 0.5 * dt * fdd_lip

    # Initial history phi(theta) = [0.5*cos(2*theta), -0.5*sin(2.5*theta)]^T on [-0.35, 0]:
    x_init_max = np.full(dx_s, np.sqrt(0.5))
    xdot_init_max = np.full(dx_s, 0.5 * np.sqrt(4.0 + 6.25))
    xddot_init_max = np.full(dx_s, 0.5 * np.sqrt(16.0 + 39.0625))

    u_del_cells = np.zeros((1, tot_s))
    for s_i in range(tot_s):
        if s_i >= du_s:
            u_del_cells[:, s_i] = u_hist[:, s_i - du_s]
    dm_bounds, peano_meta = compute_rigorous_window_residual_bounds(
        x_meas, dt, win_ranges, kappa_A=kappa_A, kappa_Ah=kappa_Ah, kappa_B=kappa_B,
        eta_bar=eta_bar, dp_bar=dp_bar, delay_x_steps=dx_s,
        x_init_cell_max=x_init_max, xdot_init_cell_max=xdot_init_max, xddot_init_cell_max=xddot_init_max,
        u_del_cells=u_del_cells, f_cell_max=f_cell_max, fdot_cell_max=fdot_cell_max, fddot_cell_max=fddot_cell_max,
    )
    true_res = np.linalg.norm(D0_true, axis=0)
    assert np.all(true_res <= dm_bounds + 1e-12), f"Benchmark 4 containment failed: {true_res.max()} > {dm_bounds.max()}"
    d_win_rms = float(np.sqrt(np.mean(np.square(dm_bounds))))
    Zc_T, A_mat, Q_mat = build_matrix_ellipsoid(Y1, W0, float(np.sum(np.square(dm_bounds))) * np.eye(2))
    max_res = float(np.max(true_res))
    min_eig_A = float(np.min(la.eigvalsh(A_mat)))
    print(f"Max window residual = {max_res:.6f} <= d_win_rms = {d_win_rms:.6f} (max={dm_bounds.max():.6f}) | min_eig(A_mat) = {min_eig_A:.4f}", flush=True)

    Bw = np.array([[0.1], [0.1]])
    Cz = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    Czh = np.zeros((3, 2))
    Dzu = np.array([[0.0], [0.0], [0.1]])
    Dzw = np.zeros((3, 1))

    h_bar_x = 0.85
    mu_x, mu_u = 0.30, 0.65
    eps_grid = [0.20, 0.45, 0.80, 1.25]
    hu_grid = [0.40, 0.85, 1.28, 1.40, 1.52, 1.65, 1.80, 1.95]

    tasks = []
    for label, ord_v in [
        ("DualJensen_p0", 0),
        ("PropCor2_BL1_p1", 1),
        ("PropCor2_BL2_p2", 2),
    ]:
        for hu in hu_grid:
            tasks.append((label, ord_v, h_bar_x, hu, mu_x, mu_u, eps_grid, (Zc_T, A_mat, Q_mat), Bw, Cz, Czh, Dzu, Dzw))

    b4_res = {
        "plant_metadata": {
            "eigs_A": np.round(eigs_A, 6).tolist(),
            "eigs_A_plus_Ah": np.round(eigs_Asum, 6).tolist(),
            "open_loop_Ku0_stable": False,
            "M_win": M_win,
            "delta_m": 0.20,
            "eta_bar": eta_bar,
            "dp_bar": dp_bar,
            "kappa_A": kappa_A,
            "kappa_Ah": kappa_Ah,
            "kappa_B": kappa_B,
            "d_win_rms": round(d_win_rms, 6),
            "d_win_max": round(float(dm_bounds.max()), 6),
            "peano_quadrature_metadata": peano_meta,
            "max_true_residual": round(max_res, 6),
            "min_eig_A": round(min_eig_A, 4),
            "eps1_grid": eps_grid,
        },
        "DualJensen_p0": {},
        "PropCor2_BL1_p1": {},
        "PropCor2_BL2_p2": {},
    }

    dual_archive = {}
    for t in tasks:
        label, hu, ok, gam, Ku, nodv, cert = worker_b4_grid(t)
        raw_duals = cert.pop("_dual_raw_by_eps1", None)
        if raw_duals:
            for ep_s, pk in raw_duals.items():
                for k_arr, v_arr in pk.items():
                    dual_archive[f"b4_{label}_{hu:.2f}s_eps{ep_s}_{k_arr}"] = v_arr
        b4_res[label][f"{hu:.2f}"] = {
            "feasible": ok,
            "gamma_opt": round(gam, 4) if gam is not None else None,
            "K_u": np.round(Ku, 4).tolist() if ok else None,
            "nodv": nodv,
            "certificate": cert,
        }
        print(f"  [{label:16s}] hu={hu:.2f}s -> feas={str(ok):5s}, gamma={f'{gam:.4f}' if gam else 'INFEAS':>7s}, NoDV={nodv:4d}, status={cert['status']}", flush=True)

    if dual_archive:
        dual_npz_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dual_infeasibility_certificates.npz")
        if os.path.exists(dual_npz_path):
            prev_npz = dict(np.load(dual_npz_path, allow_pickle=False))
            prev_npz.update(dual_archive)
            np.savez_compressed(dual_npz_path, **prev_npz)
        else:
            np.savez_compressed(dual_npz_path, **dual_archive)

    def sim_empirical_gain(K_mat, test_hu):
        steps_sim = 20000
        x_z = np.zeros((2, steps_sim + 1))
        z_en, w_en = 0.0, 0.0
        for k in range(steps_sim):
            tk = k * dt
            hx_k = 0.5 * h_bar_x * (1.0 + np.sin(0.35 * tk))
            hu_k = 0.5 * test_hu * (1.0 + np.cos(0.75 * tk))
            xh_k = x_z[:, max(0, int(round((tk - hx_k) / dt)))] if tk >= hx_k else np.zeros(2)
            xu_k = x_z[:, max(0, int(round((tk - hu_k) / dt)))] if tk >= hu_k else np.zeros(2)
            uk = K_mat @ xu_k
            wk = np.array([1.0]) if (0.5 <= tk <= 2.5) else np.zeros(1)
            zk = Cz @ x_z[:, k] + Dzu @ uk
            z_en += float(zk @ zk) * dt
            w_en += float(wk @ wk) * dt
            xd1 = A_st @ x_z[:, k] + Ah_st @ xh_k + B_st @ uk + Bw @ wk
            xm = x_z[:, k] + 0.5 * dt * xd1
            xd2 = A_st @ xm + Ah_st @ xh_k + B_st @ uk + Bw @ wk
            x_z[:, k + 1] = x_z[:, k] + dt * xd2
        return float(np.sqrt(z_en / w_en)), float(np.linalg.norm(x_z[:, -1]))

    K_152 = np.array(b4_res["PropCor2_BL2_p2"]["1.52"]["K_u"])
    K_165 = np.array(b4_res["PropCor2_BL2_p2"]["1.65"]["K_u"])
    emp_152, end_152 = sim_empirical_gain(K_152, 1.52)
    emp_165, end_165 = sim_empirical_gain(K_165, 1.65)
    _, end_ku0 = sim_empirical_gain(np.zeros((1, 2)), 1.52)

    b4_res["sim_verification"] = {
        "h_bar_x": h_bar_x,
        "mu_x": mu_x,
        "mu_u": mu_u,
        "open_loop_Ku0_norm_at_20s": round(end_ku0, 2),
        "hu_1.52": {
            "certified_gamma_BL2": b4_res["PropCor2_BL2_p2"]["1.52"]["gamma_opt"],
            "certified_gamma_Jensen": b4_res["DualJensen_p0"]["1.52"]["gamma_opt"],
            "empirical_L2_gain_BL2": round(emp_152, 4),
            "state_norm_at_20s": round(end_152, 6),
            "K_u": K_152.tolist(),
        },
        "hu_1.65": {
            "certified_gamma_BL2": b4_res["PropCor2_BL2_p2"]["1.65"]["gamma_opt"],
            "empirical_L2_gain_BL2": round(emp_165, 4),
            "state_norm_at_20s": round(end_165, 6),
            "K_u": K_165.tolist(),
        },
    }
    print(f"Empirical L2 gains: BL2(hu=1.52s)={emp_152:.4f} (cert {b4_res['PropCor2_BL2_p2']['1.52']['gamma_opt']}) | BL2(hu=1.65s)={emp_165:.4f} (cert {b4_res['PropCor2_BL2_p2']['1.65']['gamma_opt']}) | Open-loop ||x(20)||={end_ku0:.1f} (done in {time.time()-t0:.1f}s)", flush=True)

    out_b4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark4_dual_delay.json")
    with open(out_b4, "w") as f:
        json.dump(b4_res, f, indent=2)
