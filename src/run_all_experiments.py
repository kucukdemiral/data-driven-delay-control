import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import time
import numpy as np
import scipy.linalg as la
import cvxpy as cp


# ============================================================================
# CORE UTILITIES: MATRIX ELLIPSOID, EIGENVALUE MARGINS & MOSEK SOLVER
# ============================================================================

def build_matrix_ellipsoid(Y1, W0, Delta_bound_mat):
    A_mat = W0 @ W0.T
    B_mat = -W0 @ Y1.T
    C_mat = Y1 @ Y1.T - Delta_bound_mat
    A_inv = la.inv(A_mat)
    Zc = -A_inv @ B_mat
    Zc_T = Zc.T
    Q_mat = B_mat.T @ A_inv @ B_mat - C_mat
    Q_mat = 0.5 * (Q_mat + Q_mat.T)
    return Zc_T, A_mat, Q_mat


def compute_rigorous_window_residual_bounds(
    x_meas, dt_sub, win_ranges, kappa_A, kappa_Ah=0.0, kappa_B=0.0,
    eta_bar=0.0, dp_bar=0.0, delay_x_steps=0,
    x_init_cell_max=None, xdot_init_cell_max=None, xddot_init_cell_max=None,
    u_del_cells=None, f_cell_max=None, fdot_cell_max=None, fddot_cell_max=None,
    mu_exp=0.0,
):
    """
    Rigorous non-oracle continuous-time intersample state/derivative envelope and
    Peano-kernel trapezoidal quadrature residual bound (Remark 1(ii)).

    Uses ONLY:
      - noisy state samples x_meas[:, j] at sub-grid step dt_sub (with 0.5 * kappa_A * dt_sub < 1),
      - prior operator-norm upper bounds ||A*||_2 <= kappa_A, ||Ah*||_2 <= kappa_Ah, ||B*||_2 <= kappa_B,
      - initial-history bounds on [-h_exp, 0], sensor noise bound eta_bar, process disturbance bound dp_bar,
      - known delayed input u_del_cells[:, j] (piecewise-constant on sub-cells) and known excitation bounds
        sup ||f_exc||_2, sup ||f_exc'||_2, sup ||f_exc''||_2 on each sub-cell [t_j, t_{j+1}].
    Returns (d_m_bounds, meta_dict) where sum_{m=1}^M d_m d_m^T <= (sum_m d_m_bounds[m]^2) I_n.
    """
    n_cells_total = x_meas.shape[1] - 1
    denom = 1.0 - 0.5 * kappa_A * dt_sub
    if denom <= 0.0:
        raise ValueError(f"Sub-grid step dt_sub={dt_sub} violates 0.5 * kappa_A * dt_sub < 1.")

    X_cell = np.zeros(n_cells_total)
    L_cell = np.zeros(n_cells_total)
    q_x_cell = np.zeros(n_cells_total)

    # Causal forward pass from initial history [0, delay_x_steps) into [delay_x_steps, n_cells_total):
    for j in range(n_cells_total):
        if j < delay_x_steps and x_init_cell_max is not None and xdot_init_cell_max is not None:
            X_cell[j] = float(x_init_cell_max[j])
            L_cell[j] = float(xdot_init_cell_max[j])
            if xddot_init_cell_max is not None:
                q_x_cell[j] = ((dt_sub ** 3) / 12.0) * float(xddot_init_cell_max[j])
            else:
                q_x_cell[j] = ((dt_sub ** 2) / 4.0) * L_cell[j]
            continue

        x_end_max = max(float(la.norm(x_meas[:, j])), float(la.norm(x_meas[:, j + 1]))) + eta_bar
        Xh_j = X_cell[j - delay_x_steps] if (kappa_Ah > 0.0 and j >= delay_x_steps) else 0.0
        Lh_j = L_cell[j - delay_x_steps] if (kappa_Ah > 0.0 and j >= delay_x_steps) else 0.0
        uj = float(la.norm(u_del_cells[:, j])) if (kappa_B > 0.0 and u_del_cells is not None) else 0.0
        fj = float(f_cell_max[j]) if f_cell_max is not None else 0.0
        fdj = float(fdot_cell_max[j]) if fdot_cell_max is not None else 0.0

        X_j = (x_end_max + 0.5 * dt_sub * (kappa_Ah * Xh_j + kappa_B * uj + fj + dp_bar)) / denom
        L_j = kappa_A * X_j + kappa_Ah * Xh_j + kappa_B * uj + fj + dp_bar
        X_cell[j] = X_j
        L_cell[j] = L_j
        # Exact Peano-kernel K_2(s) integration-by-parts bound on [t_j, t_{j+1}] (piecewise-constant u_h integrates to 0 against s - t_{j+1/2}):
        smooth_curv = kappa_A * L_j + kappa_Ah * (1.0 + mu_exp) * Lh_j + fdj
        q_x_cell[j] = ((dt_sub ** 3) / 12.0) * smooth_curv + ((dt_sub ** 2) / 4.0) * dp_bar

    # If initial history had analytic second-derivative bound (stored in x_init_curv if smooth):
    d_m_bounds = np.zeros(len(win_ranges))
    e_quad_bounds = np.zeros(len(win_ranges))
    for m_idx, (s0, s1) in enumerate(win_ranges):
        delta_m = (s1 - s0) * dt_sub
        eq_x = float(np.sum(q_x_cell[s0:s1]))
        eq_xh = float(np.sum(q_x_cell[s0 - delay_x_steps:s1 - delay_x_steps])) if kappa_Ah > 0.0 else 0.0
        eq_f = float(np.sum(fddot_cell_max[s0:s1])) * ((dt_sub ** 3) / 12.0) if fddot_cell_max is not None else 0.0
        eq_tot = kappa_A * eq_x + kappa_Ah * eq_xh + eq_f
        e_quad_bounds[m_idx] = eq_tot
        d_m_bounds[m_idx] = (2.0 + (kappa_A + kappa_Ah) * delta_m) * eta_bar + delta_m * dp_bar + eq_tot

    meta = {
        "dt_sub": dt_sub,
        "max_intersample_state_env": round(float(np.max(X_cell)), 6),
        "max_intersample_deriv_env": round(float(np.max(L_cell)), 6),
        "max_e_quad_bound": round(float(np.max(e_quad_bounds)), 6),
        "rms_d_m_bound": round(float(np.sqrt(np.mean(np.square(d_m_bounds)))), 6),
        "max_d_m_bound": round(float(np.max(d_m_bounds)), 6),
    }
    return d_m_bounds, meta


def _svec_to_symm(vec_seg, d):
    """Unpacks CLARABEL/SCS sqrt(2)-scaled upper-triangular vector into a d x d symmetric matrix."""
    M = np.zeros((d, d))
    idx = 0
    inv_rt2 = 1.0 / np.sqrt(2.0)
    for col in range(d):
        for row in range(col + 1):
            val = vec_seg[idx]
            idx += 1
            if row == col:
                M[row, col] = val
            else:
                M[row, col] = val * inv_rt2
                M[col, row] = val * inv_rt2
    return M


def _symm_to_svec(M):
    """Packs a d x d symmetric matrix into CLARABEL/SCS sqrt(2)-scaled upper-triangular svec."""
    d = M.shape[0]
    out = np.zeros(d * (d + 1) // 2)
    idx = 0
    rt2 = np.sqrt(2.0)
    for col in range(d):
        for row in range(col + 1):
            out[idx] = M[row, col] if row == col else M[row, col] * rt2
            idx += 1
    return out


def extract_verified_conic_dual_certificate(prob, tol=1e-9):
    """
    Extracts and independently verifies a conic dual certificate for Phase-I SDP:
        Primal: min c^T x  s.t.  A x + s = b,  s in K = {0}^{d0} x R_+^{d+} x prod_i S_+^{n_i}
        Dual:   max -b^T z s.t.  A^T z + c = 0, z in K* = R^{d0} x R_+^{d+} x prod_i S_+^{n_i}
    Solves the canonical n_vars-dimensional conic problem directly in MOSEK (keeping the
    small primal Schur dimension n_vars), projects the inequality/PSD blocks onto R_+^{d+} x prod S_+^{n_i}
    with exact IEEE-754 nonnegativity (>= 0.0), solves the unconstrained free dual block z0 in {0}* = R^{d0}
    by exact linear least squares on A_0^T z0 = -(A_cone^T z_cone + c), and verifies -b^T z_proj > 0
    and ||A^T z_proj + c||_inf.
    """
    import scipy.sparse as sp

    pdata, _, _ = prob.get_problem_data(cp.CLARABEL)
    c_vec = np.asarray(pdata["c"], dtype=float)
    b_vec = np.asarray(pdata["b"], dtype=float)
    A_mat = pdata["A"].tocsc()
    dims = pdata["dims"]

    d0 = int(dims.zero)
    dp = int(dims.nonneg)
    psd_dims = [int(d) for d in dims.psd]
    n_vars = int(A_mat.shape[1])

    x_var = cp.Variable(n_vars)
    r_expr = b_vec - A_mat @ x_var
    cons = []
    con_zero = None
    con_pos = None
    if d0 > 0:
        con_zero = (r_expr[:d0] == 0)
        cons.append(con_zero)
    if dp > 0:
        con_pos = (r_expr[d0:d0 + dp] >= 0)
        cons.append(con_pos)

    psd_cons = []
    offset = d0 + dp
    inv_rt2 = 1.0 / np.sqrt(2.0)
    for d in psd_dims:
        sz = d * (d + 1) // 2
        rows_i, cols_i = np.triu_indices(d)
        order_cm = np.lexsort((rows_i, cols_i))
        r_cm, c_cm = rows_i[order_cm], cols_i[order_cm]
        diag_mask = (r_cm == c_cm)
        off_mask = ~diag_mask
        k_idx = np.arange(sz)
        row_ids = np.concatenate([
            r_cm[diag_mask] * d + r_cm[diag_mask],
            c_cm[off_mask] * d + r_cm[off_mask],
            r_cm[off_mask] * d + c_cm[off_mask],
        ])
        col_ids = np.concatenate([k_idx[diag_mask], k_idx[off_mask], k_idx[off_mask]])
        vals = np.concatenate([
            np.ones(int(np.sum(diag_mask))),
            np.full(int(np.sum(off_mask)), inv_rt2),
            np.full(int(np.sum(off_mask)), inv_rt2),
        ])
        M_smat = sp.csc_matrix((vals, (row_ids, col_ids)), shape=(d * d, sz))
        S_expr = cp.reshape(M_smat @ r_expr[offset:offset + sz], (d, d), order="F")
        c_psd = (S_expr >> 0)
        cons.append(c_psd)
        psd_cons.append((d, sz, c_psd))
        offset += sz

    canon_prob = cp.Problem(cp.Minimize(c_vec @ x_var), cons)
    try:
        solve_sdp(canon_prob, tol=tol)
    except Exception:
        solve_sdp(canon_prob, tol=1e-8)

    z_chunks = []
    if d0 > 0:
        z0_val = np.asarray(con_zero.dual_value, dtype=float).ravel()
        z_chunks.append(z0_val)
    if dp > 0:
        zp_val = np.asarray(con_pos.dual_value, dtype=float).ravel()
        z_chunks.append(zp_val)
    for d, sz, c_psd in psd_cons:
        Z_mat = np.asarray(c_psd.dual_value, dtype=float)
        Z_sym = 0.5 * (Z_mat + Z_mat.T)
        z_chunks.append(_symm_to_svec(Z_sym))

    z_raw = np.concatenate(z_chunks) if len(z_chunks) > 1 else z_chunks[0]
    z_proj = z_raw.copy()

    raw_min_cone = np.inf
    if dp > 0:
        raw_min_cone = min(raw_min_cone, float(np.min(z_raw[d0:d0 + dp])))
        z_proj[d0:d0 + dp] = np.maximum(z_proj[d0:d0 + dp], 0.0)

    offset = d0 + dp
    for d in psd_dims:
        sz = d * (d + 1) // 2
        Z_blk = _svec_to_symm(z_raw[offset:offset + sz], d)
        ev, U = la.eigh(0.5 * (Z_blk + Z_blk.T))
        raw_min_cone = min(raw_min_cone, float(np.min(ev)))
        Z_psd = U @ np.diag(np.maximum(ev, 0.0)) @ U.T
        z_proj[offset:offset + sz] = _symm_to_svec(0.5 * (Z_psd + Z_psd.T))
        offset += sz

    # Exact optimal free dual block z0 in {0}* = R^{d0} after projecting z_cone onto K_cone*:
    if d0 > 0:
        A0_T = A_mat[:d0, :].T.toarray()
        rhs_0 = -(A_mat[d0:, :].T @ z_proj[d0:] + c_vec)
        z0_opt, _, _, _ = la.lstsq(A0_T, rhs_0)
        z_proj[:d0] = z0_opt

    dual_lb = float(-b_vec @ z_proj)
    adj_res_vec = A_mat.T @ z_proj + c_vec
    adj_inf = float(np.max(np.abs(adj_res_vec)))
    adj_l2 = float(la.norm(adj_res_vec))
    primal_val = float(prob.value) if prob.value is not None else None

    summary = {
        "dual_verified": bool((dual_lb > 1e-7) and (adj_inf < 1e-5)),
        "dual_lower_bound": dual_lb,
        "primal_phase1_obj": primal_val,
        "adjoint_residual_inf": adj_inf,
        "adjoint_residual_l2": adj_l2,
        "raw_min_dual_cone_eig": raw_min_cone,
        "projected_min_dual_cone_eig": 0.0,
        "num_vars": int(A_mat.shape[1]),
        "num_conic_rows": int(A_mat.shape[0]),
        "cone_dims": {"zero": d0, "nonneg": dp, "psd": psd_dims},
    }
    raw_pack = {
        "z_proj": z_proj,
        "c": c_vec,
        "b": b_vec,
        "cone_zero": np.array(d0, dtype=int),
        "cone_nonneg": np.array(dp, dtype=int),
        "cone_psd": np.array(psd_dims, dtype=int),
    }
    return summary, raw_pack


def map_AB_ellipsoid_to_ABK(Zc_T_AB, A_mat_AB, Q_mat_AB, K):
    """Maps [A, B] in C_AB to closed-loop [A, B*K] for sampled-data / input-delay analysis."""
    n = Zc_T_AB.shape[0]
    m = K.shape[0]
    Ac = Zc_T_AB[:, :n]
    Bc = Zc_T_AB[:, n:]
    Zc_T_cl = np.hstack([Ac, Bc @ K])
    S_K = np.block([[np.eye(n), np.zeros((n, n))],
                    [np.zeros((m, n)), K]])
    A_inv_AB = la.inv(A_mat_AB)
    A_inv_cl = 0.5 * (S_K.T @ A_inv_AB @ S_K + (S_K.T @ A_inv_AB @ S_K).T)
    return Zc_T_cl, A_inv_cl, Q_mat_AB


def compute_eigenvalue_margins(mats_neg, mats_pos):
    max_neg = -np.inf
    for M in mats_neg:
        if M is None:
            continue
        ev = la.eigvalsh(0.5 * (M + M.T))
        max_neg = max(max_neg, float(np.max(ev)))
    min_pos = np.inf
    for M in mats_pos:
        if M is None:
            continue
        ev = la.eigvalsh(0.5 * (M + M.T))
        min_pos = min(min_pos, float(np.min(ev)))
    return max_neg, min_pos


def verify_strict_definite(mats_neg, mats_pos, tol=1e-8):
    max_neg, min_pos = compute_eigenvalue_margins(mats_neg, mats_pos)
    return (max_neg < -tol) and (min_pos > tol)


def count_scalar_vars(prob):
    return sum(
        (v.shape[0] * (v.shape[0] + 1)) // 2 if (v.is_symmetric() and len(v.shape) == 2) else v.size
        for v in prob.variables()
    )


_HAS_MOSEK = None


def has_active_mosek():
    global _HAS_MOSEK
    if _HAS_MOSEK is not None:
        return _HAS_MOSEK
    if "MOSEK" not in cp.installed_solvers():
        _HAS_MOSEK = False
        return False
    try:
        x = cp.Variable()
        p = cp.Problem(cp.Minimize(x), [x >= 1.0])
        p.solve(solver=cp.MOSEK, mosek_params={"MSK_IPAR_NUM_THREADS": 1})
        _HAS_MOSEK = (p.status == cp.OPTIMAL)
    except Exception:
        _HAS_MOSEK = False
    return _HAS_MOSEK


def solve_sdp(prob, max_iter=350, tol=1e-8):
    if has_active_mosek():
        mtol = min(tol, 1e-8)
        prob.solve(
            solver=cp.MOSEK,
            mosek_params={
                "MSK_IPAR_NUM_THREADS": 1,
                "MSK_DPAR_INTPNT_CO_TOL_PFEAS": mtol,
                "MSK_DPAR_INTPNT_CO_TOL_DFEAS": mtol,
                "MSK_DPAR_INTPNT_CO_TOL_REL_GAP": mtol,
            },
        )
        return "MOSEK"
    prob.solve(
        solver=cp.CLARABEL,
        max_iter=max_iter,
        max_threads=1,
        chordal_decomposition_enable=False,
        tol_gap_abs=tol,
        tol_gap_rel=tol,
        tol_feas=tol,
    )
    return "CLARABEL"


# ============================================================================
# THEOREM 1: UNPARTITIONED FINITE-INTERVAL GKYP & BEZIER-LEGENDRE STABILITY
# ============================================================================

def solve_gkyp_stability(n, h_bar, mu=None, order=2, mode="gkyp",
                         model_mats=None, data_ellipsoid_inv=None,
                         eps_tol=1e-6, return_nodv=False, return_cert=False,
                         verify_pointwise=False, phase1_mode=False):
    """
    Theorem 1: Unpartitioned (N=1) Finite-Interval GKYP & Bezier-Legendre
    Data-Driven / Model-Based Robust Stability Analysis for Class D_1(h_bar, mu)
    and rate-unbounded D_1(h_bar, inf) (mu=None).
      - order in {0, 1, 2, 3}
      - mode in {"gkyp", "bernstein"}
    """
    use_rate = (mu is not None)
    use_Z1 = use_rate and (mu < 1.0) and (order >= 1)
    is_dd = (data_ellipsoid_inv is not None)
    dbl = (order + 1) * n

    cur = 0
    if is_dd:
        ixd = cur; cur += 1
    ix0 = cur; cur += 1
    ixh = cur; cur += 1
    ixb = cur; cur += 1
    if order >= 1:
        ixdb = cur; cur += 1
    iom1 = [cur + r for r in range(order)]; cur += order
    iom2 = [cur + r for r in range(order)]; cur += order
    if not use_rate:
        iOm = [cur + r for r in range(order)]; cur += order
    dim_xi = cur * n

    def blk(b):
        M = np.zeros((n, dim_xi))
        M[:, b * n:(b + 1) * n] = np.eye(n)
        return M

    def sym_p(X):
        return X + X.T

    def bl_vec(xb, xa, oms):
        rows = [xb - xa]
        if order >= 1:
            rows.append(xb + xa - 2.0 * oms[0])
        if order >= 2:
            rows.append(xb - xa - 6.0 * oms[1])
        if order >= 3:
            rows.append(xb + xa - 2.0 * oms[0] - 10.0 * oms[2])
        return np.vstack(rows)

    def diag_R(Q):
        if order == 0:
            return Q
        blocks = [(2 * r + 1) * Q for r in range(order + 1)]
        return cp.bmat([[blocks[i] if i == j else np.zeros((n, n)) for j in range(len(blocks))]
                        for i in range(len(blocks))])

    if not is_dd:
        Ac, Ahc = model_mats
        G_xdot = Ac @ blk(ix0) + Ahc @ blk(ixh)
    else:
        Zc_T, A_inv, Q_mat = data_ellipsoid_inv
        Ac, Ahc = Zc_T[:, :n], Zc_T[:, n:2 * n]
        ev, Uq = la.eigh(0.5 * (Q_mat + Q_mat.T))
        Q_half = Uq @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ Uq.T
        G_xdot = blk(ixd)
        G_z = np.vstack([blk(ix0), blk(ixh)])
        Eq_nom = -blk(ixd) + Ac @ blk(ix0) + Ahc @ blk(ixh)

    if order == 0:
        # Standard unpartitioned Jensen baseline (P on x(t), R0, T0, U0)
        P0 = cp.Variable((n, n), symmetric=True)
        R0 = cp.Variable((n, n), symmetric=True)
        T0 = cp.Variable((n, n), symmetric=True)
        pos_vars = [P0, R0, T0]
        if use_rate:
            U0 = cp.Variable((n, n), symmetric=True)
            pos_vars.append(U0)
        s_slack = cp.Variable() if phase1_mode else None
        constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if phase1_mode
                       else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])
        E1 = blk(ix0) - blk(ixh)
        E2 = blk(ixh) - blk(ixb)
        hd_list = [-mu, mu] if use_rate else [0.0]
        lmi_exprs, lam_vars = [], []
        for hd in hd_list:
            M1 = cp.Variable((dim_xi, n))
            M2 = cp.Variable((dim_xi, n))
            Base = (sym_p(blk(ix0).T @ P0 @ G_xdot) + (h_bar ** 2) * (G_xdot.T @ R0 @ G_xdot)
                    + blk(ix0).T @ T0 @ blk(ix0) - blk(ixb).T @ T0 @ blk(ixb)
                    + (blk(ix0).T @ U0 @ blk(ix0) - (1.0 - hd) * (blk(ixh).T @ U0 @ blk(ixh)) if use_rate else 0)
                    + sym_p(M1 @ E1 + M2 @ E2))
            for M_act in [M2, M1]:
                mcs = [M_act]
                rds = [-R0]
                if is_dd:
                    if phase1_mode:
                        lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                    else:
                        lam = cp.Variable(pos=True)
                    Nf = cp.Variable((dim_xi, n))
                    Pc_dd = Base + lam * (G_z.T @ A_inv @ G_z) + sym_p(Nf @ Eq_nom)
                    mcs.append(Nf @ Q_half); rds.append(-lam * np.eye(n))
                else:
                    Pc_dd = Base
                rows = [cp.hstack([Pc_dd] + mcs)]
                for ji, dm in enumerate(rds):
                    rows.append(cp.hstack([mcs[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(rds)]))
                LMI = cp.vstack(rows)
                constraints.append(LMI << (s_slack if phase1_mode else -eps_tol) * np.eye(LMI.shape[0]))
                lmi_exprs.append(LMI)
        if phase1_mode:
            constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
            prob = cp.Problem(cp.Minimize(s_slack), constraints)
            try:
                solve_sdp(prob)
                val = float(s_slack.value) if s_slack.value is not None else None
                if return_cert and val is not None and val > 0:
                    dsum, dpack = extract_verified_conic_dual_certificate(prob)
                    return prob.status, val, dsum, dpack
                return prob.status, val
            except Exception as exc:
                return (f"exception:{type(exc).__name__}", None, None, None) if return_cert else (f"exception:{type(exc).__name__}", None)
        prob = cp.Problem(cp.Minimize(0), constraints)
        nodv = count_scalar_vars(prob)
        try:
            solve_sdp(prob)
            if prob.status == cp.OPTIMAL and all(v.value is not None for v in pos_vars):
                mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
                ok = (mn < -1e-8) and (mp > 1e-8)
                if return_cert:
                    return ok, nodv, {"status": prob.status, "max_lmi_eig": mn, "min_pd_eig": mp}
                return (ok, nodv) if return_nodv else ok
        except Exception as exc:
            if return_cert:
                return False, nodv, {"status": f"exception:{type(exc).__name__}", "max_lmi_eig": None, "min_pd_eig": None}
        return (False, nodv, {"status": prob.status}) if return_cert else ((False, nodv) if return_nodv else False)

    # Order p >= 1: Full GKYP / Bezier-Legendre Functional
    n_chi = (2 + 2 * order) if use_rate else (2 + order)
    dim_chi = n_chi * n
    P0 = cp.Variable((dim_chi, dim_chi), symmetric=True)
    R0 = cp.Variable((n, n), symmetric=True)
    S0 = cp.Variable((2 * n, 2 * n), symmetric=True)
    pos_vars = [P0, R0, S0]
    if use_rate:
        P1 = cp.Variable((dim_chi, dim_chi), symmetric=True)
        S1 = cp.Variable((2 * n, 2 * n), symmetric=True)
        S2 = cp.Variable((2 * n, 2 * n), symmetric=True)
        pos_vars += [P0 + P1, S1, S2]
    if use_Z1:
        Z1 = cp.Variable((n, n), symmetric=True)
        pos_vars.append(Z1)

    s_slack = cp.Variable() if phase1_mode else None
    constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if phase1_mode
                   else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])

    E1 = bl_vec(blk(ix0), blk(ixh), [blk(iom1[r]) for r in range(order)])
    E2 = bl_vec(blk(ixh), blk(ixb), [blk(iom2[r]) for r in range(order)])
    v0 = np.vstack([blk(ix0), G_xdot])
    vb = np.vstack([blk(ixb), blk(ixdb)])
    lmi_exprs, lam_vars = [], []

    if not use_rate:
        # Rate-unbounded D_1(h_bar, inf) with exact quadratic Legendre subdivision identities
        G_chi = np.vstack([blk(ix0), blk(ixb)] + [blk(iOm[r]) for r in range(order)])
        Gcd_l = [G_xdot, blk(ixdb)]
        if order >= 1:
            Gcd_l.append((1.0 / h_bar) * (blk(ix0) - blk(ixb)))
        if order >= 2:
            Gcd_l.append((1.0 / h_bar) * (blk(ix0) + blk(ixb) - 2.0 * blk(iOm[0])))
        if order >= 3:
            Gcd_l.append((1.0 / h_bar) * (blk(ix0) - blk(ixb) - 6.0 * blk(iOm[1])))
        Gcd = np.vstack(Gcd_l)

        Rk = diag_R(R0)
        M1 = cp.Variable((dim_xi, dbl))
        M2 = cp.Variable((dim_xi, dbl))
        Wm1 = cp.Variable((dim_xi, dim_xi), symmetric=True)
        Wm2 = cp.Variable((dim_xi, dim_xi), symmetric=True)
        c_w1 = cp.bmat([[Wm1, M1], [M1.T, Rk]])
        c_w2 = cp.bmat([[Wm2, M2], [M2.T, Rk]])
        if phase1_mode:
            constraints += [-c_w1 << s_slack * np.eye(c_w1.shape[0]), -c_w2 << s_slack * np.eye(c_w2.shape[0])]
        else:
            constraints += [c_w1 >> 0, c_w2 >> 0]

        H0 = cp.Variable((dim_xi, n))
        g0_0 = blk(iOm[0]) - blk(iom2[0])
        g0_1 = blk(iom2[0]) - blk(iom1[0])
        Phi0 = (sym_p(G_chi.T @ P0 @ Gcd) + (h_bar ** 2) * (G_xdot.T @ R0 @ G_xdot)
                + v0.T @ S0 @ v0 - vb.T @ S0 @ vb + sym_p(M1 @ E1 + M2 @ E2) + sym_p(H0 @ g0_0) + Wm2)
        Phi1 = sym_p(H0 @ g0_1) + Wm1 - Wm2
        Phi2 = np.zeros((dim_xi, dim_xi))
        if order >= 2:
            H1 = cp.Variable((dim_xi, n))
            g1_0 = blk(iOm[1]) - blk(iom2[1])
            g1_1 = 2.0 * blk(iom2[1]) - blk(iom1[0]) + blk(iom2[0])
            g1_2 = -blk(iom1[1]) - blk(iom2[1]) + blk(iom1[0]) - blk(iom2[0])
            Phi0 = Phi0 + sym_p(H1 @ g1_0)
            Phi1 = Phi1 + sym_p(H1 @ g1_1)
            Phi2 = Phi2 + sym_p(H1 @ g1_2)

        Wk = cp.Variable((dim_xi, dim_xi))
        constraints.append(-(Wk + Wk.T) << s_slack * np.eye(dim_xi) if phase1_mode else Wk + Wk.T >> 0)
        if not is_dd:
            LMI = cp.bmat([[Phi0, 0.5 * Phi1 + Wk], [0.5 * Phi1 + Wk.T, Phi2 - (Wk + Wk.T)]])
        else:
            if phase1_mode:
                lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
            else:
                lam = cp.Variable(pos=True)
            Nf = cp.Variable((2 * dim_xi, n))
            Core = cp.bmat([[Phi0 + lam * (G_z.T @ A_inv @ G_z), 0.5 * Phi1 + Wk],
                            [0.5 * Phi1 + Wk.T, Phi2 - (Wk + Wk.T)]]) + sym_p(Nf @ np.hstack([Eq_nom, np.zeros((n, dim_xi))]))
            LMI = cp.bmat([[Core, Nf @ Q_half], [(Nf @ Q_half).T, -lam * np.eye(n)]])
        constraints.append(LMI << (s_slack if phase1_mode else -eps_tol) * np.eye(LMI.shape[0]))
        lmi_exprs.append(LMI)
    else:
        G0 = np.vstack([blk(ix0), blk(ixb)] + [np.zeros((n, dim_xi))] * order + [blk(iom2[r]) for r in range(order)])
        G1 = np.vstack([np.zeros((2 * n, dim_xi))] + [blk(iom1[r]) for r in range(order)] + [-blk(iom2[r]) for r in range(order)])
        for hd in [-mu, mu]:
            Rk1 = diag_R(R0 + (1.0 - hd) * Z1 if use_Z1 else R0)
            Rk2 = diag_R(R0)
            M1 = cp.Variable((dim_xi, dbl))
            M2 = cp.Variable((dim_xi, dbl))

            Gcd_l = [G_xdot, blk(ixdb)]
            if order >= 1:
                Gcd_l.append((1.0 / h_bar) * (blk(ix0) - (1.0 - hd) * blk(ixh)))
            if order >= 2:
                Gcd_l.append((1.0 / h_bar) * (blk(ix0) + (1.0 - hd) * blk(ixh) - (2.0 - hd) * blk(iom1[0]) - hd * blk(iom1[1])))
            if order >= 3:
                Gcd_l.append((1.0 / h_bar) * (blk(ix0) - (1.0 - hd) * blk(ixh) - hd * blk(iom1[0]) - (6.0 - 3.0 * hd) * blk(iom1[1]) - 2.0 * hd * blk(iom1[2])))
            if order >= 1:
                Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) - blk(ixb)))
            if order >= 2:
                Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) + blk(ixb) - (2.0 - hd) * blk(iom2[0]) + hd * blk(iom2[1])))
            if order >= 3:
                Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) - blk(ixb) + hd * blk(iom2[0]) - (6.0 - 3.0 * hd) * blk(iom2[1]) + 2.0 * hd * blk(iom2[2])))
            Gcd = np.vstack(Gcd_l)

            v1_t = np.vstack([blk(ix0), blk(ix0)]); v1_h = np.vstack([blk(ixh), blk(ix0)])
            v2_h = np.vstack([blk(ixh), blk(ixb)]); v2_b = np.vstack([blk(ixb), blk(ixb)])
            I2_t = np.vstack([blk(iom2[0]), blk(ixb)]); I2_d = np.vstack([np.zeros((n, dim_xi)), blk(ixdb)])
            I1_t = np.vstack([blk(iom1[0]), blk(ix0)]); I1_d = np.vstack([np.zeros((n, dim_xi)), G_xdot])

            if mode == "gkyp":
                Wm1 = cp.Variable((dim_xi, dim_xi), symmetric=True)
                Wm2 = cp.Variable((dim_xi, dim_xi), symmetric=True)
                c_w1 = cp.bmat([[Wm1, M1], [M1.T, Rk1]])
                c_w2 = cp.bmat([[Wm2, M2], [M2.T, Rk2]])
                if phase1_mode:
                    constraints += [-c_w1 << s_slack * np.eye(c_w1.shape[0]), -c_w2 << s_slack * np.eye(c_w2.shape[0])]
                else:
                    constraints += [c_w1 >> 0, c_w2 >> 0]

                Phi0 = (sym_p(G0.T @ P0 @ Gcd) + (hd / h_bar) * (G0.T @ P1 @ G0) + (h_bar ** 2) * (G_xdot.T @ R0 @ G_xdot)
                        + v0.T @ S0 @ v0 - vb.T @ S0 @ vb
                        + v1_t.T @ S1 @ v1_t - (1.0 - hd) * (v1_h.T @ S1 @ v1_h)
                        + (1.0 - hd) * (v2_h.T @ S2 @ v2_h) - v2_b.T @ S2 @ v2_b
                        + h_bar * sym_p(I2_t.T @ S2 @ I2_d) + sym_p(M1 @ E1 + M2 @ E2) + Wm2)
                Phi1 = (sym_p(G1.T @ P0 @ Gcd + G0.T @ P1 @ Gcd) + (hd / h_bar) * sym_p(G0.T @ P1 @ G1)
                        + ((h_bar ** 2) * (G_xdot.T @ Z1 @ G_xdot) if use_Z1 else 0)
                        + h_bar * sym_p(I1_t.T @ S1 @ I1_d - I2_t.T @ S2 @ I2_d) + Wm1 - Wm2)
                Phi2 = sym_p(G1.T @ P1 @ Gcd) + (hd / h_bar) * (G1.T @ P1 @ G1)

                Wk = cp.Variable((dim_xi, dim_xi))
                constraints.append(-(Wk + Wk.T) << s_slack * np.eye(dim_xi) if phase1_mode else Wk + Wk.T >> 0)
                if not is_dd:
                    LMI = cp.bmat([[Phi0, 0.5 * Phi1 + Wk], [0.5 * Phi1 + Wk.T, Phi2 - (Wk + Wk.T)]])
                else:
                    if phase1_mode:
                        lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                    else:
                        lam = cp.Variable(pos=True)
                    Nf = cp.Variable((2 * dim_xi, n))
                    Core = cp.bmat([[Phi0 + lam * (G_z.T @ A_inv @ G_z), 0.5 * Phi1 + Wk],
                                    [0.5 * Phi1 + Wk.T, Phi2 - (Wk + Wk.T)]]) + sym_p(Nf @ np.hstack([Eq_nom, np.zeros((n, dim_xi))]))
                    LMI = cp.bmat([[Core, Nf @ Q_half], [(Nf @ Q_half).T, -lam * np.eye(n)]])
                constraints.append(LMI << (s_slack if phase1_mode else -eps_tol) * np.eye(LMI.shape[0]))
                lmi_exprs.append(LMI)
            else:
                # Bernstein-Bezier control-point specialization (zero block doubling)
                Base0 = ((h_bar ** 2) * (G_xdot.T @ R0 @ G_xdot) + v0.T @ S0 @ v0 - vb.T @ S0 @ vb
                         + v1_t.T @ S1 @ v1_t - (1.0 - hd) * (v1_h.T @ S1 @ v1_h)
                         + (1.0 - hd) * (v2_h.T @ S2 @ v2_h) - v2_b.T @ S2 @ v2_b
                         + h_bar * sym_p(I2_t.T @ S2 @ I2_d) + sym_p(M1 @ E1 + M2 @ E2))
                Slope = ((h_bar ** 2) * (G_xdot.T @ Z1 @ G_xdot) if use_Z1 else 0) + h_bar * sym_p(I1_t.T @ S1 @ I1_d - I2_t.T @ S2 @ I2_d)
                Psi0 = sym_p(G0.T @ P0 @ Gcd) + (hd / h_bar) * (G0.T @ P1 @ G0) + Base0
                Psi1 = sym_p((G0 + G1).T @ (P0 + P1) @ Gcd) + (hd / h_bar) * ((G0 + G1).T @ P1 @ (G0 + G1)) + Base0 + Slope
                A2 = sym_p(G1.T @ P1 @ Gcd) + (hd / h_bar) * (G1.T @ P1 @ G1)
                Psim = 0.5 * (Psi0 + Psi1 - A2)
                for (Pc, mcs, rds) in [
                    (Psi0, [M2], [-Rk2]),
                    (Psi1, [M1], [-Rk1]),
                    (Psim, [np.sqrt(0.5) * M1, np.sqrt(0.5) * M2], [-Rk1, -Rk2]),
                ]:
                    mcs_l = list(mcs); rds_l = list(rds)
                    if is_dd:
                        if phase1_mode:
                            lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                        else:
                            lam = cp.Variable(pos=True)
                        Nf = cp.Variable((dim_xi, n))
                        Pc_dd = Pc + lam * (G_z.T @ A_inv @ G_z) + sym_p(Nf @ Eq_nom)
                        mcs_l.append(Nf @ Q_half); rds_l.append(-lam * np.eye(n))
                    else:
                        Pc_dd = Pc
                    rows = [cp.hstack([Pc_dd] + mcs_l)]
                    for ji, dm in enumerate(rds_l):
                        rows.append(cp.hstack([mcs_l[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(rds_l)]))
                    LMI = cp.vstack(rows)
                    constraints.append(LMI << (s_slack if phase1_mode else -eps_tol) * np.eye(LMI.shape[0]))
                    lmi_exprs.append(LMI)

    if phase1_mode:
        constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
        prob = cp.Problem(cp.Minimize(s_slack), constraints)
        try:
            solve_sdp(prob)
            val = float(s_slack.value) if s_slack.value is not None else None
            if return_cert and val is not None and val > 0:
                dsum, dpack = extract_verified_conic_dual_certificate(prob)
                return prob.status, val, dsum, dpack
            return prob.status, val
        except Exception as exc:
            return (f"exception:{type(exc).__name__}", None, None, None) if return_cert else (f"exception:{type(exc).__name__}", None)

    prob = cp.Problem(cp.Minimize(0), constraints)
    nodv = count_scalar_vars(prob)
    try:
        solve_sdp(prob)
        if prob.status == cp.OPTIMAL and all(v.value is not None for v in pos_vars):
            mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
            ok = (mn < -1e-8) and (mp > 1e-8)
            pw_worst = None
            if ok and verify_pointwise and (not is_dd) and use_rate:
                P0v, P1v, R0v, S0v, S1v, S2v = P0.value, P1.value, R0.value, S0.value, S1.value, S2.value
                Z1v = Z1.value if use_Z1 else np.zeros((n, n))
                pw_worst = -np.inf
                for al in np.linspace(0.001, 0.999, 200):
                    Pal = P0v + al * P1v
                    Gc = G0 + al * G1
                    for hd in [-mu, mu]:
                        R1v = np.kron(np.diag([2 * r + 1 for r in range(order + 1)]), R0v + (1.0 - hd) * Z1v)
                        R2v = np.kron(np.diag([2 * r + 1 for r in range(order + 1)]), R0v)
                        Gcd_l = [G_xdot, blk(ixdb)]
                        if order >= 1: Gcd_l.append((1.0 / h_bar) * (blk(ix0) - (1.0 - hd) * blk(ixh)))
                        if order >= 2: Gcd_l.append((1.0 / h_bar) * (blk(ix0) + (1.0 - hd) * blk(ixh) - (2.0 - hd) * blk(iom1[0]) - hd * blk(iom1[1])))
                        if order >= 3: Gcd_l.append((1.0 / h_bar) * (blk(ix0) - (1.0 - hd) * blk(ixh) - hd * blk(iom1[0]) - (6.0 - 3.0 * hd) * blk(iom1[1]) - 2.0 * hd * blk(iom1[2])))
                        if order >= 1: Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) - blk(ixb)))
                        if order >= 2: Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) + blk(ixb) - (2.0 - hd) * blk(iom2[0]) + hd * blk(iom2[1])))
                        if order >= 3: Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) - blk(ixb) + hd * blk(iom2[0]) - (6.0 - 3.0 * hd) * blk(iom2[1]) + 2.0 * hd * blk(iom2[2])))
                        Gcd_v = np.vstack(Gcd_l)
                        v1_t = np.vstack([blk(ix0), blk(ix0)]); v1_h = np.vstack([blk(ixh), blk(ix0)])
                        v2_h = np.vstack([blk(ixh), blk(ixb)]); v2_b = np.vstack([blk(ixb), blk(ixb)])
                        I2_t = np.vstack([blk(iom2[0]), blk(ixb)]); I2_d = np.vstack([np.zeros((n, dim_xi)), blk(ixdb)])
                        I1_t = np.vstack([blk(iom1[0]), blk(ix0)]); I1_d = np.vstack([np.zeros((n, dim_xi)), G_xdot])
                        True_Mat = (sym_p(Gc.T @ Pal @ Gcd_v) + (hd / h_bar) * (Gc.T @ P1v @ Gc)
                                    + (h_bar ** 2) * (G_xdot.T @ (R0v + al * Z1v) @ G_xdot)
                                    + v0.T @ S0v @ v0 - vb.T @ S0v @ vb
                                    + v1_t.T @ S1v @ v1_t - (1.0 - hd) * (v1_h.T @ S1v @ v1_h)
                                    + (1.0 - hd) * (v2_h.T @ S2v @ v2_h) - v2_b.T @ S2v @ v2_b
                                    + al * h_bar * sym_p(I1_t.T @ S1v @ I1_d) + (1.0 - al) * h_bar * sym_p(I2_t.T @ S2v @ I2_d)
                                    - (1.0 / al) * (E1.T @ R1v @ E1) - (1.0 / (1.0 - al)) * (E2.T @ R2v @ E2))
                        pw_worst = max(pw_worst, float(np.max(la.eigvalsh(0.5 * (True_Mat + True_Mat.T)))))
                ok = ok and (pw_worst < 0.0)
            if return_cert:
                cert = {"status": prob.status, "max_lmi_eig": mn, "min_pd_eig": mp}
                if pw_worst is not None:
                    cert["pointwise_200_max_true_vdot_eig"] = pw_worst
                return ok, nodv, cert
            return (ok, nodv) if return_nodv else ok
    except Exception as exc:
        if return_cert:
            return False, nodv, {"status": f"exception:{type(exc).__name__}", "max_lmi_eig": None, "min_pd_eig": None}
    if return_cert:
        return False, nodv, {"status": prob.status, "max_lmi_eig": None, "min_pd_eig": None}
    return (False, nodv) if return_nodv else False


# ============================================================================
# COROLLARY 1: UNPARTITIONED SAMPLED-DATA MSI ANALYSIS (LOOPED FUNCTIONAL)
# ============================================================================

def solve_sampled_data_cor1(n, h_bar, order=2, model_mats=None, data_ellipsoid_inv=None,
                            eps_tol=1e-6, return_nodv=False, return_cert=False):
    """
    Corollary 1: Unpartitioned (N=1) Bessel-Legendre + Boundary-Vanishing Simplex
    Looped Functional for Class D_2(h_bar) (orders p in {1, 2, 3}).
    """
    cur = 0
    ix0 = cur; cur += 1
    ixb = cur; cur += 1
    ixh = cur; cur += 1
    iOm = [cur + r for r in range(order)]; cur += order
    iom1 = [cur + r for r in range(order)]; cur += order
    iom2 = [cur + r for r in range(order)]; cur += order
    dim_xi = cur * n

    def blk(b):
        M = np.zeros((n, dim_xi))
        M[:, b * n:(b + 1) * n] = np.eye(n)
        return M

    def sym_p(X):
        return X + X.T

    def bl_vec(xb, xa, oms):
        rows = [xb - xa]
        if order >= 1: rows.append(xb + xa - 2.0 * oms[0])
        if order >= 2: rows.append(xb - xa - 6.0 * oms[1])
        if order >= 3: rows.append(xb + xa - 2.0 * oms[0] - 10.0 * oms[2])
        return np.vstack(rows)

    def diag_R(Q):
        blocks = [(2 * r + 1) * Q for r in range(order + 1)]
        return cp.bmat([[blocks[i] if i == j else np.zeros((n, n)) for j in range(len(blocks))]
                        for i in range(len(blocks))])

    dim_eta = (1 + order) * n
    P = cp.Variable((dim_eta, dim_eta), symmetric=True)
    Q0 = cp.Variable((n, n), symmetric=True)
    W0 = cp.Variable((n, n), symmetric=True)
    T0 = cp.Variable((n, n), symmetric=True)
    X1_sd = cp.Variable((n, n), symmetric=True)
    X2_sd = cp.Variable((n, n))
    X3_sd = cp.Variable((n, n), symmetric=True)
    Z_sd = cp.Variable((n, n), symmetric=True)
    pos_vars = [P, Q0, W0, T0, Z_sd]
    constraints = [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars]

    if data_ellipsoid_inv is None:
        Ac, Ahc = model_mats
    else:
        Zc_T, A_inv, Q_mat = data_ellipsoid_inv
        Ac, Ahc = Zc_T[:, :n], Zc_T[:, n:2 * n]
        ev, Uq = la.eigh(0.5 * (Q_mat + Q_mat.T))
        Q_half = Uq @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ Uq.T

    G_xdot_c = Ac @ blk(ix0) + Ahc @ blk(ixh)
    G_z = np.vstack([blk(ix0), blk(ixh)])
    G_eta = np.vstack([blk(ix0)] + [blk(iOm[r]) for r in range(order)])
    G_etadot_l = [G_xdot_c]
    if order >= 1: G_etadot_l.append((1.0 / h_bar) * (blk(ix0) - blk(ixb)))
    if order >= 2: G_etadot_l.append((1.0 / h_bar) * (blk(ix0) + blk(ixb) - 2.0 * blk(iOm[0])))
    if order >= 3: G_etadot_l.append((1.0 / h_bar) * (blk(ix0) - blk(ixb) - 6.0 * blk(iOm[1])))
    G_etadot = np.vstack(G_etadot_l)

    E_full = bl_vec(blk(ix0), blk(ixb), [blk(iOm[r]) for r in range(order)])
    E1 = bl_vec(blk(ix0), blk(ixh), [blk(iom1[r]) for r in range(order)])
    E2 = bl_vec(blk(ixh), blk(ixb), [blk(iom2[r]) for r in range(order)])
    dbl = E1.shape[0]
    Rk = diag_R(Q0)
    Rsd = diag_R(Z_sd)
    M1 = cp.Variable((dim_xi, dbl))
    M2 = cp.Variable((dim_xi, dbl))
    Msd = cp.Variable((dim_xi, dbl))
    H0 = cp.Variable((dim_xi, n))

    lmi_exprs = []
    # 3 vertices of simplex {(tau, sigma) : tau >= 0, sigma >= 0, tau + sigma <= h_bar}:
    for (alpha, sigma_sd) in [(0.0, 0.0), (0.0, h_bar), (1.0, 0.0)]:
        h_val = alpha * h_bar
        Psi = (sym_p(G_eta.T @ P @ G_etadot)
               + blk(ix0).T @ T0 @ blk(ix0) - blk(ixb).T @ T0 @ blk(ixb)
               - E_full.T @ diag_R(W0) @ E_full
               + sym_p(M1 @ E1 + M2 @ E2 + Msd @ E1)
               + sym_p(H0 @ (blk(iOm[0]) - alpha * blk(iom1[0]) - (1.0 - alpha) * blk(iom2[0]))))
        e_diff = blk(ix0) - blk(ixh)
        xh_blk = blk(ixh)
        Loop_neg = e_diff.T @ X1_sd @ e_diff + sym_p(e_diff.T @ X2_sd @ xh_blk)
        Psi = Psi - Loop_neg + (sigma_sd - h_val) * (xh_blk.T @ X3_sd @ xh_blk)
        if sigma_sd > 0:
            Psi = Psi + sigma_sd * sym_p((X1_sd @ e_diff + X2_sd @ xh_blk).T @ G_xdot_c)

        extra_cols = [M1 if alpha == 1.0 else M2]
        extra_diags = [-Rk]
        if h_val > 1e-12:
            extra_cols.append(np.sqrt(h_val) * Msd)
            extra_diags.append(-Rsd)

        Q_tot = (h_bar ** 2) * (Q0 + W0) + (sigma_sd * Z_sd if sigma_sd > 0 else 0)
        extra_cols.append(G_xdot_c.T @ Q_tot)
        extra_diags.append(-Q_tot)

        if data_ellipsoid_inv is not None:
            lam = cp.Variable(pos=True)
            Psi = Psi + lam * (G_z.T @ A_inv @ G_z)
            P_c0 = P[:, :n]
            if sigma_sd > 0:
                Left_top = (G_eta.T @ P_c0 + sigma_sd * (e_diff.T @ X1_sd + xh_blk.T @ X2_sd.T)) @ Q_half
            else:
                Left_top = G_eta.T @ P_c0 @ Q_half

        rows = [cp.hstack([Psi] + extra_cols)]
        for ji, dm in enumerate(extra_diags):
            rows.append(cp.hstack([extra_cols[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(extra_diags)]))
        Core = cp.vstack(rows)
        if data_ellipsoid_inv is None:
            LMI = Core
        else:
            Left_v = cp.vstack([Left_top] + [np.zeros((dm.shape[0], n)) for dm in extra_diags[:-1]] + [Q_tot @ Q_half])
            LMI = cp.bmat([[Core, Left_v], [Left_v.T, -lam * np.eye(n)]])
        constraints.append(LMI << -eps_tol * np.eye(LMI.shape[0]))
        lmi_exprs.append(LMI)

    prob = cp.Problem(cp.Minimize(0), constraints)
    nodv = count_scalar_vars(prob)
    try:
        solve_sdp(prob)
        if prob.status == cp.OPTIMAL and all(v.value is not None for v in pos_vars):
            mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
            ok = (mn < -1e-8) and (mp > 1e-8)
            if return_cert:
                return ok, nodv, {"status": prob.status, "max_lmi_eig": mn, "min_pd_eig": mp}
            return (ok, nodv) if return_nodv else ok
    except Exception as exc:
        if return_cert:
            return False, nodv, {"status": f"exception:{type(exc).__name__}", "max_lmi_eig": None, "min_pd_eig": None}
    return (False, nodv, {"status": prob.status}) if return_cert else ((False, nodv) if return_nodv else False)


# ============================================================================
# THEOREM 2: UNPARTITIONED BEZIER-GKYP DATA-DRIVEN CONTROLLER SYNTHESIS
# ============================================================================

def _build_thm2_bezier_problem(n, m, h_bar, data_ellipsoid, mu=0.5, order=2,
                               sawtooth=False, fixed_P=False,
                               ctrl_mode="delayed_input", has_Ah=False,
                               eps1=0.35, eps2=0.0,
                               Bw=None, Cz=None, Czh=None, Dzu=None, Dzw=None,
                               eps_tol=1e-6, mode="min_gamma", gamma_cap=None):
    """
    Theorem 2: Unpartitioned (N=1) Bezier-Legendre + Z1 Convex Data-Driven
    Stabilization & H_infinity Synthesis SDP (plus trace-normalized Phase-I Farkas mode).
    """
    Zc_T, A_mat, Q_mat = data_ellipsoid
    hinf_mode = (Bw is not None) and (mode != "phase1")
    s_slack = cp.Variable() if mode == "phase1" else None
    gamma_sq = cp.Variable(pos=True) if hinf_mode else None

    if sawtooth == "looped":
        # Sampled-data looped synthesis specialization (Class D_2(h_bar))
        cur = 0
        ixd = cur; cur += 1
        ix0 = cur; cur += 1
        ixb = cur; cur += 1
        ixh = cur; cur += 1
        iOm = [cur + r for r in range(order)]; cur += order
        iom1 = [cur + r for r in range(order)]; cur += order
        iom2 = [cur + r for r in range(order)]; cur += order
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

        dim_eta = (1 + order) * n
        P_t = cp.Variable((dim_eta, dim_eta), symmetric=True)
        Q0 = cp.Variable((n, n), symmetric=True)
        W0 = cp.Variable((n, n), symmetric=True)
        T0 = cp.Variable((n, n), symmetric=True)
        X1_sd = cp.Variable((n, n), symmetric=True)
        X2_sd = cp.Variable((n, n))
        Z_sd = cp.Variable((n, n), symmetric=True)
        G_t = cp.Variable((n, n))
        Y_0 = np.zeros((m, n)); Y_h = cp.Variable((m, n))
        pos_vars = [P_t, Q0, W0, T0, Z_sd, G_t + G_t.T]
        constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if mode == "phase1"
                       else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])

        M_desc = eps1 * blk(ixd) + blk(ix0) + eps2 * blk(ixh)
        L_reg = cp.vstack([G_t @ blk(ix0), Y_h @ blk(ixh)])
        MQM = M_desc.T @ Q_mat @ M_desc
        Desc_c = M_desc.T @ (-G_t @ blk(ixd) + Zc_T @ L_reg)

        G_eta = np.vstack([blk(ix0)] + [blk(iOm[r]) for r in range(order)])
        G_etadot = np.vstack([blk(ixd)]
                             + ([(1.0 / h_bar) * (blk(ix0) - blk(ixb))] if order >= 1 else [])
                             + ([(1.0 / h_bar) * (blk(ix0) + blk(ixb) - 2.0 * blk(iOm[0]))] if order >= 2 else []))
        E_full = bl_vec(blk(ix0), blk(ixb), [blk(iOm[r]) for r in range(order)])
        E1 = bl_vec(blk(ix0), blk(ixh), [blk(iom1[r]) for r in range(order)])
        E2 = bl_vec(blk(ixh), blk(ixb), [blk(iom2[r]) for r in range(order)])
        dbl = E1.shape[0]
        Rk = diag_R(Q0); Rsd = diag_R(Z_sd)
        M1 = cp.Variable((dim_xi, dbl)); M2 = cp.Variable((dim_xi, dbl)); Msd = cp.Variable((dim_xi, dbl))
        H0 = cp.Variable((dim_xi, n))

        lmi_exprs, lam_vars = [], []
        for (alpha, sigma_sd) in [(0.0, 0.0), (0.0, h_bar), (1.0, 0.0)]:
            h_val = alpha * h_bar
            exd = blk(ixd)
            e_diff = blk(ix0) - blk(ixh); xh_blk = blk(ixh)
            Psi = (sym_p(G_eta.T @ P_t @ G_etadot) + (h_bar ** 2) * (exd.T @ (Q0 + W0) @ exd)
                   + blk(ix0).T @ T0 @ blk(ix0) - blk(ixb).T @ T0 @ blk(ixb)
                   - E_full.T @ diag_R(W0) @ E_full
                   + sym_p(M1 @ E1 + M2 @ E2 + Msd @ E1 + Desc_c)
                   + sym_p(H0 @ (blk(iOm[0]) - alpha * blk(iom1[0]) - (1.0 - alpha) * blk(iom2[0])))
                   - (e_diff.T @ X1_sd @ e_diff + sym_p(e_diff.T @ X2_sd @ xh_blk)))
            if sigma_sd > 0:
                Psi = Psi + sigma_sd * (sym_p((X1_sd @ e_diff + X2_sd @ xh_blk).T @ exd) + exd.T @ Z_sd @ exd)
            if mode == "phase1":
                lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
            else:
                lam = cp.Variable(pos=True)
            Psi_dd = Psi + lam * MQM
            ec = [M1 if alpha == 1.0 else M2, L_reg.T]
            ed = [-Rk, -lam * A_mat]
            if h_val > 1e-12:
                ec.append(np.sqrt(h_val) * Msd); ed.append(-Rsd)
            rows = [cp.hstack([Psi_dd] + ec)]
            for ji, dm in enumerate(ed):
                rows.append(cp.hstack([ec[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(ed)]))
            LMI = cp.vstack(rows)
            constraints.append(LMI << (s_slack if mode == "phase1" else -eps_tol) * np.eye(LMI.shape[0]))
            lmi_exprs.append(LMI)
        if mode == "phase1":
            constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
            return cp.Problem(cp.Minimize(s_slack), constraints), lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, s_slack
        return cp.Problem(cp.Minimize(0), constraints), lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, s_slack

    # Class D_1(h_bar, mu):
    use_rate = (mu is not None)
    use_Z1 = use_rate and (mu < 1.0) and (order >= 1)
    dbl = (order + 1) * n

    cur = 0
    ixd = cur; cur += 1
    ix0 = cur; cur += 1
    ixh = cur; cur += 1
    ixb = cur; cur += 1
    if order >= 1:
        ixdb = cur; cur += 1
    iom1 = [cur + r for r in range(order)]; cur += order
    iom2 = [cur + r for r in range(order)]; cur += order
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
        if order == 0: return Q
        blocks = [(2 * r + 1) * Q for r in range(order + 1)]
        return cp.bmat([[blocks[i] if i == j else np.zeros((n, n)) for j in range(len(blocks))]
                        for i in range(len(blocks))])

    Y_0 = cp.Variable((m, n)) if ctrl_mode in ("state_feedback", "memory") else np.zeros((m, n))
    Y_h = cp.Variable((m, n)) if ctrl_mode in ("delayed_input", "memory") else np.zeros((m, n))
    G_t = cp.Variable((n, n))

    M_desc = eps1 * blk(ixd) + blk(ix0) + eps2 * blk(ixh)
    L_reg = (cp.vstack([G_t @ blk(ix0), G_t @ blk(ixh), Y_0 @ blk(ix0) + Y_h @ blk(ixh)])
             if has_Ah else cp.vstack([G_t @ blk(ix0), Y_0 @ blk(ix0) + Y_h @ blk(ixh)]))
    MQM = M_desc.T @ Q_mat @ M_desc
    exd = blk(ixd)
    Desc_c = M_desc.T @ (-G_t @ exd + Zc_T @ L_reg)
    p_r = L_reg.shape[0]

    if order == 0:
        P0 = cp.Variable((n, n), symmetric=True)
        R0 = cp.Variable((n, n), symmetric=True)
        T0 = cp.Variable((n, n), symmetric=True)
        pos_vars = [P0, R0, T0, G_t + G_t.T]
        if use_rate:
            U0 = cp.Variable((n, n), symmetric=True); pos_vars.append(U0)
        constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if mode == "phase1"
                       else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])
        if mode == "feas_cap" and gamma_cap is not None:
            constraints.append(gamma_sq <= gamma_cap ** 2)
        E1 = blk(ix0) - blk(ixh); E2 = blk(ixh) - blk(ixb)
        hd_list = [-mu, mu] if use_rate else [0.0]
        lmi_exprs, lam_vars = [], []
        for hd in hd_list:
            M1 = cp.Variable((dim_xi, n)); M2 = cp.Variable((dim_xi, n))
            Base = (sym_p(blk(ix0).T @ P0 @ exd + Desc_c + M1 @ E1 + M2 @ E2)
                    + (h_bar ** 2) * (exd.T @ R0 @ exd)
                    + blk(ix0).T @ T0 @ blk(ix0) - blk(ixb).T @ T0 @ blk(ixb)
                    + (blk(ix0).T @ U0 @ blk(ix0) - (1.0 - hd) * (blk(ixh).T @ U0 @ blk(ixh)) if use_rate else 0))
            for M_act in [M2, M1]:
                if mode == "phase1":
                    lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                    LMI = cp.bmat([[Base + lam * MQM, M_act, L_reg.T],
                                   [M_act.T, -R0, np.zeros((n, p_r))],
                                   [L_reg, np.zeros((p_r, n)), -lam * A_mat]])
                    constraints.append(LMI << s_slack * np.eye(LMI.shape[0]))
                else:
                    lam = cp.Variable(pos=True)
                    nw = Bw.shape[1]; nz = Cz.shape[0]
                    Lz_xi = Cz @ G_t @ blk(ix0) + Czh @ G_t @ blk(ixh) + Dzu @ (Y_0 @ blk(ix0) + Y_h @ blk(ixh))
                    Bw_term = M_desc.T @ Bw
                    Top = cp.bmat([[Base + lam * MQM, Bw_term], [Bw_term.T, -gamma_sq * np.eye(nw)]])
                    ec = [cp.vstack([M_act, np.zeros((nw, n))]), cp.vstack([L_reg.T, np.zeros((nw, p_r))]), cp.vstack([Lz_xi.T, Dzw.T])]
                    ed = [-R0, -lam * A_mat, -np.eye(nz)]
                    rows = [cp.hstack([Top] + ec)]
                    for ji, dm in enumerate(ed):
                        rows.append(cp.hstack([ec[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(ed)]))
                    LMI = cp.vstack(rows)
                    constraints.append(LMI << -eps_tol * np.eye(LMI.shape[0]))
                lmi_exprs.append(LMI)
        if mode == "phase1":
            constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
            return cp.Problem(cp.Minimize(s_slack), constraints), lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, s_slack
        obj = cp.Minimize(gamma_sq) if (hinf_mode and mode == "min_gamma") else cp.Minimize(0)
        return cp.Problem(obj, constraints), lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, s_slack

    # Order p >= 1: Full Bezier-Legendre + Z1 Synthesis
    dim_chi = (2 + 2 * order) * n
    P0 = cp.Variable((dim_chi, dim_chi), symmetric=True)
    P1 = np.zeros((dim_chi, dim_chi)) if fixed_P else cp.Variable((dim_chi, dim_chi), symmetric=True)
    R0 = cp.Variable((n, n), symmetric=True)
    S0 = cp.Variable((2 * n, 2 * n), symmetric=True)
    S1 = cp.Variable((2 * n, 2 * n), symmetric=True)
    S2 = cp.Variable((2 * n, 2 * n), symmetric=True)
    pos_vars = [P0] + ([] if fixed_P else [P0 + P1]) + [R0, S0, S1, S2, G_t + G_t.T]
    if use_Z1 and (not fixed_P):
        Z1 = cp.Variable((n, n), symmetric=True)
        pos_vars.append(Z1)
    else:
        use_Z1 = False

    constraints = ([-v << s_slack * np.eye(v.shape[0]) for v in pos_vars] if mode == "phase1"
                   else [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars])
    if mode == "feas_cap" and gamma_cap is not None:
        constraints.append(gamma_sq <= gamma_cap ** 2)

    E1 = bl_vec(blk(ix0), blk(ixh), [blk(iom1[r]) for r in range(order)])
    E2 = bl_vec(blk(ixh), blk(ixb), [blk(iom2[r]) for r in range(order)])
    E_pair = np.vstack([E1, E2])
    G0 = np.vstack([blk(ix0), blk(ixb)] + [np.zeros((n, dim_xi))] * order + [blk(iom2[r]) for r in range(order)])
    G1 = np.vstack([np.zeros((2 * n, dim_xi))] + [blk(iom1[r]) for r in range(order)] + [-blk(iom2[r]) for r in range(order)])

    lmi_exprs, lam_vars = [], []
    for hd in [-mu, mu]:
        Rk1 = diag_R(R0 + (1.0 - hd) * Z1 if use_Z1 else R0)
        Rk2 = diag_R(R0)
        Mh1 = cp.Variable((2 * dbl, dbl))
        Mh2 = cp.Variable((2 * dbl, dbl))
        M1 = E_pair.T @ Mh1
        M2 = E_pair.T @ Mh2

        Gcd_l = [exd, blk(ixdb)]
        if order >= 1: Gcd_l.append((1.0 / h_bar) * (blk(ix0) - (1.0 - hd) * blk(ixh)))
        if order >= 2: Gcd_l.append((1.0 / h_bar) * (blk(ix0) + (1.0 - hd) * blk(ixh) - (2.0 - hd) * blk(iom1[0]) - hd * blk(iom1[1])))
        if order >= 1: Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) - blk(ixb)))
        if order >= 2: Gcd_l.append((1.0 / h_bar) * ((1.0 - hd) * blk(ixh) + blk(ixb) - (2.0 - hd) * blk(iom2[0]) + hd * blk(iom2[1])))
        Gcd = np.vstack(Gcd_l)

        v0 = np.vstack([blk(ix0), exd]); vb = np.vstack([blk(ixb), blk(ixdb)])
        v1_t = np.vstack([blk(ix0), blk(ix0)]); v1_h = np.vstack([blk(ixh), blk(ix0)])
        v2_h = np.vstack([blk(ixh), blk(ixb)]); v2_b = np.vstack([blk(ixb), blk(ixb)])
        I2_t = np.vstack([blk(iom2[0]), blk(ixb)]); I2_d = np.vstack([np.zeros((n, dim_xi)), blk(ixdb)])
        I1_t = np.vstack([blk(iom1[0]), blk(ix0)]); I1_d = np.vstack([np.zeros((n, dim_xi)), exd])

        Base0 = ((h_bar ** 2) * (exd.T @ R0 @ exd) + v0.T @ S0 @ v0 - vb.T @ S0 @ vb
                 + v1_t.T @ S1 @ v1_t - (1.0 - hd) * (v1_h.T @ S1 @ v1_h)
                 + (1.0 - hd) * (v2_h.T @ S2 @ v2_h) - v2_b.T @ S2 @ v2_b
                 + h_bar * sym_p(I2_t.T @ S2 @ I2_d) + sym_p(M1 @ E1 + M2 @ E2 + Desc_c))
        Slope = ((h_bar ** 2) * (exd.T @ Z1 @ exd) if use_Z1 else 0) + h_bar * sym_p(I1_t.T @ S1 @ I1_d - I2_t.T @ S2 @ I2_d)

        Psi0 = sym_p(G0.T @ P0 @ Gcd) + (0 if fixed_P else (hd / h_bar) * (G0.T @ P1 @ G0)) + Base0
        Psi1 = sym_p((G0 + G1).T @ (P0 + P1) @ Gcd) + (0 if fixed_P else (hd / h_bar) * ((G0 + G1).T @ P1 @ (G0 + G1))) + Base0 + Slope
        A2 = np.zeros((dim_xi, dim_xi)) if fixed_P else (sym_p(G1.T @ P1 @ Gcd) + (hd / h_bar) * (G1.T @ P1 @ G1))
        Psim = 0.5 * (Psi0 + Psi1 - A2)

        pts = [(Psi0, [M2], [-Rk2]), (Psi1, [M1], [-Rk1])]
        if not fixed_P:
            pts.append((Psim, [np.sqrt(0.5) * M1, np.sqrt(0.5) * M2], [-Rk1, -Rk2]))

        for (P_c, cols_M, diags_R) in pts:
            if mode == "phase1":
                lam = cp.Variable(); constraints.append(-lam <= s_slack); lam_vars.append(lam)
                ec = list(cols_M) + [L_reg.T]
                ed = list(diags_R) + [-lam * A_mat]
                rows = [cp.hstack([P_c + lam * MQM] + ec)]
                for ji, dm in enumerate(ed):
                    rows.append(cp.hstack([ec[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(ed)]))
                LMI = cp.vstack(rows)
                constraints.append(LMI << s_slack * np.eye(LMI.shape[0]))
            else:
                lam = cp.Variable(pos=True)
                nw = Bw.shape[1]; nz = Cz.shape[0]
                Lz_xi = Cz @ G_t @ blk(ix0) + Czh @ G_t @ blk(ixh) + Dzu @ (Y_0 @ blk(ix0) + Y_h @ blk(ixh))
                Bw_term = M_desc.T @ Bw
                Top = cp.bmat([[P_c + lam * MQM, Bw_term], [Bw_term.T, -gamma_sq * np.eye(nw)]])
                ec = [cp.vstack([cm, np.zeros((nw, cm.shape[1]))]) for cm in cols_M] + [
                    cp.vstack([L_reg.T, np.zeros((nw, p_r))]),
                    cp.vstack([Lz_xi.T, Dzw.T]),
                ]
                ed = list(diags_R) + [-lam * A_mat, -np.eye(nz)]
                rows = [cp.hstack([Top] + ec)]
                for ji, dm in enumerate(ed):
                    rows.append(cp.hstack([ec[ji].T] + [dm if ji == mi else np.zeros((dm.shape[0], dm2.shape[1])) for mi, dm2 in enumerate(ed)]))
                LMI = cp.vstack(rows)
                constraints.append(LMI << -eps_tol * np.eye(LMI.shape[0]))
            lmi_exprs.append(LMI)

    if mode == "phase1":
        constraints += [s_slack >= -1.0, sum(cp.trace(v) for v in pos_vars) + sum(lam_vars) == 100.0]
        return cp.Problem(cp.Minimize(s_slack), constraints), lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, s_slack
    obj = cp.Minimize(gamma_sq) if (hinf_mode and mode == "min_gamma") else cp.Minimize(0)
    return cp.Problem(obj, constraints), lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, s_slack


def _solve_thm2_feas_cap_with_scaling(kw, cap_val):
    """
    Evaluates _build_thm2_bezier_problem(mode='feas_cap') at gamma_cap=cap_val.
    First tries unscaled coordinates; if high-gain conditioning prevents direct convergence,
    applies exact projective performance-channel scaling (s_z=0.25, s_w=1/(s_z*cap_val), unit cap),
    maps primal variables back to ORIGINAL unscaled coordinates (homogeneous vars * s_z^2, gamma_sq * cap_val^2),
    and checks strict eigenvalue margins (< -1e-8 and > 1e-8) in original unscaled coordinates.
    """
    pc, le_c, pv_c, Gt_c, Y0_c, Yh_c, gsq_c, _ = _build_thm2_bezier_problem(**kw, mode="feas_cap", gamma_cap=cap_val)
    ctrl_mode = kw.get("ctrl_mode", "delayed_input")
    try:
        solve_sdp(pc)
        if pc.status == cp.OPTIMAL and all(v.value is not None for v in pv_c):
            mn_c, mp_c = compute_eigenvalue_margins([e.value for e in le_c], [v.value for v in pv_c])
            if mn_c < -1e-8 and mp_c > 1e-8:
                G_inv = la.inv(Gt_c.value)
                Kd = {}
                if ctrl_mode in ("state_feedback", "memory"): Kd["K0"] = Y0_c.value @ G_inv
                if ctrl_mode in ("delayed_input", "memory"): Kd["Kh"] = Yh_c.value @ G_inv
                return True, float(np.sqrt(gsq_c.value)), Kd, mn_c, mp_c, "unscaled"
    except Exception:
        pass

    if kw.get("Bw") is not None and cap_val > 1.0:
        s_z = 0.25
        s_w = 1.0 / (s_z * cap_val)
        kw_sc = dict(kw)
        kw_sc["Bw"] = kw["Bw"] * s_w
        kw_sc["Cz"] = kw["Cz"] * s_z
        if kw.get("Czh") is not None:
            kw_sc["Czh"] = kw["Czh"] * s_z
        if kw.get("Dzu") is not None:
            kw_sc["Dzu"] = kw["Dzu"] * s_z
        if kw.get("Dzw") is not None:
            kw_sc["Dzw"] = kw["Dzw"] * (s_w * s_z)
        ps, _, pvs, _, _, _, _, _ = _build_thm2_bezier_problem(**kw_sc, mode="feas_cap", gamma_cap=1.0)
        try:
            solve_sdp(ps)
            if ps.status == cp.OPTIMAL and all(v.value is not None for v in pvs):
                for vs, vo in zip(ps.variables(), pc.variables()):
                    if vo is gsq_c:
                        vo.value = vs.value * (cap_val ** 2)
                    else:
                        vo.value = vs.value * (s_z ** 2)
                mn_o, mp_o = compute_eigenvalue_margins([e.value for e in le_c], [v.value for v in pv_c])
                if mn_o < -1e-8 and mp_o > 1e-8:
                    G_inv = la.inv(Gt_c.value)
                    Kd = {}
                    if ctrl_mode in ("state_feedback", "memory"): Kd["K0"] = Y0_c.value @ G_inv
                    if ctrl_mode in ("delayed_input", "memory"): Kd["Kh"] = Yh_c.value @ G_inv
                    return True, float(np.sqrt(gsq_c.value)), Kd, mn_o, mp_o, "projective_unit_cap_scaled"
        except Exception:
            pass
    return False, None, None, None, None, None


def synthesize_gkyp_hinf(n, m, h_bar, data_ellipsoid, mu=0.5, order=2,
                         sawtooth=False, fixed_P=False,
                         ctrl_mode="delayed_input", has_Ah=False,
                         eps1=0.35, eps2=0.0,
                         Bw=None, Cz=None, Czh=None, Dzu=None, Dzw=None,
                         eps_tol=1e-6, return_cert=False, verify_dual_infeas=False):
    kw = dict(
        n=n, m=m, h_bar=h_bar, data_ellipsoid=data_ellipsoid, mu=mu, order=order,
        sawtooth=sawtooth, fixed_P=fixed_P, ctrl_mode=ctrl_mode, has_Ah=has_Ah,
        eps1=eps1, eps2=eps2, Bw=Bw, Cz=Cz, Czh=Czh, Dzu=Dzu, Dzw=Dzw, eps_tol=eps_tol
    )
    prob, lmi_exprs, pos_vars, G_t, Y_0, Y_h, gamma_sq, _ = _build_thm2_bezier_problem(**kw, mode="min_gamma")
    nodv = count_scalar_vars(prob)
    direct_status, solver_used = None, None
    try:
        solver_used = solve_sdp(prob)
        direct_status = prob.status
        if direct_status == cp.OPTIMAL and all(v.value is not None for v in pos_vars):
            mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
            if mn < -1e-8 and mp > 1e-8:
                G_inv = la.inv(G_t.value)
                K_dict = {}
                if ctrl_mode in ("state_feedback", "memory"):
                    K_dict["K0"] = Y_0.value @ G_inv
                if ctrl_mode in ("delayed_input", "memory") or sawtooth == "looped":
                    K_dict["Kh"] = Y_h.value @ G_inv
                gam = float(np.sqrt(gamma_sq.value)) if Bw is not None else None
                cert = {
                    "status": "optimal",
                    "solver": solver_used,
                    "method": "direct_min_gamma" if Bw is not None else "direct_feas",
                    "eps1": eps1,
                    "max_lmi_eig": mn,
                    "min_pd_eig": mp,
                    "nodv": nodv,
                    "farkas_slack": None,
                }
                return (True, K_dict, gam, cert) if return_cert else (True, K_dict, gam)
    except Exception as exc:
        direct_status = f"exception:{type(exc).__name__}"

    if not return_cert and Bw is None:
        return False, None, None

    p1_prob, _, _, _, _, _, _, s_slack = _build_thm2_bezier_problem(**kw, mode="phase1")
    p1_status, s_val = None, None
    try:
        solver_used = solve_sdp(p1_prob)
        p1_status = p1_prob.status
        if s_slack.value is not None:
            s_val = float(s_slack.value)
    except Exception as exc:
        p1_status = f"exception:{type(exc).__name__}"

    if (s_val is not None and s_val > 1e-6 and p1_status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE)) or direct_status == cp.INFEASIBLE:
        dual_cert_info = None
        dual_raw_pack = None
        if verify_dual_infeas:
            try:
                dual_cert_info, dual_raw_pack = extract_verified_conic_dual_certificate(p1_prob)
            except Exception as exc_d:
                dual_cert_info = {"dual_verified": False, "error": str(exc_d)}
        cert = {
            "status": "certified_infeasible" if (p1_status == cp.OPTIMAL or direct_status == cp.INFEASIBLE) else "infeasible_inaccurate",
            "solver": solver_used,
            "eps1": eps1,
            "direct_status": direct_status,
            "phase1_status": p1_status,
            "farkas_slack": s_val,
            "dual_certificate": dual_cert_info,
            "_dual_raw_pack": dual_raw_pack,
            "max_lmi_eig": None,
            "min_pd_eig": None,
            "nodv": nodv,
        }
        return (False, None, None, cert) if return_cert else (False, None, None)

    if Bw is not None and (s_val is not None and s_val <= 1e-6):
        lo_g, hi_g = 0.02, 0.80
        best_pack = None
        for cap_cand in [0.80, 1.60, 3.20, 6.40, 12.80, 25.0, 50.0, 100.0, 200.0, 250.0]:
            ok_c, gam_c, Kd_c, mn_c, mp_c, meth_c = _solve_thm2_feas_cap_with_scaling(kw, cap_cand)
            if ok_c:
                hi_g = cap_cand
                best_pack = (cap_cand, gam_c, Kd_c, mn_c, mp_c, meth_c)
                break
            lo_g = cap_cand
        if best_pack is not None:
            for _ in range(14):
                mid_g = 0.5 * (lo_g + hi_g)
                ok_m, gam_m, Kd_m, mn_m, mp_m, meth_m = _solve_thm2_feas_cap_with_scaling(kw, mid_g)
                if ok_m:
                    best_pack = (mid_g, gam_m, Kd_m, mn_m, mp_m, meth_m)
                    hi_g = mid_g
                else:
                    lo_g = mid_g
            cap_v, gam_v, Kd_v, mn_v, mp_v, meth_v = best_pack
            cert = {
                "status": "optimal",
                "solver": solver_used,
                "method": f"bracketed_feas_cap({meth_v})",
                "eps1": eps1,
                "max_lmi_eig": mn_v,
                "min_pd_eig": mp_v,
                "nodv": nodv,
                "farkas_slack": s_val,
            }
            return (True, Kd_v, gam_v, cert) if return_cert else (True, Kd_v, gam_v)

    cert = {"status": "unresolved", "eps1": eps1, "direct_status": direct_status, "phase1_status": p1_status, "farkas_slack": s_val, "nodv": nodv}
    return (False, None, None, cert) if return_cert else (False, None, None)


def certify_finsler_gkyp_brl(n, m, h_bar, ellip_AB, K_h, mu=0.5, order=2,
                             Bw=None, Cz=None, Czh=None, Dzu=None, Dzw=None, eps_tol=1e-6):
    """
    A Posteriori Finsler-GKYP Bounded Real Lemma Re-Certification on C_cl(K_h)
    (removes descriptor structure M_d^T G^T once K_h is fixed; includes Czh + Dzu * K_h).
    """
    Zc_AB, A_AB, Q_AB = ellip_AB
    Ac = Zc_AB[:, :n]; Bc = Zc_AB[:, n:]
    Ahc = Bc @ K_h
    S_K = np.block([[np.eye(n), np.zeros((n, n))], [np.zeros((m, n)), K_h]])
    W_cl = 0.5 * (S_K.T @ la.inv(A_AB) @ S_K + (S_K.T @ la.inv(A_AB) @ S_K).T)
    ev, Uq = la.eigh(0.5 * (Q_AB + Q_AB.T))
    Q_half = Uq @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ Uq.T

    use_Z1 = (mu < 1.0)
    dbl = (order + 1) * n
    cur = 0
    ixd = cur; cur += 1; ix0 = cur; cur += 1; ixh = cur; cur += 1; ixb = cur; cur += 1; ixdb = cur; cur += 1
    iom1 = [cur + r for r in range(order)]; cur += order
    iom2 = [cur + r for r in range(order)]; cur += order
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

    dim_chi = (2 + 2 * order) * n
    P0 = cp.Variable((dim_chi, dim_chi), symmetric=True)
    P1 = cp.Variable((dim_chi, dim_chi), symmetric=True)
    R0 = cp.Variable((n, n), symmetric=True)
    S0 = cp.Variable((2 * n, 2 * n), symmetric=True)
    S1 = cp.Variable((2 * n, 2 * n), symmetric=True)
    S2 = cp.Variable((2 * n, 2 * n), symmetric=True)
    pos_vars = [P0, P0 + P1, R0, S0, S1, S2]
    if use_Z1:
        Z1 = cp.Variable((n, n), symmetric=True); pos_vars.append(Z1)
    gamma_sq = cp.Variable(pos=True)
    constraints = [v >> eps_tol * np.eye(v.shape[0]) for v in pos_vars]

    E1 = bl_vec(blk(ix0), blk(ixh), [blk(iom1[r]) for r in range(order)])
    E2 = bl_vec(blk(ixh), blk(ixb), [blk(iom2[r]) for r in range(order)])
    E_pair = np.vstack([E1, E2])
    G0 = np.vstack([blk(ix0), blk(ixb)] + [np.zeros((n, dim_xi))] * order + [blk(iom2[r]) for r in range(order)])
    G1 = np.vstack([np.zeros((2 * n, dim_xi))] + [blk(iom1[r]) for r in range(order)] + [-blk(iom2[r]) for r in range(order)])
    exd = blk(ixd); nw = Bw.shape[1]; nz = Cz.shape[0]
    G_z = np.vstack([blk(ix0), blk(ixh)])
    G_xdot_c = Ac @ blk(ix0) + Ahc @ blk(ixh)
    Czh_mat = np.zeros((nz, n)) if Czh is None else Czh
    Lz_xi = Cz @ blk(ix0) + (Czh_mat + Dzu @ K_h) @ blk(ixh)

    lmi_exprs = []
    for hd in [-mu, mu]:
        Rk1 = diag_R(R0 + (1.0 - hd) * Z1 if use_Z1 else R0); Rk2 = diag_R(R0)
        Mh1 = cp.Variable((2 * dbl, dbl)); Mh2 = cp.Variable((2 * dbl, dbl))
        Wh1 = cp.Variable((2 * dbl, 2 * dbl), symmetric=True); Wh2 = cp.Variable((2 * dbl, 2 * dbl), symmetric=True)
        constraints += [cp.bmat([[Wh1, Mh1], [Mh1.T, Rk1]]) >> 0, cp.bmat([[Wh2, Mh2], [Mh2.T, Rk2]]) >> 0]
        M1 = E_pair.T @ Mh1; M2 = E_pair.T @ Mh2
        Wm1 = E_pair.T @ Wh1 @ E_pair; Wm2 = E_pair.T @ Wh2 @ E_pair

        Gcd = np.vstack([exd, blk(ixdb),
                         (1.0 / h_bar) * (blk(ix0) - (1.0 - hd) * blk(ixh)),
                         (1.0 / h_bar) * (blk(ix0) + (1.0 - hd) * blk(ixh) - (2.0 - hd) * blk(iom1[0]) - hd * blk(iom1[1])),
                         (1.0 / h_bar) * ((1.0 - hd) * blk(ixh) - blk(ixb)),
                         (1.0 / h_bar) * ((1.0 - hd) * blk(ixh) + blk(ixb) - (2.0 - hd) * blk(iom2[0]) + hd * blk(iom2[1]))])
        v0 = np.vstack([blk(ix0), exd]); vb = np.vstack([blk(ixb), blk(ixdb)])
        v1_t = np.vstack([blk(ix0), blk(ix0)]); v1_h = np.vstack([blk(ixh), blk(ix0)])
        v2_h = np.vstack([blk(ixh), blk(ixb)]); v2_b = np.vstack([blk(ixb), blk(ixb)])
        I2_t = np.vstack([blk(iom2[0]), blk(ixb)]); I2_d = np.vstack([np.zeros((n, dim_xi)), blk(ixdb)])
        I1_t = np.vstack([blk(iom1[0]), blk(ix0)]); I1_d = np.vstack([np.zeros((n, dim_xi)), exd])

        N_fins = cp.Variable((2 * dim_xi + nw, n))
        lam = cp.Variable(pos=True)
        Phi0 = (sym_p(G0.T @ P0 @ Gcd) + (hd / h_bar) * (G0.T @ P1 @ G0) + (h_bar ** 2) * (exd.T @ R0 @ exd)
                + v0.T @ S0 @ v0 - vb.T @ S0 @ vb + v1_t.T @ S1 @ v1_t - (1.0 - hd) * (v1_h.T @ S1 @ v1_h)
                + (1.0 - hd) * (v2_h.T @ S2 @ v2_h) - v2_b.T @ S2 @ v2_b + h_bar * sym_p(I2_t.T @ S2 @ I2_d)
                + sym_p(M1 @ E1 + M2 @ E2) + Wm2 + lam * (G_z.T @ W_cl @ G_z))
        Phi1 = (sym_p(G1.T @ P0 @ Gcd + G0.T @ P1 @ Gcd) + (hd / h_bar) * sym_p(G0.T @ P1 @ G1)
                + ((h_bar ** 2) * (exd.T @ Z1 @ exd) if use_Z1 else 0)
                + h_bar * sym_p(I1_t.T @ S1 @ I1_d - I2_t.T @ S2 @ I2_d) + Wm1 - Wm2)
        Phi2 = sym_p(G1.T @ P1 @ Gcd) + (hd / h_bar) * (G1.T @ P1 @ G1)

        Wk = cp.Variable((dim_xi, dim_xi)); constraints.append(Wk + Wk.T >> 0)
        Core_3x3 = cp.bmat([
            [Phi0, 0.5 * Phi1 + Wk, np.zeros((dim_xi, nw))],
            [0.5 * Phi1 + Wk.T, Phi2 - (Wk + Wk.T), np.zeros((dim_xi, nw))],
            [np.zeros((nw, dim_xi)), np.zeros((nw, dim_xi)), -gamma_sq * np.eye(nw)]
        ]) + sym_p(N_fins @ np.hstack([-exd + G_xdot_c, np.zeros((n, dim_xi)), Bw]))
        Lz_row = np.hstack([Lz_xi, np.zeros((nz, dim_xi)), Dzw])
        Unc_col = N_fins @ Q_half
        LMI = cp.bmat([
            [Core_3x3, Unc_col, Lz_row.T],
            [Unc_col.T, -lam * np.eye(n), np.zeros((n, nz))],
            [Lz_row, np.zeros((nz, n)), -np.eye(nz)]
        ])
        constraints.append(LMI << -eps_tol * np.eye(LMI.shape[0]))
        lmi_exprs.append(LMI)

    prob = cp.Problem(cp.Minimize(gamma_sq), constraints)
    try:
        solve_sdp(prob)
        if prob.status == cp.OPTIMAL and all(v.value is not None for v in pos_vars):
            mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
            if mn < -1e-8 and mp > 1e-8:
                return True, float(np.sqrt(gamma_sq.value)), {"max_lmi_eig": mn, "min_pd_eig": mp}
    except Exception:
        pass
    return False, None, None


if __name__ == "__main__":
    t0 = time.time()
    A1 = np.array([[-2.0, 0.0], [0.0, -0.9]])
    Ah1 = np.array([[-1.0, 0.0], [-1.0, -1.0]])
    ok3, nodv3, cert3 = solve_gkyp_stability(2, 5.0666, mu=0.1, order=3, mode="gkyp",
                                             model_mats=(A1, Ah1), return_cert=True, verify_pointwise=True)
    print(f"[Smoke Test] GKYP Thm.1 (p=3, mu=0.1, h=5.0666s): ok={ok3}, NoDV={nodv3}, cert={cert3} ({time.time()-t0:.2f}s)")
