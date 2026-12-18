import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import sys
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
    map_AB_ellipsoid_to_ABK,
    compute_eigenvalue_margins,
    verify_strict_definite,
    count_scalar_vars,
    has_active_mosek,
    solve_sdp,
    solve_gkyp_stability,
    solve_sampled_data_cor1,
    synthesize_gkyp_hinf,
    certify_finsler_gkyp_brl,
    _solve_thm2_feas_cap_with_scaling,
)


# ============================================================================
# BASELINE: EXACT BERBERICH ET AL. (2021, THEOREMS 4 & 5)
# ============================================================================

def solve_berberich_thm4(n, h_bar, model_mats=None, data_ellipsoid_inv=None, eps_tol=1e-6, return_PR=False, return_cert=False):
    P1 = cp.Variable((n, n), symmetric=True)
    R = cp.Variable((n, n), symmetric=True)
    P2 = cp.Variable((n, n))
    P3 = cp.Variable((n, n))
    pos_vars = [P1, R]
    constraints = [P1 >> eps_tol * np.eye(n), R >> eps_tol * np.eye(n)]

    if data_ellipsoid_inv is None:
        Ac, Ahc = model_mats
    else:
        Zc_T, A_inv, Q_mat = data_ellipsoid_inv
        Ac, Ahc = Zc_T[:, :n], Zc_T[:, n:2 * n]
        ev, evec = la.eigh(0.5 * (Q_mat + Q_mat.T))
        Q_half = evec @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ evec.T

    Asum = Ac + Ahc
    M10_11 = P2.T @ Asum + Asum.T @ P2
    M10_12 = P1 - P2.T + Asum.T @ P3
    M10_22 = -P3 - P3.T + h_bar * R
    M10 = cp.bmat([[M10_11, M10_12], [M10_12.T, M10_22]])

    M11_13 = -h_bar * (P2.T @ Ahc)
    M11_23 = -h_bar * (P3.T @ Ahc)
    M11 = cp.bmat([
        [M10_11, M10_12, M11_13],
        [M10_12.T, -P3 - P3.T, M11_23],
        [M11_13.T, M11_23.T, -h_bar * R]
    ])

    lmi_exprs = []
    if data_ellipsoid_inv is None:
        constraints += [M10 << -eps_tol * np.eye(2 * n), M11 << -eps_tol * np.eye(3 * n)]
        lmi_exprs += [M10, M11]
    else:
        lam1 = cp.Variable(pos=True)
        lam2 = cp.Variable(pos=True)
        Gz10 = np.block([[np.eye(n), np.zeros((n, n))], [np.eye(n), np.zeros((n, n))]])
        Left10 = cp.vstack([P2.T @ Q_half, P3.T @ Q_half])
        LMI10 = cp.bmat([[M10 + lam1 * (Gz10.T @ A_inv @ Gz10), Left10], [Left10.T, -lam1 * np.eye(n)]])
        Gz11 = np.block([[np.eye(n), np.zeros((n, n)), np.zeros((n, n))], [np.eye(n), np.zeros((n, n)), -h_bar * np.eye(n)]])
        Left11 = cp.vstack([P2.T @ Q_half, P3.T @ Q_half, np.zeros((n, n))])
        LMI11 = cp.bmat([[M11 + lam2 * (Gz11.T @ A_inv @ Gz11), Left11], [Left11.T, -lam2 * np.eye(n)]])
        constraints += [LMI10 << -eps_tol * np.eye(LMI10.shape[0]), LMI11 << -eps_tol * np.eye(LMI11.shape[0])]
        lmi_exprs += [LMI10, LMI11]

    prob = cp.Problem(cp.Minimize(0), constraints)
    try:
        solve_sdp(prob)
        if prob.status == cp.OPTIMAL:
            mn, mp = compute_eigenvalue_margins([e.value for e in lmi_exprs], [v.value for v in pos_vars])
            if mn < -1e-8 and mp > 1e-8:
                if return_PR:
                    return True, 0.5 * (P1.value + P1.value.T), 0.5 * (R.value + R.value.T)
                if return_cert:
                    return True, {"max_lmi_eig": mn, "min_pd_eig": mp}
                return True
    except Exception:
        pass
    if return_PR:
        return False, None, None
    if return_cert:
        return False, None
    return False


def solve_berberich_thm5_step(n, m, h_bar, Pc, Q1_fixed, R_fixed, eps_tol=1e-6):
    sc = float(np.trace(Q1_fixed)) / n
    Q1_s = Q1_fixed / sc
    R_s = R_fixed * sc
    R_inv_s = 0.5 * (la.inv(R_s) + la.inv(R_s).T)
    Q2 = cp.Variable((n, n))
    Q3 = cp.Variable((n, n))
    K_v = cp.Variable((m, n))
    lt1 = cp.Variable(pos=True)
    lt2 = cp.Variable(pos=True)
    Qc, Sc, Rc = Pc[:n + m, :n + m], Pc[:n + m, n + m:], Pc[n + m:, n + m:]
    z = np.zeros((n, n))
    QF15 = cp.bmat([[Q2.T, -Q2.T, Q2.T @ R_s], [Q3.T, -Q3.T, Q3.T @ R_s], [z, z, -(1.0 / (2.0 * h_bar)) * R_s]])
    C0_Rc_C0 = np.block([[z, z, z], [z, Rc, z], [z, z, z]])
    C0_ScT = np.vstack([np.zeros((n, n + m)), Sc.T, np.zeros((n, n + m))])
    QR_H15 = cp.bmat([[Q1_s, Q1_s @ K_v.T], [np.zeros((n, n)), np.zeros((n, m))], [np.zeros((n, n)), np.zeros((n, m))]])
    LMI15 = cp.bmat([[QF15 + QF15.T + lt1 * C0_Rc_C0, QR_H15 + lt1 * C0_ScT], [(QR_H15 + lt1 * C0_ScT).T, lt1 * Qc]])

    QF16 = cp.bmat([[Q2.T, -Q2.T, z], [Q3.T, -Q3.T, z], [z, z, -0.5 * h_bar * R_inv_s]])
    QRb_H16 = cp.bmat([[Q1_s, Q1_s @ K_v.T], [np.zeros((n, n)), np.zeros((n, m))], [np.zeros((n, n)), -h_bar * R_inv_s @ K_v.T]])
    LMI16 = cp.bmat([[QF16 + QF16.T + lt2 * C0_Rc_C0, QRb_H16 + lt2 * C0_ScT], [(QRb_H16 + lt2 * C0_ScT).T, lt2 * Qc]])

    prob = cp.Problem(cp.Minimize(0), [
        Q3 + Q3.T >> eps_tol * np.eye(n),
        LMI15 << -eps_tol * np.eye(LMI15.shape[0]),
        LMI16 << -eps_tol * np.eye(LMI16.shape[0]),
    ])
    try:
        solve_sdp(prob)
        if prob.status == cp.OPTIMAL and verify_strict_definite([LMI15.value, LMI16.value], [(Q3 + Q3.T).value], tol=1e-8):
            return True, np.array(K_v.value)
    except Exception:
        pass
    return False, None


def run_berberich_gradual_bmi(Xdot_n, W0_AB, d_bar, K_init, h_ceil=250.0):
    n, m = 2, 1
    N_pts = W0_AB.shape[1]
    Zc, Am, Qm = build_matrix_ellipsoid(Xdot_n, W0_AB, (d_bar ** 2) * N_pts * np.eye(n))
    Pc = np.block([[-W0_AB @ W0_AB.T, W0_AB @ Xdot_n.T],
                   [Xdot_n @ W0_AB.T, (d_bar ** 2) * N_pts * np.eye(n) - Xdot_n @ Xdot_n.T]])
    Pc = 0.5 * (Pc + Pc.T)

    K_c = K_init.copy()
    h_c, dh = 0.5, 0.1
    best_h, best_K = 0.5, K_c.copy()
    for _ in range(600):
        if h_c > h_ceil:
            h_c = h_ceil
        ok4, P1v, Rv = solve_berberich_thm4(n, h_c, data_ellipsoid_inv=map_AB_ellipsoid_to_ABK(Zc, Am, Qm, K_c), return_PR=True)
        if not ok4:
            h_c = max(0.05, h_c - dh)
            dh *= 0.5
            if dh < 0.005:
                break
            continue
        if h_c > best_h:
            best_h, best_K = h_c, K_c.copy()
        if best_h >= h_ceil - 1e-6:
            break
        Q1v = 0.5 * (la.inv(P1v) + la.inv(P1v).T)
        h_next = min(h_ceil, h_c + dh)
        ok5, Kn = solve_berberich_thm5_step(n, m, h_next, Pc, Q1v, Rv)
        if ok5:
            K_c = Kn; h_c = h_next; dh = min(2.0, dh * 1.08)
        else:
            ok5_s, Kn_s = solve_berberich_thm5_step(n, m, h_c, Pc, Q1v, Rv)
            if ok5_s and np.linalg.norm(Kn_s - K_c) > 1e-3:
                K_c = Kn_s
            else:
                dh *= 0.5
                if dh < 0.005:
                    break
    ell_f = map_AB_ellipsoid_to_ABK(Zc, Am, Qm, best_K)
    lo_f = 0.05
    hi_f = min(h_ceil, max(best_h * 1.15, 1.0))
    while hi_f < h_ceil and solve_berberich_thm4(n, hi_f, data_ellipsoid_inv=ell_f):
        lo_f = hi_f
        hi_f = min(h_ceil, hi_f * 1.5)
    if solve_berberich_thm4(n, hi_f, data_ellipsoid_inv=ell_f):
        lo_f = hi_f
    else:
        for _ in range(18):
            mid_f = 0.5 * (lo_f + hi_f)
            if solve_berberich_thm4(n, mid_f, data_ellipsoid_inv=ell_f):
                lo_f = mid_f
            else:
                hi_f = mid_f
    lo_4d = np.floor(lo_f * 10000.0 + 1e-9) / 10000.0
    while lo_4d > 0.05 and not solve_berberich_thm4(n, lo_4d, data_ellipsoid_inv=ell_f):
        lo_4d = round(lo_4d - 1e-4, 4)
    return float(lo_4d), best_K


def find_zero_delay_unstable_witness(n, data_ellipsoid_inv):
    if data_ellipsoid_inv is None:
        return None
    Zc_T, A_inv, Q_mat = data_ellipsoid_inv
    if Zc_T.shape[1] != 2 * n:
        return None
    S_sum = np.vstack([np.eye(n), np.eye(n)])
    Asum_c = Zc_T @ S_sum
    ev_q, U_q = la.eigh(0.5 * (Q_mat + Q_mat.T))
    Q_half = U_q @ np.diag(np.sqrt(np.maximum(ev_q, 0.0))) @ U_q.T
    ev_a, U_a = la.eigh(0.5 * (A_inv + A_inv.T))
    A_inv_half = U_a @ np.diag(np.sqrt(np.maximum(ev_a, 0.0))) @ U_a.T
    H_sum = A_inv_half @ S_sum
    U_h, s_h, Vt_h = la.svd(H_sum, full_matrices=False)
    U_polar = U_h @ Vt_h
    G_sum = Vt_h.T @ np.diag(s_h) @ Vt_h

    best_re = float(np.max(np.real(la.eigvals(Asum_c))))
    best_Delta = np.zeros((n, n))
    if n == 2:
        angles = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
        for th1 in angles:
            u = np.array([[np.cos(th1)], [np.sin(th1)]])
            for th2 in angles:
                v = np.array([[np.cos(th2), np.sin(th2)]])
                D_try = 0.999 * (u @ v)
                re_val = float(np.max(np.real(la.eigvals(Asum_c + Q_half @ D_try @ G_sum))))
                if re_val > best_re:
                    best_re = re_val; best_Delta = D_try
    if best_re > 1e-6:
        Ups_T = best_Delta @ U_polar.T
        Zw_T = Zc_T + Q_half @ Ups_T @ A_inv_half
        A_mat = la.inv(0.5 * (A_inv + A_inv.T))
        diff = (Zw_T - Zc_T).T
        min_ell_margin = float(np.min(la.eigvalsh(0.5 * ((Q_mat - diff.T @ A_mat @ diff) + (Q_mat - diff.T @ A_mat @ diff).T))))
        if min_ell_margin >= -1e-10:
            return {
                "status": "certified_infeasible_zero_delay_unstable_plant",
                "witness_max_real_eig_A_plus_Ah": round(best_re, 6),
                "witness_ellipsoid_min_eig_margin": min_ell_margin,
                "Z_witness_T": np.round(Zw_T, 6).tolist(),
            }
    return None


def bisect_worker(task):
    tag, fn_kind, kwargs, lo, hi, tol = task
    t0 = time.time()
    if fn_kind == "berberich":
        fn = lambda h: solve_berberich_thm4(kwargs["n"], h, model_mats=kwargs.get("model_mats"),
                                            data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"))
        nodv = 2 * (kwargs["n"] * (kwargs["n"] + 1) // 2) + 2 * (kwargs["n"] ** 2) + (2 if kwargs.get("data_ellipsoid_inv") else 0)
    elif fn_kind == "cor1":
        fn = lambda h: solve_sampled_data_cor1(kwargs["n"], h, order=kwargs["order"],
                                               model_mats=kwargs.get("model_mats"),
                                               data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"))
        _, nodv = solve_sampled_data_cor1(kwargs["n"], max(lo, 0.2), order=kwargs["order"],
                                          model_mats=kwargs.get("model_mats"),
                                          data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"), return_nodv=True)
    else:
        fn = lambda h: solve_gkyp_stability(kwargs["n"], h, mu=kwargs.get("mu"), order=kwargs["order"],
                                            mode=kwargs.get("mode", "gkyp"),
                                            model_mats=kwargs.get("model_mats"),
                                            data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"))
        _, nodv = solve_gkyp_stability(kwargs["n"], max(lo, 0.2), mu=kwargs.get("mu"), order=kwargs["order"],
                                       mode=kwargs.get("mode", "gkyp"),
                                       model_mats=kwargs.get("model_mats"),
                                       data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"), return_nodv=True)

    wit = find_zero_delay_unstable_witness(kwargs["n"], kwargs.get("data_ellipsoid_inv")) if fn_kind == "gkyp" else None
    if wit is not None:
        return tag, 0.0, nodv, round(time.time() - t0, 2), wit

    feasible_lo = None
    for h_probe in [lo, 0.15, 0.30, 0.02]:
        if 0.0 < h_probe < hi and fn(h_probe):
            feasible_lo = h_probe
            break

    if feasible_lo is None:
        if fn_kind == "gkyp":
            p1_out = solve_gkyp_stability(kwargs["n"], lo, mu=kwargs.get("mu"), order=kwargs["order"],
                                          mode=kwargs.get("mode", "gkyp"),
                                          model_mats=kwargs.get("model_mats"),
                                          data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"),
                                          phase1_mode=True, return_cert=True)
            if len(p1_out) == 4:
                st_p1, s_p1, dsum, dpack = p1_out
            else:
                st_p1, s_p1 = p1_out
                dsum, dpack = None, None
            cert = {
                "status": "certified_infeasible_at_0.05" if (s_p1 is not None and s_p1 > 0) else "unresolved_at_0.05",
                "phase1_status": st_p1,
                "farkas_slack_at_0.05": round(s_p1, 6) if s_p1 is not None else None,
                "dual_certificate": dsum,
                "_dual_raw_pack": dpack,
            }
        else:
            cert = {"status": "infeasible_at_0.05"}
        return tag, 0.0, nodv, round(time.time() - t0, 2), cert

    lo = feasible_lo
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if fn(mid):
            lo = mid
        else:
            hi = mid

    lo_4d = np.floor(lo * 10000.0 + 1e-9) / 10000.0
    while lo_4d > 0.01 and not fn(lo_4d):
        lo_4d = round(lo_4d - 1e-4, 4)
    cert = {"status": "optimal", "verified_h_bar": round(float(lo_4d), 4)}
    if fn_kind == "gkyp":
        _, _, c_lo = solve_gkyp_stability(kwargs["n"], round(float(lo_4d), 4), mu=kwargs.get("mu"),
                                          order=kwargs["order"], mode=kwargs.get("mode", "gkyp"),
                                          model_mats=kwargs.get("model_mats"),
                                          data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"),
                                          return_cert=True,
                                          verify_pointwise=(kwargs.get("model_mats") is not None))
        cert.update(c_lo)
    elif fn_kind == "cor1":
        _, _, c_lo = solve_sampled_data_cor1(kwargs["n"], round(float(lo_4d), 4), order=kwargs["order"],
                                             model_mats=kwargs.get("model_mats"),
                                             data_ellipsoid_inv=kwargs.get("data_ellipsoid_inv"), return_cert=True)
        cert.update(c_lo)
    return tag, round(float(lo_4d), 4), nodv, round(time.time() - t0, 2), cert


def synth_paired_worker(task):
    seed, d_bar, Atr, Btr, K_init, Xdot_n, W0_AB = task
    N_pts = W0_AB.shape[1]
    Zc_AB, Amat_AB, Qmat_AB = build_matrix_ellipsoid(Xdot_n, W0_AB, (d_bar ** 2) * N_pts * np.eye(2))
    h_syn_ceil = 250.0
    h_cor1_ceil = 350.0

    # 1) Berberich et al. (2021) Theorem 4+5 gradual-h alternating BMI synthesis (with K_init, ceiling 250 s):
    h_b_syn, K_b = run_berberich_gradual_bmi(Xdot_n, W0_AB, d_bar, K_init, h_ceil=h_syn_ceil)
    ell_Kb = map_AB_ellipsoid_to_ABK(Zc_AB, Amat_AB, Qmat_AB, K_b)
    _, berb_thm4_cert = solve_berberich_thm4(2, h_b_syn, data_ellipsoid_inv=ell_Kb, return_cert=True)

    lo_bc = h_b_syn
    hi_bc = min(h_cor1_ceil, max(h_b_syn * 1.5, 10.0))
    while hi_bc < h_cor1_ceil and solve_sampled_data_cor1(2, hi_bc, order=2, data_ellipsoid_inv=ell_Kb):
        lo_bc = hi_bc
        hi_bc = min(h_cor1_ceil, hi_bc * 1.5)
    if solve_sampled_data_cor1(2, hi_bc, order=2, data_ellipsoid_inv=ell_Kb):
        lo_bc = hi_bc
    else:
        for _ in range(18):
            mid_bc = 0.5 * (lo_bc + hi_bc)
            if solve_sampled_data_cor1(2, mid_bc, order=2, data_ellipsoid_inv=ell_Kb):
                lo_bc = mid_bc
            else:
                hi_bc = mid_bc
    h_b_cor1 = float(np.floor(lo_bc * 10000.0 + 1e-9) / 10000.0)
    while h_b_cor1 > h_b_syn and not solve_sampled_data_cor1(2, h_b_cor1, order=2, data_ellipsoid_inv=ell_Kb):
        h_b_cor1 = round(h_b_cor1 - 1e-4, 4)
    _, _, berb_cor1_cert = solve_sampled_data_cor1(2, h_b_cor1, order=2, data_ellipsoid_inv=ell_Kb, return_cert=True)

    # 2) Proposed Theorem 2 convex SDP outer bisection (no K_init, matched 250 s synthesis ceiling):
    best_Kp = K_init.copy()
    best_p_cert = None
    ok_0, Kd_0, _, c_0 = synthesize_gkyp_hinf(
        2, 1, 0.2, (Zc_AB, Amat_AB, Qmat_AB), order=2,
        sawtooth="looped", ctrl_mode="delayed_input", has_Ah=False,
        eps1=1.0, eps2=0.0, return_cert=True
    )
    if ok_0:
        best_Kp = Kd_0["Kh"]
        best_p_cert = c_0
    lo_s, hi_s = 0.2, h_syn_ceil
    if synthesize_gkyp_hinf(
        2, 1, hi_s, (Zc_AB, Amat_AB, Qmat_AB), order=2,
        sawtooth="looped", ctrl_mode="delayed_input", has_Ah=False,
        eps1=max(1.0, 0.4 * hi_s), eps2=0.0
    )[0]:
        ok_hi, Kd_hi, _, c_hi = synthesize_gkyp_hinf(
            2, 1, hi_s, (Zc_AB, Amat_AB, Qmat_AB), order=2,
            sawtooth="looped", ctrl_mode="delayed_input", has_Ah=False,
            eps1=max(1.0, 0.4 * hi_s), eps2=0.0, return_cert=True
        )
        if ok_hi:
            lo_s = hi_s; best_Kp = Kd_hi["Kh"]; best_p_cert = c_hi
    else:
        for _ in range(18):
            mid_s = 0.5 * (lo_s + hi_s)
            ok_s, Kd_s, _, c_s = synthesize_gkyp_hinf(
                2, 1, mid_s, (Zc_AB, Amat_AB, Qmat_AB), order=2,
                sawtooth="looped", ctrl_mode="delayed_input", has_Ah=False,
                eps1=max(1.0, 0.4 * mid_s), eps2=0.0, return_cert=True
            )
            if ok_s:
                lo_s = mid_s
                best_Kp = Kd_s["Kh"]
                best_p_cert = c_s
            else:
                hi_s = mid_s
    h_p_syn = round(float(lo_s), 4)
    ell_Kp = map_AB_ellipsoid_to_ABK(Zc_AB, Amat_AB, Qmat_AB, best_Kp)
    lo_pt4, hi_pt4 = 0.05, min(h_syn_ceil, max(h_p_syn * 1.2, 1.0))
    for _ in range(18):
        mid_pt4 = 0.5 * (lo_pt4 + hi_pt4)
        if solve_berberich_thm4(2, mid_pt4, data_ellipsoid_inv=ell_Kp):
            lo_pt4 = mid_pt4
        else:
            hi_pt4 = mid_pt4
    h_p_thm4 = round(float(lo_pt4), 4)

    lo_pc = h_p_syn
    hi_pc = min(h_cor1_ceil, max(h_p_syn * 1.5, 10.0))
    while hi_pc < h_cor1_ceil and solve_sampled_data_cor1(2, hi_pc, order=2, data_ellipsoid_inv=ell_Kp):
        lo_pc = hi_pc
        hi_pc = min(h_cor1_ceil, hi_pc * 1.5)
    if solve_sampled_data_cor1(2, hi_pc, order=2, data_ellipsoid_inv=ell_Kp):
        lo_pc = hi_pc
    else:
        for _ in range(18):
            mid_pc = 0.5 * (lo_pc + hi_pc)
            if solve_sampled_data_cor1(2, mid_pc, order=2, data_ellipsoid_inv=ell_Kp):
                lo_pc = mid_pc
            else:
                hi_pc = mid_pc
    h_p_cor1 = float(np.floor(lo_pc * 10000.0 + 1e-9) / 10000.0)
    while h_p_cor1 > h_p_syn and not solve_sampled_data_cor1(2, h_p_cor1, order=2, data_ellipsoid_inv=ell_Kp):
        h_p_cor1 = round(h_p_cor1 - 1e-4, 4)
    _, _, prop_cor1_cert = solve_sampled_data_cor1(2, h_p_cor1, order=2, data_ellipsoid_inv=ell_Kp, return_cert=True)

    def decay_metrics(K_mat, h_eval):
        alpha_ct = float(-np.max(np.real(la.eigvals(Atr + Btr @ K_mat))))
        M_zoh = la.expm(np.block([[Atr, Btr @ K_mat], [np.zeros((2, 4))]]) * h_eval)
        Phi = M_zoh[:2, :2] + M_zoh[:2, 2:]
        rho = float(np.max(np.abs(la.eigvals(Phi))))
        alpha_per = float(-np.log(rho) / h_eval) if (0 < rho < 1.0) else 0.0
        Ts_ct = float(-np.log(0.02) / alpha_ct) if alpha_ct > 0 else np.inf
        return round(alpha_ct, 4), round(alpha_per, 4), round(Ts_ct, 2)

    act_b, aper_b, ts_b = decay_metrics(K_b, h_b_cor1)
    act_p, aper_p, ts_p = decay_metrics(best_Kp, h_p_cor1)
    return seed, d_bar, {
        "rng_seed": 1000 + seed,
        "berb_h_syn_thm4": round(h_b_syn, 4),
        "berb_h_cert_cor1": round(h_b_cor1, 4),
        "berb_K": np.round(K_b, 6).tolist(),
        "berb_thm4_postcheck": berb_thm4_cert,
        "berb_cor1_postcheck": {"max_lmi_eig": berb_cor1_cert.get("max_lmi_eig"), "min_pd_eig": berb_cor1_cert.get("min_pd_eig")},
        "berb_alpha_ct": act_b,
        "berb_alpha_per": aper_b,
        "berb_Ts_2pct": ts_b,
        "prop_h_syn_thm2": h_p_syn,
        "prop_h_cert_thm4": h_p_thm4,
        "prop_h_cert_cor1": round(h_p_cor1, 4),
        "prop_K": np.round(best_Kp, 6).tolist(),
        "prop_thm2_postcheck": {"max_lmi_eig": best_p_cert.get("max_lmi_eig") if best_p_cert else None,
                                "min_pd_eig": best_p_cert.get("min_pd_eig") if best_p_cert else None},
        "prop_cor1_postcheck": {"max_lmi_eig": prop_cor1_cert.get("max_lmi_eig"), "min_pd_eig": prop_cor1_cert.get("min_pd_eig")},
        "prop_alpha_ct": act_p,
        "prop_alpha_per": aper_p,
        "prop_Ts_2pct": ts_p,
    }


def worker_b3_fair_grid(args):
    label, ord_v, fixed_P, h_ms, eps_grid, ellip_br, Bw_br, Cz_br, Czh_br, Dzu_br, Dzw_br = args
    best_ok, best_Kh, best_gam, best_cert = False, None, np.inf, None
    farkas_by_eps = {}
    dual_by_eps = {}
    dual_raw_by_eps = {}
    nodv_last = 0
    for ep in eps_grid:
        ok_br, Kd_br, gam_br, cert_br = synthesize_gkyp_hinf(
            4, 2, h_ms / 1000.0, ellip_br, mu=0.5, order=ord_v, fixed_P=fixed_P,
            ctrl_mode="delayed_input", has_Ah=False, eps1=ep, eps2=0.0,
            Bw=Bw_br, Cz=Cz_br, Czh=Czh_br, Dzu=Dzu_br, Dzw=Dzw_br,
            return_cert=True, verify_dual_infeas=True
        )
        nodv_last = cert_br.get("nodv", 0)
        farkas_by_eps[str(ep)] = cert_br.get("farkas_slack")
        if cert_br.get("dual_certificate") is not None:
            dual_by_eps[str(ep)] = cert_br["dual_certificate"]
        if cert_br.get("_dual_raw_pack") is not None:
            dual_raw_by_eps[str(ep)] = cert_br.pop("_dual_raw_pack")
        else:
            cert_br.pop("_dual_raw_pack", None)
        if ok_br and gam_br < best_gam:
            best_ok, best_Kh, best_gam, best_cert = True, Kd_br["Kh"], gam_br, cert_br

    if best_ok:
        best_cert["eps1_grid_tested"] = eps_grid
        gam_finsler = None
        # Common Remark 4 order-2 Finsler-GKYP Bounded-Real re-certification applied to ALL THREE controller families:
        ok_f, gf, cf = certify_finsler_gkyp_brl(
            4, 2, h_ms / 1000.0, ellip_br, best_Kh, mu=0.5, order=2,
            Bw=Bw_br, Cz=Cz_br, Czh=Czh_br, Dzu=Dzu_br, Dzw=Dzw_br
        )
        if ok_f:
            gam_finsler = round(gf, 4)
            best_cert["finsler_gkyp_brl_gamma"] = gam_finsler
            best_cert["finsler_gkyp_brl_margins"] = cf
        return label, h_ms, True, best_gam, gam_finsler, best_Kh.tolist(), best_cert

    min_farkas = min([v for v in farkas_by_eps.values() if v is not None], default=None)
    all_dual_verified = bool(dual_by_eps) and all(d.get("dual_verified", False) for d in dual_by_eps.values())
    min_dual_lb = min([d.get("dual_lower_bound", 0.0) for d in dual_by_eps.values()], default=None)
    max_adj_res = max([d.get("adjoint_residual_inf", np.inf) for d in dual_by_eps.values()], default=None)
    return label, h_ms, False, None, None, None, {
        "status": "dual_certified_infeasible_all_eps1" if all_dual_verified else (
            "certified_infeasible_all_eps1" if (min_farkas is not None and min_farkas > 1e-6) else "infeasible_all_eps1"
        ),
        "eps1_grid_tested": eps_grid,
        "farkas_slacks_by_eps1": farkas_by_eps,
        "min_farkas_slack_across_grid": min_farkas,
        "dual_verified_all_eps1": all_dual_verified,
        "min_dual_lower_bound_across_grid": min_dual_lb,
        "max_adjoint_residual_inf_across_grid": max_adj_res,
        "dual_certificates_by_eps1": dual_by_eps,
        "_dual_raw_by_eps1": dual_raw_by_eps,
        "nodv": nodv_last,
    }


if __name__ == "__main__":
    t_main = time.time()
    resume_mode = ("--resume" in sys.argv)
    n_workers = min(8, os.cpu_count() or 4)
    solver_name = "MOSEK" if has_active_mosek() else "CLARABEL"
    out_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_results.json")
    print(f"Running unified GKYP/Bezier-Legendre suite on {n_workers} CPU workers [solver={solver_name}, resume={resume_mode}]...", flush=True)

    results = {
        "solver": solver_name,
        "benchmark1_noiseless": {},
        "benchmark1_datadriven_deriv_vs_integral": {},
        "benchmark1_window_sweep": {},
        "benchmark2_berberich_mc": {},
        "benchmark2_synthesis": {},
        "benchmark3_batch_reactor": {},
    }
    if resume_mode and os.path.exists(out_json):
        with open(out_json) as f:
            prev = json.load(f)
        for k in results:
            if k in prev and prev[k]:
                results[k] = prev[k]

    def _save_progress():
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

    A1 = np.array([[-2.0, 0.0], [0.0, -0.9]])
    Ah1 = np.array([[-1.0, 0.0], [-1.0, -1.0]])

    # ------------------------------------------------------------------------
    # PART 1: Benchmark 1 Model-Based / Noiseless-Data Equivalence (Table 1)
    # ------------------------------------------------------------------------
    if not results["benchmark1_noiseless"]:
        print("\nPart 1: Benchmark 1 Model-Based / Noiseless-Data GKYP & Bezier-Legendre Analysis...", flush=True)
        tasks_p1 = []
        for mu_val in [0.1, 0.2, 0.5, 0.8, None]:
            mu_s = str(mu_val)
            tasks_p1.append((f"Jensen_p0|mu={mu_s}", "gkyp", {"n": 2, "mu": mu_val, "order": 0, "mode": "bernstein", "model_mats": (A1, Ah1)}, 0.5, 4.0, 2e-4))
            tasks_p1.append((f"GKYP_p2|mu={mu_s}", "gkyp", {"n": 2, "mu": mu_val, "order": 2, "mode": "gkyp", "model_mats": (A1, Ah1)}, 1.5, 5.3, 2e-4))
            if mu_val is not None:
                tasks_p1.append((f"Bernstein_p2|mu={mu_s}", "gkyp", {"n": 2, "mu": mu_val, "order": 2, "mode": "bernstein", "model_mats": (A1, Ah1)}, 1.5, 5.3, 2e-4))
                tasks_p1.append((f"Bernstein_p3|mu={mu_s}", "gkyp", {"n": 2, "mu": mu_val, "order": 3, "mode": "bernstein", "model_mats": (A1, Ah1)}, 1.5, 5.4, 2e-4))
                tasks_p1.append((f"GKYP_p3|mu={mu_s}", "gkyp", {"n": 2, "mu": mu_val, "order": 3, "mode": "gkyp", "model_mats": (A1, Ah1)}, 2.0, 5.5, 2e-4))

        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            for tag, val, nodv, dt_s, cert in ex.map(bisect_worker, tasks_p1):
                results["benchmark1_noiseless"][tag] = {"h_bar": val, "nodv": nodv, "time_s": dt_s, "certificate": cert}
                pw_str = f", pw={cert.get('pointwise_200_max_true_vdot_eig', 0.0):.2e}" if "pointwise_200_max_true_vdot_eig" in cert else ""
                print(f"  [B1-Noiseless] {tag:24s} -> h_bar={val:.4f} (NoDV={nodv:4d}{pw_str})", flush=True)
        _save_progress()

    # ------------------------------------------------------------------------
    # PART 2: Benchmark 1 Sensor-Noise Study & Matched Step/Window Sweep!
    # ------------------------------------------------------------------------
    if not results["benchmark1_datadriven_deriv_vs_integral"]:
        print("\nPart 2: Benchmark 1 Sensor-Noise Study & Matched Step/Window Sweep...", flush=True)
        rng_b1 = np.random.default_rng(123)
        dt_sim = 0.001
        h_exp1 = 0.5
        d_steps1 = int(round(h_exp1 / dt_sim))
        M_win1 = 80
        win_steps1 = 200
        tot_steps1 = d_steps1 + M_win1 * win_steps1 + 220
        x_tr1 = np.zeros((2, tot_steps1 + 1))
        theta_init = (np.arange(d_steps1 + 1) - d_steps1) * dt_sim
        x_tr1[:, :d_steps1 + 1] = np.vstack([np.cos(2.0 * theta_init), -np.sin(3.0 * theta_init)])
        t_grid1 = (np.arange(tot_steps1 + 1) - d_steps1) * dt_sim
        f_exc1 = 2.0 * np.vstack([
            np.sin(1.7 * t_grid1) + np.cos(4.3 * t_grid1) + 0.8 * np.sin(9.1 * t_grid1),
            np.cos(2.3 * t_grid1) - np.sin(5.7 * t_grid1) + 0.8 * np.cos(8.3 * t_grid1)
        ])
        for s_i in range(d_steps1, tot_steps1):
            xd1 = A1 @ x_tr1[:, s_i] + Ah1 @ x_tr1[:, s_i - d_steps1] + f_exc1[:, s_i]
            xm = x_tr1[:, s_i] + 0.5 * dt_sim * xd1
            xh_mid = 0.5 * (x_tr1[:, s_i - d_steps1] + x_tr1[:, s_i + 1 - d_steps1])
            f_mid_s = 0.5 * (f_exc1[:, s_i] + f_exc1[:, s_i + 1])
            xd2 = A1 @ xm + Ah1 @ xh_mid + f_mid_s
            x_tr1[:, s_i + 1] = x_tr1[:, s_i] + dt_sim * xd2

        # Analytic bounds on user-prescribed initial history phi(theta) = [cos(2*theta), -sin(3*theta)]^T
        # and user-prescribed excitation f_exc1(t) on each 1 ms sub-cell:
        f_dot1 = 2.0 * np.vstack([
            1.7 * np.cos(1.7 * t_grid1) - 4.3 * np.sin(4.3 * t_grid1) + 0.8 * 9.1 * np.cos(9.1 * t_grid1),
            -2.3 * np.sin(2.3 * t_grid1) - 5.7 * np.cos(5.7 * t_grid1) - 0.8 * 8.3 * np.sin(8.3 * t_grid1)
        ])
        f_ddot1 = 2.0 * np.vstack([
            -(1.7 ** 2) * np.sin(1.7 * t_grid1) - (4.3 ** 2) * np.cos(4.3 * t_grid1) - 0.8 * (9.1 ** 2) * np.sin(9.1 * t_grid1),
            -(2.3 ** 2) * np.cos(2.3 * t_grid1) + (5.7 ** 2) * np.sin(5.7 * t_grid1) - 0.8 * (8.3 ** 2) * np.cos(8.3 * t_grid1)
        ])
        # Safe continuous sub-cell upper bounds via endpoint max + half-step Lipschitz margin:
        f_lip1 = 2.0 * np.sqrt((1.7 + 4.3 + 7.28) ** 2 + (2.3 + 5.7 + 6.64) ** 2)
        fdot_lip1 = 2.0 * np.sqrt((1.7**2 + 4.3**2 + 0.8*9.1**2) ** 2 + (2.3**2 + 5.7**2 + 0.8*8.3**2) ** 2)
        fddot_lip1 = 2.0 * np.sqrt((1.7**3 + 4.3**3 + 0.8*9.1**3) ** 2 + (2.3**3 + 5.7**3 + 0.8*8.3**3) ** 2)
        f_norms1 = np.linalg.norm(f_exc1, axis=0)
        fd_norms1 = np.linalg.norm(f_dot1, axis=0)
        fdd_norms1 = np.linalg.norm(f_ddot1, axis=0)
        f_cell_max1 = np.maximum(f_norms1[:-1], f_norms1[1:]) + 0.5 * dt_sim * f_lip1
        fdot_cell_max1 = np.maximum(fd_norms1[:-1], fd_norms1[1:]) + 0.5 * dt_sim * fdot_lip1
        fddot_cell_max1 = np.maximum(fdd_norms1[:-1], fdd_norms1[1:]) + 0.5 * dt_sim * fddot_lip1

        # Initial history phi(theta) = [cos(2*theta), -sin(3*theta)]^T on [-0.5, 0]: ||phi||<=sqrt(2), ||phi'||<=sqrt(13), ||phi''||<=sqrt(97)
        x_init_max1 = np.full(d_steps1, np.sqrt(2.0))
        xdot_init_max1 = np.full(d_steps1, np.sqrt(13.0))
        xddot_init_max1 = np.full(d_steps1, np.sqrt(97.0))

        # Prior plant-norm upper bounds ||A1||_2 = 2.0 <= 2.5, ||Ah1||_2 = 1.618 <= 2.5 (kappa = 5.0):
        kappa_A_b1, kappa_Ah_b1 = 2.5, 2.5

        ang1 = rng_b1.uniform(0, 2 * np.pi, size=tot_steps1 + 1)
        rad1 = np.sqrt(rng_b1.uniform(0, 1.0, size=tot_steps1 + 1))
        eta_unit1 = np.vstack([rad1 * np.cos(ang1), rad1 * np.sin(ang1)])

        def make_fd_and_int_ellipsoids(delta_ms, eta_bar):
            d_st = delta_ms
            dt_d = d_st * dt_sim
            Z_true_b1 = np.hstack([A1, Ah1])
            Y_cl = np.zeros((2, M_win1)); W_cl = np.zeros((4, M_win1))
            for m_i in range(M_win1):
                s0 = d_steps1 + m_i * win_steps1
                f_mid = 0.5 * (f_exc1[:, s0] + f_exc1[:, s0 + d_st])
                Y_cl[:, m_i] = (x_tr1[:, s0 + d_st] - x_tr1[:, s0]) / dt_d - f_mid
                w0 = np.concatenate([x_tr1[:, s0], x_tr1[:, s0 - d_steps1]])
                w1 = np.concatenate([x_tr1[:, s0 + d_st], x_tr1[:, s0 + d_st - d_steps1]])
                W_cl[:, m_i] = 0.5 * (w0 + w1)
            disc_err = float(np.max(np.linalg.norm(Y_cl - Z_true_b1 @ W_cl, axis=0)))

            x_meas = x_tr1 + eta_bar * eta_unit1
            w_tr = np.ones(d_st + 1) * dt_sim; w_tr[0] *= 0.5; w_tr[-1] *= 0.5
            Y1_int = np.zeros((2, M_win1)); W0_int = np.zeros((4, M_win1))
            Y1_fd = np.zeros((2, M_win1)); W0_fd = np.zeros((4, M_win1))
            win_ranges_int = []
            for m_i in range(M_win1):
                s0 = d_steps1 + m_i * win_steps1; s1 = s0 + d_st
                win_ranges_int.append((s0, s1))
                Y1_int[:, m_i] = (x_meas[:, s1] - x_meas[:, s0]) - (f_exc1[:, s0:s1 + 1] @ w_tr)
                W0_int[:, m_i] = np.concatenate([x_meas[:, s0:s1 + 1] @ w_tr, x_meas[:, s0 - d_steps1:s1 - d_steps1 + 1] @ w_tr])
                f_mid = 0.5 * (f_exc1[:, s0] + f_exc1[:, s1])
                Y1_fd[:, m_i] = (x_meas[:, s1] - x_meas[:, s0]) / dt_d - f_mid
                W0_fd[:, m_i] = 0.5 * (np.concatenate([x_meas[:, s0], x_meas[:, s0 - d_steps1]])
                                       + np.concatenate([x_meas[:, s1], x_meas[:, s1 - d_steps1]]))

            # 1) Integral-window ellipsoid via rigorous non-oracle Peano-kernel bound (dt_sub = 1 ms):
            dm_int, meta_int = compute_rigorous_window_residual_bounds(
                x_meas, dt_sim, win_ranges_int, kappa_A=kappa_A_b1, kappa_Ah=kappa_Ah_b1,
                eta_bar=eta_bar, dp_bar=0.0, delay_x_steps=d_steps1,
                x_init_cell_max=x_init_max1, xdot_init_cell_max=xdot_init_max1, xddot_init_cell_max=xddot_init_max1,
                f_cell_max=f_cell_max1, fdot_cell_max=fdot_cell_max1, fddot_cell_max=fddot_cell_max1,
            )
            true_res_int = np.linalg.norm(Y1_int - Z_true_b1 @ W0_int, axis=0)
            assert np.all(true_res_int <= dm_int + 1e-12), f"Containment check failed: {true_res_int.max()} > {dm_int.max()}"
            Zc_i, Am_i, Qm_i = build_matrix_ellipsoid(Y1_int, W0_int, float(np.sum(np.square(dm_int))) * np.eye(2))

            # 2) Midpoint FD baseline: mathematically a single-cell (dt_sub = dt_d) trapezoidal rule divided by dt_d!
            # Use the exact same non-oracle Peano-kernel bound on coarse grid of spacing dt_d (no E_true oracle!):
            dm_fd = np.zeros(M_win1)
            denom_fd = 1.0 - 0.5 * kappa_A_b1 * dt_d
            for m_i in range(M_win1):
                s0 = d_steps1 + m_i * win_steps1; s1 = s0 + d_st
                x_end = max(float(la.norm(x_meas[:, s0])), float(la.norm(x_meas[:, s1]))) + eta_bar
                xh_end = max(float(la.norm(x_meas[:, s0 - d_steps1])), float(la.norm(x_meas[:, s1 - d_steps1]))) + eta_bar
                f_loc = float(np.max(f_cell_max1[s0:s1]))
                fd_loc = float(np.max(fdot_cell_max1[s0:s1]))
                fdd_loc = float(np.max(fddot_cell_max1[s0:s1]))
                f_h_loc = float(np.max(f_cell_max1[s0 - d_steps1:s1 - d_steps1])) if s0 - d_steps1 >= d_steps1 else f_loc
                # Delayed interval [t_{s0-d_steps1}, t_{s1-d_steps1}] state & derivative envelope:
                Xh_fd = np.sqrt(2.0) if (s1 - d_steps1 <= d_steps1) else (
                    (xh_end + 0.5 * dt_d * (kappa_Ah_b1 * max(np.sqrt(2.0), xh_end * 1.5) + f_h_loc)) / denom_fd
                )
                Lh_fd = np.sqrt(13.0) if (s1 - d_steps1 <= d_steps1) else (
                    kappa_A_b1 * Xh_fd + kappa_Ah_b1 * max(np.sqrt(2.0), Xh_fd) + f_h_loc
                )
                X_fd = (x_end + 0.5 * dt_d * (kappa_Ah_b1 * Xh_fd + f_loc)) / denom_fd
                L_fd = kappa_A_b1 * X_fd + kappa_Ah_b1 * Xh_fd + f_loc
                q_x_fd = ((dt_d ** 3) / 12.0) * (kappa_A_b1 * L_fd + kappa_Ah_b1 * Lh_fd + fd_loc)
                q_xh_fd = ((dt_d ** 3) / 12.0) * (np.sqrt(97.0) if (s1 - d_steps1 <= d_steps1) else (kappa_A_b1 * Lh_fd + kappa_Ah_b1 * Lh_fd + fd_loc))
                eq_fd = (kappa_A_b1 * q_x_fd + kappa_Ah_b1 * q_xh_fd + ((dt_d ** 3) / 12.0) * fdd_loc) / dt_d
                dm_fd[m_i] = (2.0 / dt_d + kappa_A_b1 + kappa_Ah_b1) * eta_bar + eq_fd
            true_res_fd = np.linalg.norm(Y1_fd - Z_true_b1 @ W0_fd, axis=0)
            assert np.all(true_res_fd <= dm_fd + 1e-12), f"FD containment failed: {true_res_fd.max()} > {dm_fd.max()}"
            Zc_f, Am_f, Qm_f = build_matrix_ellipsoid(Y1_fd, W0_fd, float(np.sum(np.square(dm_fd))) * np.eye(2))
            return (Zc_f, la.inv(Am_f), Qm_f), (Zc_i, la.inv(Am_i), Qm_i), disc_err, meta_int

        tasks_b1_dd = []
        for eta_bar in [0.0, 0.001, 0.005, 0.01, 0.02]:
            ell_fd10 = make_fd_and_int_ellipsoids(10, eta_bar)[0]
            ell_int200 = make_fd_and_int_ellipsoids(200, eta_bar)[1]
            ell_fd100 = make_fd_and_int_ellipsoids(100, eta_bar)[0]
            ell_fd200 = make_fd_and_int_ellipsoids(200, eta_bar)[0]
            tasks_b1_dd.extend([
                (f"FD_10ms_Jensen_p0|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 0, "mode": "bernstein", "data_ellipsoid_inv": ell_fd10}, 0.05, 4.0, 2e-3),
                (f"FD_10ms_GKYP_p2|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "gkyp", "data_ellipsoid_inv": ell_fd10}, 0.05, 5.2, 2e-3),
                (f"FD_100ms_GKYP_p2|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "gkyp", "data_ellipsoid_inv": ell_fd100}, 0.05, 5.2, 2e-3),
                (f"FD_200ms_GKYP_p2|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "gkyp", "data_ellipsoid_inv": ell_fd200}, 0.05, 5.2, 2e-3),
                (f"Int_200ms_Jensen_p0|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 0, "mode": "bernstein", "data_ellipsoid_inv": ell_int200}, 0.05, 4.0, 2e-3),
                (f"Int_200ms_Bernstein_p2|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "bernstein", "data_ellipsoid_inv": ell_int200}, 0.05, 5.2, 2e-3),
                (f"Int_200ms_GKYP_p2|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "gkyp", "data_ellipsoid_inv": ell_int200}, 0.05, 5.2, 2e-3),
                (f"Int_200ms_GKYP_p3|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 3, "mode": "gkyp", "data_ellipsoid_inv": ell_int200}, 0.05, 5.3, 2e-3),
            ])

        sweep_meta = {}
        int_bound_meta = {}
        for delta_ms in [10, 50, 100, 200]:
            for eta_bar in [0.0, 0.005, 0.01, 0.02]:
                ef, ei, de, mi = make_fd_and_int_ellipsoids(delta_ms, eta_bar)
                sweep_meta[str(delta_ms)] = round(de, 5)
                if delta_ms == 200:
                    int_bound_meta[str(eta_bar)] = mi
                tasks_b1_dd.append((f"SWEEP_FD_{delta_ms}ms|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "gkyp", "data_ellipsoid_inv": ef}, 0.05, 5.2, 2e-3))
                tasks_b1_dd.append((f"SWEEP_Int_{delta_ms}ms|eta={eta_bar}", "gkyp", {"n": 2, "mu": 0.1, "order": 2, "mode": "gkyp", "data_ellipsoid_inv": ei}, 0.05, 5.2, 2e-3))

        results["benchmark1_window_sweep"]["fd_noiseless_truncation_err"] = sweep_meta
        results["benchmark1_window_sweep"]["int_200ms_peano_bound_meta"] = int_bound_meta
        b1_dual_archive = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            futs_b1 = [ex.submit(bisect_worker, t) for t in tasks_b1_dd]
            for fut in concurrent.futures.as_completed(futs_b1):
                tag, val, nodv, _, cert = fut.result()
                dpack = cert.pop("_dual_raw_pack", None)
                if dpack is not None:
                    safe_tag = tag.replace("|", "_").replace("=", "")
                    for k_arr, v_arr in dpack.items():
                        b1_dual_archive[f"b1_{safe_tag}_{k_arr}"] = v_arr
                if tag.startswith("SWEEP_"):
                    results["benchmark1_window_sweep"][tag] = {"h_bar": val, "nodv": nodv, "certificate": cert}
                else:
                    results["benchmark1_datadriven_deriv_vs_integral"][tag] = {"h_bar": val, "nodv": nodv, "certificate": cert}
                print(f"  [B1-DD] {tag:34s} -> h_bar={val:.4f} ({cert['status']})", flush=True)
        if b1_dual_archive:
            dual_npz_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dual_infeasibility_certificates.npz")
            np.savez_compressed(dual_npz_path, **b1_dual_archive)
        _save_progress()

    # ------------------------------------------------------------------------
    # PART 3A: Benchmark 2 (Berberich et al., 2021) — 10-Seed MSI Analysis
    # ------------------------------------------------------------------------
    Atr = np.array([[0.0, 1.0], [0.0, -0.1]])
    Btr = np.array([[0.0], [0.1]])
    K_berb = np.array([[-3.75, -11.5]])
    Ah_berb = Btr @ K_berb

    noise_levels = [0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
    n_mc = 10
    T_berb = 100
    dt_seq = np.array([1.5] * 49 + [3.0] * 50)
    mc_datasets = {}
    for seed in range(n_mc):
        rng_s = np.random.default_rng(1000 + seed)
        u_seq = rng_s.uniform(-1.0, 1.0, size=(1, T_berb))
        x_pts = np.zeros((2, T_berb))
        x_pts[:, 0] = rng_s.uniform(-0.5, 0.5, size=2)
        for idx_t in range(T_berb - 1):
            M_exp = la.expm(np.block([[Atr, Btr], [np.zeros((1, 3))]]) * dt_seq[idx_t])
            x_pts[:, idx_t + 1] = M_exp[:2, :2] @ x_pts[:, idx_t] + M_exp[:2, 2:] @ u_seq[:, idx_t]
        ang = rng_s.uniform(0, 2 * np.pi, size=T_berb)
        rad = np.sqrt(rng_s.uniform(0, 1.0, size=T_berb))
        n_unit = np.vstack([rad * np.cos(ang), rad * np.sin(ang)])
        W0_AB = np.vstack([x_pts, u_seq])
        mc_datasets[seed] = (x_pts, u_seq, n_unit, W0_AB)

    if not results["benchmark2_berberich_mc"]:
        print("\nPart 3A: Berberich et al. (2021) 10-Seed Monte Carlo MSI Analysis...", flush=True)
        _, msi_berb_mb, nodv_b_mb, _, _ = bisect_worker(("Berb_MB", "berberich", {"n": 2, "model_mats": (Atr, Ah_berb)}, 0.05, 1.80, 2e-4))
        _, msi_p2_mb, nodv_p2_mb, _, cert_p2_mb = bisect_worker(("Prop_MB_p2", "cor1", {"n": 2, "order": 2, "model_mats": (Atr, Ah_berb)}, 0.05, 1.80, 2e-4))
        _, msi_p3_mb, nodv_p3_mb, _, cert_p3_mb = bisect_worker(("Prop_MB_p3", "cor1", {"n": 2, "order": 3, "model_mats": (Atr, Ah_berb)}, 0.05, 1.80, 2e-4))
        results["benchmark2_berberich_mc"]["model_based"] = {
            "berberich_fridman2010": msi_berb_mb,
            "proposed_cor1_p2": msi_p2_mb,
            "proposed_cor1_p3": msi_p3_mb,
            "nodv_p2": nodv_p2_mb,
            "nodv_p3": nodv_p3_mb,
            "analytical_exact": 1.729414,
            "certificate_p2": cert_p2_mb,
            "certificate_p3": cert_p3_mb,
        }
        print(f"  [B2-ModelBased] Berb={msi_berb_mb:.4f} | Cor.1(p=2)={msi_p2_mb:.4f} (NoDV={nodv_p2_mb}) | Cor.1(p=3)={msi_p3_mb:.4f} (NoDV={nodv_p3_mb}) | Exact=1.729414", flush=True)

        tasks_b2 = []
        for seed in range(n_mc):
            x_pts, u_seq, n_unit, W0_AB = mc_datasets[seed]
            for d_bar in noise_levels:
                Xdot_n = Atr @ x_pts + Btr @ u_seq + d_bar * n_unit
                Zc_AB, Amat_AB, Qmat_AB = build_matrix_ellipsoid(Xdot_n, W0_AB, (d_bar ** 2) * T_berb * np.eye(2))
                ellip_cl = map_AB_ellipsoid_to_ABK(Zc_AB, Amat_AB, Qmat_AB, K_berb)
                tasks_b2.append((f"BerbThm4|d={d_bar}|s={seed}", "berberich", {"n": 2, "data_ellipsoid_inv": ellip_cl}, 0.05, 1.75, 2e-3))
                tasks_b2.append((f"PropCor1_p2|d={d_bar}|s={seed}", "cor1", {"n": 2, "order": 2, "data_ellipsoid_inv": ellip_cl}, 0.05, 1.75, 2e-3))
                tasks_b2.append((f"PropCor1_p3|d={d_bar}|s={seed}", "cor1", {"n": 2, "order": 3, "data_ellipsoid_inv": ellip_cl}, 0.05, 1.75, 2e-3))

        raw_b2 = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            for tag, val, _, _, _ in ex.map(bisect_worker, tasks_b2):
                raw_b2[tag] = val

        berb_paper_tab1 = {0.001: 1.59, 0.005: 1.49, 0.01: 1.38, 0.02: 1.17, 0.03: 1.00, 0.04: 0.86, 0.05: 0.67}
        for d_bar in noise_levels:
            b_vals = [raw_b2[f"BerbThm4|d={d_bar}|s={s}"] for s in range(n_mc)]
            p2_vals = [raw_b2[f"PropCor1_p2|d={d_bar}|s={s}"] for s in range(n_mc)]
            p3_vals = [raw_b2[f"PropCor1_p3|d={d_bar}|s={s}"] for s in range(n_mc)]
            wins = sum(1 for b, p in zip(b_vals, p3_vals) if p > b)
            results["benchmark2_berberich_mc"][str(d_bar)] = {
                "berberich_paper_table1": berb_paper_tab1[d_bar],
                "berberich_thm4_mean": round(float(np.mean(b_vals)), 4),
                "berberich_thm4_std": round(float(np.std(b_vals)), 4),
                "proposed_cor1_p2_mean": round(float(np.mean(p2_vals)), 4),
                "proposed_cor1_p2_std": round(float(np.std(p2_vals)), 4),
                "proposed_cor1_p3_mean": round(float(np.mean(p3_vals)), 4),
                "proposed_cor1_p3_std": round(float(np.std(p3_vals)), 4),
                "win_count_out_of_10": wins,
            }
            print(f"  [B2-MC d={d_bar:5.3f}] BerbThm4={np.mean(b_vals):.4f}±{np.std(b_vals):.4f} | Cor.1(p=2)={np.mean(p2_vals):.4f} | Cor.1(p=3)={np.mean(p3_vals):.4f}±{np.std(p3_vals):.4f} (wins {wins}/10)", flush=True)
        _save_progress()

    # ------------------------------------------------------------------------
    # PART 3B: Benchmark 2 Paired 10-Seed Synthesis on Identical Ellipsoids!
    # ------------------------------------------------------------------------
    if not results["benchmark2_synthesis"]:
        print("\nPart 3B: Paired 10-Seed Controller Synthesis (Berberich Thm.4+5 vs Proposed Thm.2)...", flush=True)
        syn_d_levels = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
        berb_paper_tab2 = {0.005: 28.5, 0.01: 13.8, 0.02: 6.3, 0.03: 4.0, 0.04: 2.9, 0.05: 2.2}
        syn_tasks = []
        for seed in range(n_mc):
            x_pts, u_seq, n_unit, W0_AB = mc_datasets[seed]
            for d_bar in syn_d_levels:
                Xdot_n = Atr @ x_pts + Btr @ u_seq + d_bar * n_unit
                syn_tasks.append((seed, d_bar, Atr, Btr, K_berb, Xdot_n, W0_AB))

        syn_grid = {d: {} for d in syn_d_levels}
        done_cnt = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            futs_s = [ex.submit(synth_paired_worker, t) for t in syn_tasks]
            for fut in concurrent.futures.as_completed(futs_s):
                seed, d_bar, rec = fut.result()
                syn_grid[d_bar][seed] = rec
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == len(syn_tasks):
                    print(f"    [Part 3B progress] {done_cnt}/{len(syn_tasks)} paired syntheses completed...", flush=True)

        for d_bar in syn_d_levels:
            recs = [syn_grid[d_bar][s] for s in range(n_mc)]
            b_syn = [r["berb_h_syn_thm4"] for r in recs]
            b_cor1 = [r["berb_h_cert_cor1"] for r in recs]
            p_syn = [r["prop_h_syn_thm2"] for r in recs]
            p_thm4 = [r["prop_h_cert_thm4"] for r in recs]
            p_cor1 = [r["prop_h_cert_cor1"] for r in recs]
            wins_cor1 = sum(1 for bc, pc in zip(b_cor1, p_cor1) if pc > bc)
            results["benchmark2_synthesis"][str(d_bar)] = {
                "berberich_paper_table2": berb_paper_tab2[d_bar],
                "search_ceiling_syn_s": 250.0,
                "search_ceiling_cor1_s": 350.0,
                "berb_h_syn_thm4_mean": round(float(np.mean(b_syn)), 2),
                "berb_h_syn_thm4_std": round(float(np.std(b_syn)), 2),
                "berb_h_cert_cor1_mean": round(float(np.mean(b_cor1)), 2),
                "berb_h_cert_cor1_std": round(float(np.std(b_cor1)), 2),
                "prop_h_syn_thm2_mean": round(float(np.mean(p_syn)), 2),
                "prop_h_syn_thm2_std": round(float(np.std(p_syn)), 2),
                "prop_h_cert_thm4_mean": round(float(np.mean(p_thm4)), 2),
                "prop_h_cert_thm4_std": round(float(np.std(p_thm4)), 2),
                "prop_h_cert_cor1_mean": round(float(np.mean(p_cor1)), 2),
                "prop_h_cert_cor1_std": round(float(np.std(p_cor1)), 2),
                "cor1_wins_out_of_10": wins_cor1,
                "seed_1000": syn_grid[d_bar][0],
                "all_seeds": {str(1000 + s): syn_grid[d_bar][s] for s in range(n_mc)},
            }
            print(f"  [B2-PairedSynth d={d_bar:5.3f}] Berb(Thm4={np.mean(b_syn):.2f}±{np.std(b_syn):.2f}, Cor1={np.mean(b_cor1):.2f}±{np.std(b_cor1):.2f}) | Prop(Thm2={np.mean(p_syn):.2f}±{np.std(p_syn):.2f}, Cor1={np.mean(p_cor1):.2f}±{np.std(p_cor1):.2f}) | wins={wins_cor1}/10", flush=True)
        _save_progress()

    # ------------------------------------------------------------------------
    # PART 4: Benchmark 3 (4th-Order Unstable Batch Reactor — Fair eps1 Grid & Common Remark 4 Test!)
    # ------------------------------------------------------------------------
    print("\nPart 4: 4th-Order Unstable Batch Reactor H_inf Sweep (Rigorous Peano Bound + Common Remark 4 Re-Cert)...", flush=True)
    A_br = np.array([
        [1.38, -0.2077, 6.715, -5.676],
        [-0.5814, -4.29, 0.0, 0.675],
        [1.067, 4.273, -6.654, 5.893],
        [0.048, 4.273, 1.343, -2.104]
    ])
    B_br = np.array([[0.0, 0.0], [5.679, 0.0], [1.136, -3.146], [1.136, 0.0]])
    rng_br = np.random.default_rng(42)
    M_win, dt_win, h_exp, n_coarse = 60, 0.05, 0.03, 20
    dt_coarse = dt_win / n_coarse  # 2.5 ms physical disturbance / base step
    delay_coarse = int(round(h_exp / dt_coarse))
    total_coarse = M_win * n_coarse + delay_coarse + 5
    u_coarse = np.zeros((2, total_coarse))
    for j in range(0, total_coarse, 5):  # 12.5 ms ZOH actuator excitation
        u_coarse[:, j:j + 5] = rng_br.uniform(-5.0, 5.0, size=(2, 1))
    d_bar_br = 0.05
    d_coarse = rng_br.uniform(-1.0, 1.0, size=(4, total_coarse))
    d_coarse = d_bar_br * d_coarse / np.maximum(np.linalg.norm(d_coarse, axis=0, keepdims=True), 1.0)

    # First also build the exact 2.5 ms reference ellipsoid (d_win = 0.002625) to verify 1-to-1 against reactor_400ms_certificate.npz:
    x_hist_ref = np.zeros((4, total_coarse + 1))
    x_hist_ref[:, 0] = np.array([0.2, -0.3, 0.1, -0.2])
    for s_idx in range(total_coarse):
        u_del = u_coarse[:, s_idx - delay_coarse] if s_idx >= delay_coarse else np.zeros(2)
        xd1 = A_br @ x_hist_ref[:, s_idx] + B_br @ u_del + d_coarse[:, s_idx]
        xm = x_hist_ref[:, s_idx] + 0.5 * dt_coarse * xd1
        xd2 = A_br @ xm + B_br @ u_del + d_coarse[:, s_idx]
        x_hist_ref[:, s_idx + 1] = x_hist_ref[:, s_idx] + dt_coarse * xd2
    Y1_ref = np.zeros((4, M_win)); W0_ref = np.zeros((6, M_win)); D0_ref_true = np.zeros((4, M_win))
    w_trap_ref = np.ones(n_coarse + 1) * dt_coarse; w_trap_ref[0] *= 0.5; w_trap_ref[-1] *= 0.5
    for m_i in range(M_win):
        s0 = delay_coarse + m_i * n_coarse; s1 = s0 + n_coarse
        Y1_ref[:, m_i] = x_hist_ref[:, s1] - x_hist_ref[:, s0]
        int_x = x_hist_ref[:, s0:s1 + 1] @ w_trap_ref
        int_u = np.sum(u_coarse[:, s0 - delay_coarse:s1 - delay_coarse], axis=1) * dt_coarse
        W0_ref[:, m_i] = np.concatenate([int_x, int_u])
        D0_ref_true[:, m_i] = Y1_ref[:, m_i] - (A_br @ int_x + B_br @ int_u)
    ellip_ref_2625 = build_matrix_ellipsoid(Y1_ref, W0_ref, ((dt_win * d_bar_br * 1.05) ** 2) * M_win * np.eye(4))

    # Deployable non-oracle trajectory readout at k_fine = 2 (dt_sub = 1.25 ms, n_sub = 40 sub-samples per 50 ms window)
    # on the EXACT SAME Seed-42 physical excitation u(t) and disturbance d_p(t):
    k_fine = 2
    n_sub = n_coarse * k_fine
    dt_sub = dt_win / n_sub  # 1.25 ms (800 Hz state readout)
    delay_steps = delay_coarse * k_fine
    total_steps = total_coarse * k_fine
    u_hist = np.repeat(u_coarse, k_fine, axis=1)
    d_hist = np.repeat(d_coarse, k_fine, axis=1)
    x_hist = np.zeros((4, total_steps + 1))
    x_hist[:, 0] = np.array([0.2, -0.3, 0.1, -0.2])
    for s_idx in range(total_steps):
        u_del = u_hist[:, s_idx - delay_steps] if s_idx >= delay_steps else np.zeros(2)
        xd1 = A_br @ x_hist[:, s_idx] + B_br @ u_del + d_hist[:, s_idx]
        xm = x_hist[:, s_idx] + 0.5 * dt_sub * xd1
        xd2 = A_br @ xm + B_br @ u_del + d_hist[:, s_idx]
        x_hist[:, s_idx + 1] = x_hist[:, s_idx] + dt_sub * xd2

    Y1_br = np.zeros((4, M_win)); W0_br = np.zeros((6, M_win)); D0_br_true = np.zeros((4, M_win))
    w_trap = np.ones(n_sub + 1) * dt_sub; w_trap[0] *= 0.5; w_trap[-1] *= 0.5
    win_ranges_br = []
    u_del_cells = np.zeros((2, total_steps))
    for s_idx in range(total_steps):
        if s_idx >= delay_steps:
            u_del_cells[:, s_idx] = u_hist[:, s_idx - delay_steps]
    for m_i in range(M_win):
        s0 = delay_steps + m_i * n_sub; s1 = s0 + n_sub
        win_ranges_br.append((s0, s1))
        Y1_br[:, m_i] = x_hist[:, s1] - x_hist[:, s0]
        int_x = x_hist[:, s0:s1 + 1] @ w_trap
        int_u_del = np.sum(u_hist[:, s0 - delay_steps:s1 - delay_steps], axis=1) * dt_sub
        W0_br[:, m_i] = np.concatenate([int_x, int_u_del])
        D0_br_true[:, m_i] = Y1_br[:, m_i] - (A_br @ int_x + B_br @ int_u_del)

    # Strict prior norm upper bounds ||A_br||_2 = 12.9980 <= 13.5, ||B_br||_2 = 5.9443 <= 6.0 (ZERO oracle!):
    kappa_A_br, kappa_B_br = 13.5, 6.0
    dm_br, meta_br = compute_rigorous_window_residual_bounds(
        x_hist, dt_sub, win_ranges_br, kappa_A=kappa_A_br, kappa_Ah=0.0, kappa_B=kappa_B_br,
        eta_bar=0.0, dp_bar=d_bar_br, delay_x_steps=0, u_del_cells=u_del_cells
    )
    true_res_br = np.linalg.norm(D0_br_true, axis=0)
    assert np.all(true_res_br <= dm_br + 1e-12), f"Reactor containment failed: {true_res_br.max()} > {dm_br.max()}"
    ellip_br = build_matrix_ellipsoid(Y1_br, W0_br, float(np.sum(np.square(dm_br))) * np.eye(4))
    meta_br["max_true_window_residual"] = round(float(np.max(true_res_br)), 6)
    meta_br["kappa_A"] = kappa_A_br
    meta_br["kappa_B"] = kappa_B_br
    results["benchmark3_batch_reactor"]["peano_residual_bound_metadata"] = meta_br
    print(f"  [B3-Peano] dt_sub={dt_sub*1000:.2f}ms: max_true_res={np.max(true_res_br):.6f} <= rms_bound={meta_br['rms_d_m_bound']:.6f} (max={meta_br['max_d_m_bound']:.6f})", flush=True)

    Bw_br = 0.1 * np.eye(4)
    Cz_br = np.vstack([np.eye(4), np.zeros((2, 4))])
    Czh_br = np.zeros((6, 4))
    Dzu_br = np.vstack([np.zeros((4, 2)), 0.1 * np.eye(2)])
    Dzw_br = np.zeros((6, 4))

    # Also verify exact companion-certificate reference numbers on ellip_ref_2625 at 370 ms and 400 ms:
    kw_400_ref = dict(
        n=4, m=2, h_bar=0.40, data_ellipsoid=ellip_ref_2625, mu=0.5, order=2,
        sawtooth=False, fixed_P=False, ctrl_mode="delayed_input", has_Ah=False,
        eps1=1.0, eps2=0.0, Bw=Bw_br, Cz=Cz_br, Czh=Czh_br, Dzu=Dzu_br, Dzw=Dzw_br, eps_tol=1e-6
    )
    ok_c200, gam_c200, Kd_c200, mn_c200, mp_c200, _ = _solve_thm2_feas_cap_with_scaling(kw_400_ref, 200.0)
    ok_rc200, gam_rc200, _ = certify_finsler_gkyp_brl(
        4, 2, 0.40, ellip_ref_2625, Kd_c200["Kh"], mu=0.5, order=2,
        Bw=Bw_br, Cz=Cz_br, Czh=Czh_br, Dzu=Dzu_br, Dzw=Dzw_br
    ) if ok_c200 else (False, None, None)
    ref_check = {
        "d_win_ref": 0.002625,
        "max_true_residual_2p5ms": round(float(np.max(np.linalg.norm(D0_ref_true, axis=0))), 6),
        "cap200_400ms_gamma_thm2": round(gam_c200, 5) if gam_c200 else None,
        "cap200_400ms_max_lmi_eig": mn_c200,
        "cap200_400ms_min_pd_eig": mp_c200,
        "cap200_400ms_gamma_finsler_brl": round(gam_rc200, 4) if gam_rc200 else None,
        "at_370ms": {},
        "at_400ms": {},
    }
    for lbl_r, ord_r, fp_r in [("Jensen_p0", 0, False), ("FixedP_BL2_ablation", 2, True), ("Prop_Bezier_BL2", 2, False)]:
        for h_r, key_r in [(370, "at_370ms"), (400, "at_400ms")]:
            _, _, ok_r, g_r, gf_r, _, c_r = worker_b3_fair_grid(
                (lbl_r, ord_r, fp_r, h_r, [0.15, 0.35, 0.65, 1.00], ellip_ref_2625, Bw_br, Cz_br, Czh_br, Dzu_br, Dzw_br)
            )
            c_r.pop("_dual_raw_by_eps1", None)
            ref_check[key_r][lbl_r] = {"feasible": ok_r, "gamma_opt": round(g_r, 4) if g_r else None, "gamma_finsler_brl": gf_r}
    results["benchmark3_batch_reactor"]["reference_2625_ellipsoid_check"] = ref_check
    print(f"  [B3-Ref2625] 370ms={ref_check['at_370ms']} | 400ms_cap200={ref_check['cap200_400ms_gamma_thm2']} | 400ms_bisect={ref_check['at_400ms']}", flush=True)

    eps_grid_b3 = [0.15, 0.35, 0.65, 1.00]
    h_grid_b3 = [80, 160, 220, 260, 300, 340, 370, 400]
    b3_tasks = []
    for label, ord_v, fixed_P in [
        ("Jensen_p0", 0, False),
        ("FixedP_BL2_ablation", 2, True),
        ("Prop_Bezier_BL2", 2, False),
    ]:
        results["benchmark3_batch_reactor"][label] = {}
        for h_ms in h_grid_b3:
            b3_tasks.append((label, ord_v, fixed_P, h_ms, eps_grid_b3, ellip_br, Bw_br, Cz_br, Czh_br, Dzu_br, Dzw_br))

    dual_archive = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
        futs = [ex.submit(worker_b3_fair_grid, t) for t in b3_tasks]
        for fut in concurrent.futures.as_completed(futs):
            label, h_ms, ok_br, gam_br, gam_fins, K_list, cert_br = fut.result()
            raw_duals = cert_br.pop("_dual_raw_by_eps1", None)
            if raw_duals:
                for ep_s, pk in raw_duals.items():
                    for k_arr, v_arr in pk.items():
                        dual_archive[f"b3_{label}_{h_ms}ms_eps{ep_s}_{k_arr}"] = v_arr
            results["benchmark3_batch_reactor"][label][str(h_ms)] = {
                "feasible": ok_br,
                "gamma_opt": round(gam_br, 4) if gam_br is not None else None,
                "gamma_finsler_brl": gam_fins,
                "K": K_list,
                "certificate": cert_br,
            }
            f_str = f" (Finsler-BRL={gam_fins:.4f})" if gam_fins is not None else ""
            print(f"  [B3 {label:20s}] h={h_ms:3d}ms -> feas={str(ok_br):5s}, gamma={f'{gam_br:.4f}' if gam_br else 'INFEAS':>8s}{f_str} ({cert_br['status']})", flush=True)

    if dual_archive:
        dual_npz_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dual_infeasibility_certificates.npz")
        if os.path.exists(dual_npz_path):
            prev_npz = dict(np.load(dual_npz_path, allow_pickle=False))
            prev_npz.update(dual_archive)
            np.savez_compressed(dual_npz_path, **prev_npz)
        else:
            np.savez_compressed(dual_npz_path, **dual_archive)

    _save_progress()
    print(f"\nALL UNIFIED GKYP BENCHMARKS VERIFIED AND SAVED TO {out_json} in {time.time() - t_main:.1f}s!", flush=True)
