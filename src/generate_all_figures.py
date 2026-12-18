import os
import json
import numpy as np
import scipy.linalg as la
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.ticker import ScalarFormatter

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.abspath(os.path.join(CODE_DIR, "..", "paper", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.labelsize": 11,
    "axes.titlesize": 11.2,
    "legend.fontsize": 8.3,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})


def _save_both(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"{stem}.{ext}"), bbox_inches="tight")


def make_fig1_framework():
    fig, ax = plt.subplots(figsize=(11.8, 4.05))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 4.05)
    ax.axis("off")

    pad = 0.08

    def box(x, y, w, h, title, lines, fc="#F4F7FB", ec="#1F4E79", title_c="#102A43"):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad={pad},rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(p)
        title_y = y + h - 0.19
        sep_y = y + h - 0.39
        ax.text(x + w / 2, title_y, title, ha="center", va="center",
                fontsize=9.1, fontweight="bold", color=title_c)
        ax.plot([x + 0.14, x + w - 0.14], [sep_y, sep_y], color=ec, lw=0.8, alpha=0.5)
        body = "\n".join(lines)
        body_center_y = (sep_y + (y - pad)) / 2 + 0.04
        ax.text(x + w / 2, body_center_y, body, ha="center", va="center",
                fontsize=8.4, color="#1E293B", linespacing=1.36)

    def arrow(x1, y1, x2, y2, label=""):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=4",
                              mutation_scale=1.3, lw=1.5, color="#334155")
        ax.add_patch(arr)
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, label, ha="center", va="bottom",
                    fontsize=8.4, color="#334155")

    box(0.16, 0.82, 3.28, 2.40,
        "1. Integral-Window Data Acquisition",
        [
            r"Unknown plant $(A_\star, A_{h\star}, B_\star)$",
            r"Noisy state $\tilde{x}(t) = x(t) + \eta(t)$",
            r"Integrate over $M$ windows $[\tau_m, \tau_m+\delta_m]$:",
            r"$y_m = \tilde{x}(\tau_m+\delta_m) - \tilde{x}(\tau_m) - \int\;\; f_{\mathrm{exc}}\,\mathrm{d}s$",
            r"$w_m = \mathrm{col}\!\left(\int\; \tilde{x},\; \int\; \tilde{x}_h,\; \int\; u_h\right)$",
            r"Peano bound $(2+\kappa\delta_m)\bar{\eta}+\delta_m\bar{d}_{\mathrm{p}}+\bar{e}_{\mathrm{quad},m}$"
        ],
        fc="#F0F7FF", ec="#1D4ED8", title_c="#1E3A8A")

    box(4.18, 1.11, 2.94, 1.82,
        "2. Data-Consistent Ellipsoid",
        [
            r"$Y_1 = Z_\star^\top W_0 + D_0,\; D_0 D_0^\top \preceq \Delta_d$",
            r"Bisoffi et al. (2022) / Prop. 1 (indep. of $M$):",
            r"$\mathcal{C} = \{Z_c^\top + \mathbf{Q}^{1/2}\Upsilon^\top\mathbf{A}^{-1/2} : \Upsilon^\top \Upsilon \preceq I_n\}$",
            r"Lossless elimination via Petersen's lemma"
        ],
        fc="#FEFCE8", ec="#B45309", title_c="#78350F")

    box(7.76, 2.18, 3.88, 1.56,
        "3A. Robust Convex Synthesis (Thm. 2, Cor. 2)",
        [
            r"Unmatched delays $(\bar{h}_x\neq\bar{h}_u)$ & delayed inputs",
            r"Retain $(\dot{x}(t),\dot{x}(t-\bar{h}))$ in $\xi(t)$ + congruence $I\otimes\tilde{G}$",
            r"Convex Bézier SDP (no $K_{\mathrm{init}}$) + common BRL re-cert."
        ],
        fc="#FDF2F8", ec="#BE185D", title_c="#831843")

    box(7.76, 0.30, 3.88, 1.56,
        "3B. Finite-Interval GKYP Analysis (Thm. 1, Cor. 1)",
        [
            r"Single interval $\alpha(t)=h(t)/\bar{h}\in[0,1]$, $\mathcal{P}(\alpha)=P_0+\alpha P_1$",
            r"Shifted Legendre moments $(\omega_{1,r},\omega_{2,r})$ + kernel $Z_1$",
            r"Finite-interval GKYP ($W_{\mathrm{K}}+W_{\mathrm{K}}^\top\succeq 0$) & looped $V_{\mathrm{loop}}$"
        ],
        fc="#ECFDF5", ec="#047857", title_c="#064E3B")

    arrow(3.44 + pad + 0.03, 2.02, 4.18 - pad - 0.03, 2.02, r"$(Y_1, W_0)$")
    arrow(7.12 + pad + 0.03, 2.38, 7.76 - pad - 0.03, 2.94, "")
    arrow(7.12 + pad + 0.03, 1.66, 7.76 - pad - 0.03, 1.10, "")

    fig.tight_layout(pad=0.2)
    _save_both(fig, "fig_framework_overview")
    plt.close(fig)


def make_fig2_bench1(res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35))

    mu_labels = ["0.1", "0.2", "0.5", "0.8", "Unknown"]
    mu_keys = ["0.1", "0.2", "0.5", "0.8", "None"]
    x = np.arange(len(mu_labels))
    w = 0.118

    b1n = res["benchmark1_noiseless"]
    pk07 = [3.669, 2.969, 2.337, 2.009, 1.868]
    zh17 = [4.788, 3.857, 2.558, 2.203, 0.0]
    sg18 = [5.00, 4.29, 3.18, 2.69, 0.0]
    fe20 = [4.968, 4.346, 3.725, 3.470, 0.0]
    bern2 = [b1n[f"Bernstein_p2|mu={k}"]["h_bar"] if k != "None" else 0.0 for k in mu_keys]
    gkyp2 = [b1n[f"GKYP_p2|mu={k}"]["h_bar"] for k in mu_keys]
    gkyp3 = [b1n[f"GKYP_p3|mu={k}"]["h_bar"] if k != "None" else 0.0 for k in mu_keys]

    ax1.bar(x - 3.0 * w, pk07, width=w, label="Park & Ko (2007)", color="#94A3B8", edgecolor="black", lw=0.4)
    idx4 = [0, 1, 2, 3]
    ax1.bar(x[idx4] - 2.0 * w, [zh17[i] for i in idx4], width=w, label="Zhang et al. (2017)", color="#F59E0B", edgecolor="black", lw=0.4)
    ax1.bar(x[idx4] - 1.0 * w, [sg18[i] for i in idx4], width=w, label=r"Seuret & Gouaisbaut (2018, $N_{\mathrm{BL}}=3$)", color="#7C3AED", edgecolor="black", lw=0.4)
    ax1.bar(x[idx4] + 0.0 * w, [fe20[i] for i in idx4], width=w, label="Feng et al. (2020, Thm. 3.1)", color="#EC4899", edgecolor="black", lw=0.4)
    ax1.bar(x[idx4] + 1.0 * w, [bern2[i] for i in idx4], width=w, label="Proposed Bézier ($p=2$)", color="#60A5FA", edgecolor="black", lw=0.4)
    ax1.bar(x + 2.0 * w, gkyp2, width=w, label="Proposed GKYP ($p=2$)", color="#2563EB", edgecolor="black", lw=0.4)
    ax1.bar(x[idx4] + 3.0 * w, [gkyp3[i] for i in idx4], width=w, label="Proposed GKYP ($p=3$)", color="#047857", edgecolor="black", lw=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels(mu_labels)
    ax1.set_xlabel(r"Delay-rate bound $\mu$")
    ax1.set_ylabel(r"Certified delay bound $\bar{h}$ (s)")
    ax1.set_title("(a) Nominal / Noiseless Delay Margins")
    ax1.set_ylim(0, 5.95)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.0)

    etas = [0.0, 0.001, 0.005, 0.01, 0.02]
    dd = res["benchmark1_datadriven_deriv_vs_integral"]
    fd_10 = [dd[f"FD_10ms_GKYP_p2|eta={e}"]["h_bar"] for e in etas]
    fd_100 = [dd[f"FD_100ms_GKYP_p2|eta={e}"]["h_bar"] for e in etas]
    fd_200 = [dd[f"FD_200ms_GKYP_p2|eta={e}"]["h_bar"] for e in etas]
    int_j = [dd[f"Int_200ms_Jensen_p0|eta={e}"]["h_bar"] for e in etas]
    int_p2 = [dd[f"Int_200ms_GKYP_p2|eta={e}"]["h_bar"] for e in etas]
    int_p3 = [dd[f"Int_200ms_GKYP_p3|eta={e}"]["h_bar"] for e in etas]

    ax2.axhline(0.0, color="black", lw=0.5, alpha=0.35)
    ax2.plot(etas, int_p3, "-s", color="#047857", mfc="white", mew=1.8, lw=2.0, ms=6.0,
             label=r"Integral ($\delta_m=200$ ms) + GKYP ($p=3$)")
    ax2.plot(etas, int_p2, "--o", color="#2563EB", lw=1.8, ms=5.3,
             label=r"Integral ($\delta_m=200$ ms) + GKYP ($p=2$)")
    ax2.plot(etas, int_j, ":d", color="#64748B", lw=1.6, ms=5.2,
             label=r"Integral ($\delta_m=200$ ms) + Jensen ($p=0$)")
    ax2.plot(etas, fd_100, "-.^", color="#D97706", lw=1.8, ms=5.8,
             label=r"Midpoint FD ($\delta_s=100$ ms) + GKYP ($p=2$)")
    ax2.plot(etas, fd_200, "--v", color="#9333EA", mfc="white", mew=1.5, lw=1.6, ms=5.6,
             label=r"Midpoint FD ($\delta_s=200$ ms) + GKYP ($p=2$)")
    ax2.plot(etas, fd_10, "-x", color="#DC2626", mew=1.8, lw=1.9, ms=6.2,
             label=r"Midpoint FD ($\delta_s=10$ ms) + GKYP ($p=2$)")

    ax2.annotate(
        r"Zero-delay infeasible ($\bar{\eta}\geq 0.010$)",
        xy=(0.010, -0.03), xytext=(0.0145, -0.31),
        ha="center", va="center", fontsize=7.6, color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0),
    )

    ax2.set_xticks([0.0, 0.005, 0.010, 0.015, 0.020])
    ax2.set_xticklabels(["0", "0.005", "0.010", "0.015", "0.020"])
    ax2.set_xlabel(r"Sensor noise bound $\bar{\eta}$")
    ax2.set_ylabel(r"Certified data-driven delay bound $\bar{h}$ (s)")
    ax2.set_title(r"(b) Sensor Noise & Step/Window Scaling ($\mu = 0.1$)")
    ax2.set_ylim(-0.46, 5.65)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.4)

    fig.tight_layout()
    _save_both(fig, "fig_bench1_sensor_noise")
    plt.close(fig)


def make_fig3_berberich(res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.25))

    d_vals = [0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
    mc = res["benchmark2_berberich_mc"]
    b_mean = np.array([mc[str(d)]["berberich_thm4_mean"] for d in d_vals])
    b_std = np.array([mc[str(d)]["berberich_thm4_std"] for d in d_vals])
    p_mean = np.array([mc[str(d)]["proposed_cor1_p3_mean"] for d in d_vals])
    p_std = np.array([mc[str(d)]["proposed_cor1_p3_std"] for d in d_vals])
    b_tab1 = np.array([mc[str(d)]["berberich_paper_table1"] for d in d_vals])

    ax1.axhline(1.729414, color="#111827", ls=":", lw=1.4, label="Periodic stability crossing (1.7294 s)")
    ax1.plot(d_vals, p_mean, "-o", color="#047857", lw=2.0, ms=5.6, label="Proposed Cor. 1 ($p=3$, 10-seed mean)")
    ax1.fill_between(d_vals, p_mean - p_std, p_mean + p_std, color="#047857", alpha=0.18)
    ax1.plot(d_vals, b_mean, "--s", color="#2563EB", mfc="white", mew=1.6, lw=1.8, ms=5.6,
             label="Berberich et al. (2021, Thm. 4, paired)")
    ax1.fill_between(d_vals, b_mean - b_std, b_mean + b_std, color="#2563EB", alpha=0.15)
    ax1.plot(d_vals, b_tab1, "d", color="#DC2626", ms=5.2, label="Berberich et al. (2021, Table 1)")

    ax1.set_xlabel(r"Disturbance bound $\bar{d}$")
    ax1.set_ylabel(r"Certified maximum sampling interval $\bar{h}$ (s)")
    ax1.set_title("(a) Paired Sampled-Data MSI Analysis")
    ax1.set_ylim(0.55, 1.82)
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.9)

    d_syn = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05]
    syn = res["benchmark2_synthesis"]
    b_syn_m = [syn[str(d)]["berb_h_syn_thm4_mean"] for d in d_syn]
    b_cor_m = [syn[str(d)]["berb_h_cert_cor1_mean"] for d in d_syn]
    b_cor_s = [syn[str(d)]["berb_h_cert_cor1_std"] for d in d_syn]
    p_syn_m = [syn[str(d)]["prop_h_syn_thm2_mean"] for d in d_syn]
    p_cor_m = [syn[str(d)]["prop_h_cert_cor1_mean"] for d in d_syn]
    p_cor_s = [syn[str(d)]["prop_h_cert_cor1_std"] for d in d_syn]

    x = np.arange(len(d_syn))
    w = 0.20
    ax2.bar(x - 1.5 * w, b_syn_m, width=w, color="#CBD5E1", edgecolor="black", lw=0.5,
            label="Berberich Thm. 4+5 (Thm. 4 stage)")
    ax2.bar(x - 0.5 * w, b_cor_m, yerr=b_cor_s, capsize=2.5, width=w, color="#3B82F6", edgecolor="black", lw=0.5,
            label="Berberich Thm. 4+5 (Cor. 1 cert.)")
    ax2.bar(x + 0.5 * w, p_syn_m, width=w, color="#6EE7B7", edgecolor="black", lw=0.5,
            label="Proposed Thm. 2 (Thm. 2 stage)")
    ax2.bar(x + 1.5 * w, p_cor_m, yerr=p_cor_s, capsize=2.5, width=w, color="#047857", edgecolor="black", lw=0.5,
            label="Proposed Thm. 2 (Cor. 1 cert.)")

    ax2.set_yscale("log")
    ax2.set_ylim(1.8, 420.0)
    ax2.yaxis.set_major_formatter(ScalarFormatter())
    ax2.set_yticks([2, 5, 10, 20, 50, 100, 200, 350])
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{d:.3f}" for d in d_syn])
    ax2.set_xlabel(r"Disturbance bound $\bar{d}$")
    ax2.set_ylabel(r"Certified closed-loop MSI $\bar{h}$ (s, log scale)")
    ax2.set_title("(b) Paired 10-Seed Synthesis on Identical Ellipsoids")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.7)

    fig.tight_layout()
    _save_both(fig, "fig_bench2_berberich_mc")
    plt.close(fig)


def simulate_batch_reactor_and_make_fig4(res):
    br = res["benchmark3_batch_reactor"]
    h_list = [80, 160, 220, 260, 300, 340, 370, 400]

    sim_h_ms = 300
    K_sim = np.array(br["Prop_Bezier_BL2"][str(sim_h_ms)]["K"])
    gam_cert = br["Prop_Bezier_BL2"][str(sim_h_ms)]["gamma_opt"]
    gam_fins = br["Prop_Bezier_BL2"][str(sim_h_ms)].get("gamma_finsler_brl")

    A_br = np.array([
        [1.38, -0.2077, 6.715, -5.676],
        [-0.5814, -4.29, 0.0, 0.675],
        [1.067, 4.273, -6.654, 5.893],
        [0.048, 4.273, 1.343, -2.104]
    ])
    B_br = np.array([[0.0, 0.0], [5.679, 0.0], [1.136, -3.146], [1.136, 0.0]])
    Bw_br = 0.1 * np.eye(4)
    Cz_br = np.vstack([np.eye(4), np.zeros((2, 4))])
    Dzu_br = np.vstack([np.zeros((4, 2)), 0.1 * np.eye(2)])

    dt = 0.001
    T_end = 8.0
    steps = int(round(T_end / dt))
    t_arr = np.arange(steps + 1) * dt
    h_max = sim_h_ms / 1000.0
    omega_d = 0.98 / h_max

    x_zero = np.zeros((4, steps + 1))
    z_energy, w_energy = 0.0, 0.0
    for k in range(steps):
        tk = t_arr[k]
        hk = 0.5 * h_max * (1.0 + np.sin(omega_d * tk))
        xh_k = x_zero[:, max(0, int(round((tk - hk) / dt)))] if tk >= hk else np.zeros(4)
        uk = K_sim @ xh_k
        wk = np.array([1.0, -1.0, 0.5, -0.5]) if (0.5 <= tk <= 2.0) else np.zeros(4)
        zk = Cz_br @ x_zero[:, k] + Dzu_br @ uk
        z_energy += float(zk @ zk) * dt
        w_energy += float(wk @ wk) * dt
        xd1 = A_br @ x_zero[:, k] + B_br @ uk + Bw_br @ wk
        xm = x_zero[:, k] + 0.5 * dt * xd1
        xd2 = A_br @ xm + B_br @ uk + Bw_br @ wk
        x_zero[:, k + 1] = x_zero[:, k] + dt * xd2
    emp_gamma = float(np.sqrt(z_energy / w_energy))

    x_cl = np.zeros((4, steps + 1))
    x0_ic = np.array([0.8, -0.6, 0.5, -0.4])
    x_cl[:, 0] = x0_ic
    for k in range(steps):
        tk = t_arr[k]
        hk = 0.5 * h_max * (1.0 + np.sin(omega_d * tk))
        xh_k = x0_ic if tk < hk else x_cl[:, max(0, int(round((tk - hk) / dt)))]
        uk = K_sim @ xh_k
        wk = 2.0 * np.array([1.0, -1.0, 0.5, -0.5]) if (2.5 <= tk <= 3.5) else np.zeros(4)
        xd1 = A_br @ x_cl[:, k] + B_br @ uk + Bw_br @ wk
        xm = x_cl[:, k] + 0.5 * dt * xd1
        xd2 = A_br @ xm + B_br @ uk + Bw_br @ wk
        x_cl[:, k + 1] = x_cl[:, k] + dt * xd2

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.35))

    styles_syn = [
        ("Jensen_p0", "Jensen ($p=0$) synthesis", ":d", "#DC2626", None),
        ("FixedP_BL2_ablation", r"Fixed-$\tilde{P}$ ($p=2$) synthesis", "--s", "#2563EB", "white"),
        ("Prop_Bezier_BL2", "Proposed Bézier ($p=2$) synthesis", "-o", "#047857", None),
    ]
    for key, lbl, fmt, col, mfc in styles_syn:
        xs = [h for h in h_list if br[key][str(h)]["feasible"]]
        ys = [br[key][str(h)]["gamma_opt"] for h in xs]
        kw = {"mfc": mfc, "mew": 1.6} if mfc else {}
        ax1.plot(xs, ys, fmt, color=col, lw=1.9, ms=5.6, label=lbl, **kw)

    styles_recert = [
        ("Jensen_p0", "Jensen ($p=0$) common BRL", "-.v", "#EF4444"),
        ("FixedP_BL2_ablation", r"Fixed-$\tilde{P}$ ($p=2$) common BRL", "-.^", "#6366F1"),
        ("Prop_Bezier_BL2", "Proposed Bézier ($p=2$) common BRL", "-.*", "#0D9488"),
    ]
    for key, lbl, fmt, col in styles_recert:
        xs_f = [h for h in h_list if br[key][str(h)].get("gamma_finsler_brl") is not None]
        ys_f = [br[key][str(h)]["gamma_finsler_brl"] for h in xs_f]
        if xs_f:
            ax1.plot(xs_f, ys_f, fmt, color=col, lw=1.45, ms=5.8, alpha=0.88, label=lbl)

    ax1.axvline(400, color="#991B1B", ls="--", lw=1.0, alpha=0.60)
    ax1.annotate(
        "Only Proposed Thm. 2\nfeasible at 400 ms",
        xy=(400, br["Prop_Bezier_BL2"]["400"].get("gamma_finsler_brl") or 16.0),
        xytext=(310, 42.0),
        ha="center", va="center", fontsize=7.6, color="#065F46",
        arrowprops=dict(arrowstyle="->", color="#065F46", lw=1.05),
    )

    ax1.set_yscale("log")
    ax1.set_ylim(0.036, 260.0)
    ax1.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 15, 50, 150])
    ax1.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "15", "50", "150"])
    ax1.set_xticks(h_list)
    ax1.set_xlim(68, 414)
    ax1.set_xlabel(r"Maximum input delay $\bar{h}$ (ms)")
    ax1.set_ylabel(r"Certified upper bound on $\mathcal{L}_2$-gain (log scale)")
    ax1.set_title(r"(a) Synthesis & Common Remark 4 Re-Certification ($\mu=0.5$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9)

    cols_x = ["#1D4ED8", "#047857", "#D97706", "#7C3AED"]
    for i in range(4):
        ax2.plot(t_arr, x_cl[i, :], lw=1.7, color=cols_x[i], label=rf"$x_{i+1}(t)$")
    ax2.axvspan(2.5, 3.5, color="#FCA5A5", alpha=0.25, label=r"Disturbance $w(t)$")
    ax2.axhline(0.0, color="black", lw=0.6, alpha=0.5)
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("Closed-loop reactor states $x_i(t)$")
    ax2.set_title(rf"(b) Closed-Loop Response ($h(t) \in [0, {sim_h_ms}]$ ms)")
    ax2.set_xlim(0, T_end)
    ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.92, fontsize=8.2)

    fig.tight_layout()
    _save_both(fig, "fig_bench3_batch_reactor")
    plt.close(fig)

    return {
        "sim_h_ms": sim_h_ms,
        "certified_gamma": gam_cert,
        "finsler_brl_gamma": gam_fins,
        "empirical_L2_gain": round(emp_gamma, 4),
        "K_sim": np.round(K_sim, 4).tolist(),
        "open_loop_eigs": np.round(np.sort(np.real(la.eigvals(A_br)))[::-1], 4).tolist(),
    }


def make_fig5_dual_delay(b4):
    hu_keys = ["0.40", "0.85", "1.28", "1.40", "1.52", "1.65", "1.80"]
    hu_vals = [float(k) for k in hu_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.25))

    styles = [
        ("DualJensen_p0", "Dual-Jensen baseline ($p=0$)", ":d", "#DC2626", None),
        ("PropCor2_BL1_p1", "Proposed Cor. 2 ($p=1$)", "--s", "#2563EB", "white"),
        ("PropCor2_BL2_p2", "Proposed Cor. 2 ($p=2$)", "-o", "#047857", None),
    ]
    for key, lbl, fmt, col, mfc in styles:
        xs = [float(k) for k in hu_keys if b4[key][k]["feasible"]]
        ys = [b4[key][k]["gamma_opt"] for k in hu_keys if b4[key][k]["feasible"]]
        kw = {"mfc": mfc, "mew": 1.7} if mfc else {}
        ax1.plot(xs, ys, fmt, color=col, lw=2.0, ms=6.0, label=lbl, **kw)

    ax1.axvline(1.65, color="#991B1B", ls="--", lw=1.1, alpha=0.68)
    ax1.annotate(
        "Dual-Jensen Farkas-infeasible\n" + r"for $\bar{h}_u \geq 1.65$ s",
        xy=(1.65, 6.2), xytext=(1.46, 6.2),
        ha="right", va="center", fontsize=8.0, color="#991B1B",
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.15),
    )
    ax1.set_xticks(hu_vals)
    ax1.set_xticklabels([f"{v:.2f}" for v in hu_vals], rotation=28, ha="right", rotation_mode="anchor")
    ax1.set_xlabel(r"Maximum actuator delay $\bar{h}_u$ (s) [with $\bar{h}_x = 0.85$ s]")
    ax1.set_ylabel(r"Certified worst-case $\mathcal{L}_2$-gain $\gamma_{\mathrm{opt}}$")
    ax1.set_title(r"(a) Unmatched Dual-Delay $\mathcal{H}_\infty$ Synthesis")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=8.1)

    # Panel (b): Closed-loop trajectory at hu = 1.65 s (where Dual-Jensen is infeasible) vs open-loop divergence!
    A_st = np.array([[0.15, 1.0], [0.25, -1.1]])
    Ah_st = np.array([[-0.10, 0.15], [0.10, -0.35]])
    B_st = np.array([[0.2], [1.0]])
    Bw = np.array([[0.1], [0.1]])
    K_165 = np.array(b4["PropCor2_BL2_p2"]["1.65"]["K_u"])

    dt = 0.001
    T_end = 15.0
    steps = int(round(T_end / dt))
    t_arr = np.arange(steps + 1) * dt
    x_cl = np.zeros((2, steps + 1)); x_ol = np.zeros((2, steps + 1))
    x0 = np.array([0.6, -0.4])
    x_cl[:, 0] = x0; x_ol[:, 0] = x0
    for k in range(steps):
        tk = t_arr[k]
        hx_k = 0.5 * 0.85 * (1.0 + np.sin(0.35 * tk))
        hu_k = 0.5 * 1.65 * (1.0 + np.cos(0.75 * tk))
        xh_c = x0 if tk < hx_k else x_cl[:, max(0, int(round((tk - hx_k) / dt)))]
        xu_c = x0 if tk < hu_k else x_cl[:, max(0, int(round((tk - hu_k) / dt)))]
        xh_o = x0 if tk < hx_k else x_ol[:, max(0, int(round((tk - hx_k) / dt)))]
        wk = np.array([1.5]) if (3.0 <= tk <= 5.0) else np.zeros(1)
        uk = K_165 @ xu_c
        xd1 = A_st @ x_cl[:, k] + Ah_st @ xh_c + B_st @ uk + Bw @ wk
        x_cl[:, k + 1] = x_cl[:, k] + dt * (A_st @ (x_cl[:, k] + 0.5 * dt * xd1) + Ah_st @ xh_c + B_st @ uk + Bw @ wk)
        xd1_o = A_st @ x_ol[:, k] + Ah_st @ xh_o + Bw @ wk
        x_ol[:, k + 1] = x_ol[:, k] + dt * (A_st @ (x_ol[:, k] + 0.5 * dt * xd1_o) + Ah_st @ xh_o + Bw @ wk)

    ax2.plot(t_arr, x_cl[0, :], "-", color="#047857", lw=2.0, label=r"Closed-loop $x_1(t)$ (Cor. 2, $p=2$)")
    ax2.plot(t_arr, x_cl[1, :], "--", color="#2563EB", lw=1.9, label=r"Closed-loop $x_2(t)$ (Cor. 2, $p=2$)")
    ax2.plot(t_arr, np.linalg.norm(x_ol, axis=0), ":", color="#DC2626", lw=1.9, label=r"Open-loop $\Vert x(t)\Vert_2$ ($K_u=0$, diverges)")
    ax2.axvspan(3.0, 5.0, color="#FCA5A5", alpha=0.25, label=r"Disturbance $w(t)$")
    ax2.axhline(0.0, color="black", lw=0.6, alpha=0.5)
    ax2.set_ylim(-1.2, 4.2)
    ax2.set_xlim(0, T_end)
    ax2.set_xlabel("Time $t$ (s)")
    ax2.set_ylabel("State trajectories / open-loop norm")
    ax2.set_title(r"(b) Stabilization at $\bar{h}_x = 0.85$ s, $\bar{h}_u = 1.65$ s")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    fig.tight_layout()
    _save_both(fig, "fig_bench4_dual_delay")
    plt.close(fig)


if __name__ == "__main__":
    with open(os.path.join(CODE_DIR, "verified_results.json")) as f:
        res = json.load(f)
    with open(os.path.join(CODE_DIR, "benchmark4_dual_delay.json")) as f:
        b4 = json.load(f)
    make_fig1_framework()
    make_fig2_bench1(res)
    make_fig3_berberich(res)
    sim_info = simulate_batch_reactor_and_make_fig4(res)
    make_fig5_dual_delay(b4)
    with open(os.path.join(CODE_DIR, "extra_verified_summary.json"), "w") as f:
        json.dump({"batch_reactor_sim": sim_info, "dual_delay_sim": b4["sim_verification"]}, f, indent=2)
    print(f"Saved all 5 figures (PDF + PNG) to {FIG_DIR}:", sim_info, flush=True)
