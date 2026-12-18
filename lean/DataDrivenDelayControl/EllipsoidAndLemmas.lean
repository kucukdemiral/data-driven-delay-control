import DataDrivenDelayControl.Tools

/-!
# Section 3 & Appendix A.1, A.2, A.4, A.5: Data Ellipsoid, Petersen, Completion of Squares, and GKYP

Machine-checked proofs of:
* **Eqs. (3)–(6) & Remark 1(iii):** Derivative-free integral-window regression identity
  `y_m = Z_*ᵀ w_m + d_m`, residual Euclidean norm bound, and step-size scaling invariance;
* **Proposition 1 & Appendix A.1:** Data-consistent matrix ellipsoid `𝒞`, `A ≻ 0`, projector
  decomposition `Q = Δ_d - D_0 (I - W_0ᵀ A⁻¹ W_0) D_0ᵀ ≽ 0`, `Z_*ᵀ ∈ 𝒞`, quadratic equivalence,
  contraction parameterization `Z_cᵀ + Q^{1/2} ϒᵀ A^{-1/2}` (including rank-deficient `Q ≽ 0`),
  and closed-loop image `𝒞_cl(K)` via `S_K = diag(I_n, K)`;
* **Lemma 1 & Appendix A.2:** Strict Petersen's lemma (contraction norm equivalence, uniform
  strict sufficiency margin, Schur-complement equivalence, and rank-1 ball attainment witness);
* **Lemma 3 & Appendix A.4:** Affine and conic completion-of-squares bounds and tightness;
* **Lemma 4 & Appendix A.5:** Finite-interval GKYP quadratic contraction and sufficiency on
  `α ∈ [0, 1]`, plus the exact degree-2 Bernstein–Bézier control-point identity and sufficiency.
-/

open Matrix BigOperators intervalIntegral

namespace DataDrivenDelayControl

/-! ## 1. Integral-Window Regression Identity & Scaling Invariance (Section 3.2 & Remark 1) -/

section IntegralWindow

variable {n m : Type*} [Fintype n] [Fintype m]

/-- Componentwise interval integral `∫ s in a..b, f s i`. -/
noncomputable def vint (f : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  fun i => ∫ s in a..b, f s i

theorem vint_add {f g : ℝ → n → ℝ} (hf : Continuous f) (hg : Continuous g) (a b : ℝ) :
    vint (fun s => f s + g s) a b = vint f a b + vint g a b := by
  ext i
  simp only [vint, Pi.add_apply]
  exact intervalIntegral.integral_add
    (((continuous_apply i).comp hf).intervalIntegrable _ _)
    (((continuous_apply i).comp hg).intervalIntegrable _ _)

theorem vint_sub {f g : ℝ → n → ℝ} (hf : Continuous f) (hg : Continuous g) (a b : ℝ) :
    vint (fun s => f s - g s) a b = vint f a b - vint g a b := by
  ext i
  simp only [vint, Pi.sub_apply]
  exact intervalIntegral.integral_sub
    (((continuous_apply i).comp hf).intervalIntegrable _ _)
    (((continuous_apply i).comp hg).intervalIntegrable _ _)

theorem vint_mulVec (M : Matrix m n ℝ) {f : ℝ → n → ℝ} (hf : Continuous f) (a b : ℝ) :
    vint (fun s => M *ᵥ f s) a b = M *ᵥ vint f a b := by
  ext i
  simp only [vint, mulVec, dotProduct]
  rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl fun j _ => ?_
    exact intervalIntegral.integral_const_mul (M i j) _
  · intro j _
    exact (continuous_const.mul ((continuous_apply j).comp hf)).intervalIntegrable _ _

theorem vint_deriv_eq_sub {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s)
    (hx' : Continuous x') (a b : ℝ) :
    vint x' a b = x b - x a := by
  ext i
  simp only [vint, Pi.sub_apply]
  exact integral_eq_sub_of_hasDerivAt (fun s _ => hasDerivAt_pi.1 (hx s) i)
    (((continuous_apply i).comp hx').intervalIntegrable _ _)

/-- **Eqs. (4)–(5) (Exact Derivative-Free Integral-Window Regression Identity):**
Integrating `ẋ(s) = A_* x(s) + A_{h*} x_h(s) + B_* u_h(s) + f_exc(s) + d_p(s)` over `[τ, τ + δ]`
with noisy states `x̃ = x + η` and `x̃_h = x_h + η_h` yields `y_m = A_* ∫x̃ + A_{h*} ∫x̃_h + B_* ∫u_h + d_m`
without differentiating `x̃`. -/
theorem integral_window_regression_identity {nu : Type*} [Fintype nu]
    (As Ahs : Matrix n n ℝ) (Bs : Matrix n nu ℝ)
    {x x' xh η ηh dp fexc : ℝ → n → ℝ} {uh : ℝ → nu → ℝ}
    (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    (hxh : Continuous xh) (hη : Continuous η) (hηh : Continuous ηh)
    (hdp : Continuous dp) (hfexc : Continuous fexc) (huh : Continuous uh)
    (hode : ∀ s, x' s = As *ᵥ x s + Ahs *ᵥ xh s + Bs *ᵥ uh s + fexc s + dp s)
    (τ δ : ℝ) (equad : n → ℝ) :
    let xtilde := fun s => x s + η s
    let xhtilde := fun s => xh s + ηh s
    let ym := xtilde (τ + δ) - xtilde τ - vint fexc τ (τ + δ)
    let wm_lin := As *ᵥ vint xtilde τ (τ + δ) + Ahs *ᵥ vint xhtilde τ (τ + δ)
                    + Bs *ᵥ vint uh τ (τ + δ) - equad
    let dm := (η (τ + δ) - η τ) - (As *ᵥ vint η τ (τ + δ) + Ahs *ᵥ vint ηh τ (τ + δ))
                + vint dp τ (τ + δ) + equad
    ym = wm_lin + dm := by
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun s => (hx s).continuousAt
  have hftc := vint_deriv_eq_sub hx hx' τ (τ + δ)
  have hode_int : vint x' τ (τ + δ)
      = As *ᵥ vint x τ (τ + δ) + Ahs *ᵥ vint xh τ (τ + δ) + Bs *ᵥ vint uh τ (τ + δ)
        + vint fexc τ (τ + δ) + vint dp τ (τ + δ) := by
    have heq : x' = fun s => (((As *ᵥ x s + Ahs *ᵥ xh s) + Bs *ᵥ uh s) + fexc s) + dp s := by
      funext s; rw [hode s]
    rw [heq,
      vint_add (by fun_prop) hdp,
      vint_add (by fun_prop) hfexc,
      vint_add (by fun_prop) (by fun_prop),
      vint_add (by fun_prop) (by fun_prop),
      vint_mulVec As hxc, vint_mulVec Ahs hxh, vint_mulVec Bs huh]
  dsimp only
  rw [vint_add hxc hη, vint_add hxh hηh, mulVec_add, mulVec_add]
  ext i
  have hi := congr_fun (hftc.symm.trans hode_int) i
  simp only [Pi.add_apply, Pi.sub_apply] at hi ⊢
  linarith

/-- **Eq. (6) (Residual Bound Arithmetic):** triangle-inequality combination of endpoint sensor
noise `≤ 2 η̄`, plant-weighted interior noise `≤ κ δ η̄`, process disturbance `≤ δ d̄_p`, and
quadrature bound `≤ ē_quad`. -/
theorem dm_norm_bound_arith {n_end n_int n_dp n_eq ηbar κ δ dpbar eqbar : ℝ}
    (hend : n_end ≤ 2 * ηbar) (hint : n_int ≤ κ * δ * ηbar)
    (hdp : n_dp ≤ δ * dpbar) (heq : n_eq ≤ eqbar) :
    n_end + n_int + n_dp + n_eq ≤ (2 + κ * δ) * ηbar + δ * dpbar + eqbar := by
  linarith

/-- **Remark 1(iii) (Common Step-Size Scaling Invariance of `𝒞`):** dividing `(Y_1, W_0)` by a
common window length `δ > 0` and `Δ_d` by `δ^2` leaves membership in `𝒞` unchanged. -/
theorem window_scaling_invariant {p M : Type*} [Fintype p] [Fintype M]
    (Y1 : Matrix n M ℝ) (W0 : Matrix p M ℝ) (Δd : Matrix n n ℝ) (Z : Matrix p n ℝ)
    {δ : ℝ} (hδ : 0 < δ) :
    ((δ⁻¹ ^ 2) • Δd - ((δ⁻¹ • Y1 - Zᵀ * (δ⁻¹ • W0)) * (δ⁻¹ • Y1 - Zᵀ * (δ⁻¹ • W0))ᵀ)).PosSemidef
      ↔ (Δd - (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ).PosSemidef := by
  have hrew : (δ⁻¹ • Y1 - Zᵀ * (δ⁻¹ • W0)) * (δ⁻¹ • Y1 - Zᵀ * (δ⁻¹ • W0))ᵀ
      = (δ⁻¹ ^ 2) • ((Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ) := by
    rw [Matrix.mul_smul, ← smul_sub, transpose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    ring_nf
  rw [hrew, ← smul_sub]
  rw [posSemidef_iff_real, posSemidef_iff_real]
  have hpos : 0 < δ⁻¹ ^ 2 := sq_pos_of_pos (inv_pos.2 hδ)
  constructor
  · rintro ⟨hsym, hnn⟩
    refine ⟨?_, fun x => ?_⟩
    · rw [transpose_smul] at hsym
      exact (smul_right_inj hpos.ne').1 hsym
    · have hx := hnn x
      rw [smul_mulVec, dotProduct_smul, smul_eq_mul] at hx
      exact nonneg_of_mul_nonneg_right hx hpos
  · rintro ⟨hsym, hnn⟩
    refine ⟨by rw [transpose_smul, hsym], fun x => ?_⟩
    rw [smul_mulVec, dotProduct_smul, smul_eq_mul]
    exact mul_nonneg hpos.le (hnn x)

/-- **Remark 1(iii) (Unequal Window Lengths Column-Weighted Equivalence):** when each window column `m`
is normalized by its own length `δ_m > 0` (`Ỹ_1 = Y_1 diag(δ_m⁻¹)`, `W̃_0 = W_0 diag(δ_m⁻¹)`),
preserving the exact plant set `𝒞` requires retaining the column weight `diag(δ_m^2)` in
`D̃_0 diag(δ_m^2) D̃_0ᵀ ≼ Δ_d` (whereas replacing `diag(δ_m^2)` by unweighted `I_M` generally alters `𝒞`). -/
theorem unequal_window_weighted_invariant {p M : Type*} [Fintype p] [Fintype M] [DecidableEq M]
    (Y1 : Matrix n M ℝ) (W0 : Matrix p M ℝ) (Δd : Matrix n n ℝ) (Z : Matrix p n ℝ)
    {δ : M → ℝ} (hδ : ∀ m, 0 < δ m) :
    let Λinv : Matrix M M ℝ := diagonal (fun m => (δ m)⁻¹)
    let Λsq  : Matrix M M ℝ := diagonal (fun m => (δ m) ^ 2)
    let Ytilde := Y1 * Λinv
    let Wtilde := W0 * Λinv
    (Δd - (Ytilde - Zᵀ * Wtilde) * Λsq * (Ytilde - Zᵀ * Wtilde)ᵀ).PosSemidef
      ↔ (Δd - (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ).PosSemidef := by
  intro Λinv Λsq Ytilde Wtilde
  have hsub : Ytilde - Zᵀ * Wtilde = (Y1 - Zᵀ * W0) * Λinv := by
    dsimp only [Ytilde, Wtilde]
    rw [Matrix.sub_mul, Matrix.mul_assoc]
  have hdiag_cancel : Λinv * Λsq * Λinvᵀ = (1 : Matrix M M ℝ) := by
    dsimp only [Λinv, Λsq]
    rw [diagonal_transpose, diagonal_mul_diagonal, diagonal_mul_diagonal]
    convert diagonal_one using 1
    congr 1; ext m
    have hm : δ m ≠ 0 := (hδ m).ne'
    field_simp [hm]
  have hprod : (Ytilde - Zᵀ * Wtilde) * Λsq * (Ytilde - Zᵀ * Wtilde)ᵀ
      = (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ := by
    rw [hsub, transpose_mul]
    calc (Y1 - Zᵀ * W0) * Λinv * Λsq * (Λinvᵀ * (Y1 - Zᵀ * W0)ᵀ)
        = (Y1 - Zᵀ * W0) * (Λinv * Λsq * Λinvᵀ) * (Y1 - Zᵀ * W0)ᵀ := by
            simp only [Matrix.mul_assoc]
      _ = (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ := by
            rw [hdiag_cancel, Matrix.mul_one]
  rw [hprod]

/-- **Remark 1(ii) (Counterexample to Sample-Only Curvature Bounds):**
For `x(t) = a (1 - cos(2π t / Δ))` (`a > 0`, `Δ > 0`), the grid samples `x(0) = x(Δ) = x(2Δ) = 0`,
the discrete second difference `x(2Δ) - 2 x(Δ) + x(0) = 0`, and the trapezoidal rule `(Δ/2)(x(0)+x(Δ)) = 0`
all vanish identically, yet the true integral is `∫_0^Δ x(t) dt = a Δ > 0`. -/
theorem sample_only_quadrature_counterexample {a Δ : ℝ} (ha : 0 < a) (hΔ : 0 < Δ) :
    let x := fun t : ℝ => a * (1 - Real.cos (2 * Real.pi * t / Δ))
    x 0 = 0
      ∧ x Δ = 0
      ∧ x (2 * Δ) - 2 * x Δ + x 0 = 0
      ∧ (Δ / 2) * (x 0 + x Δ) = 0
      ∧ (∫ t in (0 : ℝ)..Δ, x t) = a * Δ
      ∧ 0 < ∫ t in (0 : ℝ)..Δ, x t := by
  intro x
  have hΔ_ne : Δ ≠ 0 := hΔ.ne'
  have hpi_ne : Real.pi ≠ 0 := Real.pi_ne_zero
  have hx0 : x 0 = 0 := by simp [x]
  have hx1 : x Δ = 0 := by
    dsimp only [x]
    have harg : 2 * Real.pi * Δ / Δ = 2 * Real.pi := by field_simp [hΔ_ne]
    rw [harg, Real.cos_two_pi, sub_self, mul_zero]
  have hx2 : x (2 * Δ) = 0 := by
    dsimp only [x]
    have harg : 2 * Real.pi * (2 * Δ) / Δ = ((2 : ℕ) : ℝ) * (2 * Real.pi) := by
      push_cast; field_simp [hΔ_ne]
    rw [harg, Real.cos_nat_mul_two_pi 2, sub_self, mul_zero]
  have hint : (∫ t in (0 : ℝ)..Δ, x t) = a * Δ := by
    set F : ℝ → ℝ := fun t => a * (t - (Δ / (2 * Real.pi)) * Real.sin (2 * Real.pi * t / Δ))
    have hderiv : ∀ t, HasDerivAt F (x t) t := by
      intro t
      have hlin : HasDerivAt (fun s => 2 * Real.pi * s / Δ) (2 * Real.pi * 1 / Δ) t :=
        ((hasDerivAt_id t).const_mul (2 * Real.pi)).div_const Δ
      have hsin : HasDerivAt (fun s => Real.sin (2 * Real.pi * s / Δ))
          (Real.cos (2 * Real.pi * t / Δ) * (2 * Real.pi * 1 / Δ)) t :=
        (Real.hasDerivAt_sin _).comp t hlin
      have hinner := (hasDerivAt_id t).sub (hsin.const_mul (Δ / (2 * Real.pi)))
      refine (hinner.const_mul a).congr_deriv ?_
      dsimp only [x, id]
      field_simp [hΔ_ne, hpi_ne]
    have hcont : Continuous x := by dsimp only [x]; fun_prop
    rw [integral_eq_sub_of_hasDerivAt (fun t _ => hderiv t)
      (hcont.intervalIntegrable (μ := MeasureTheory.volume) 0 Δ)]
    dsimp only [F]
    have harg : 2 * Real.pi * Δ / Δ = 2 * Real.pi := by field_simp [hΔ_ne]
    rw [harg, Real.sin_two_pi]
    simp
  refine ⟨hx0, hx1, by linarith, by simp [hx0, hx1], hint, ?_⟩
  rw [hint]
  exact mul_pos ha hΔ

/-- **Remark 1(ii) (Intersample State Envelope):** if `(1/2) κ_A δ < 1` and every state `x(s)` on
a sub-cell of length `δ` satisfies `‖x(s)‖ ≤ x_end + (δ/2)(κ_A X_sup + R)` where `X_sup` bounds `‖x‖`
on that sub-cell, then `X_sup ≤ (x_end + (δ/2) R) / (1 - (1/2) κ_A δ)`. -/
theorem intersample_state_envelope {Xsup xend κA δ R : ℝ}
    (hstep : (1 / 2 : ℝ) * κA * δ < 1)
    (hbound : Xsup ≤ xend + (δ / 2) * (κA * Xsup + R)) :
    Xsup ≤ (xend + (δ / 2) * R) / (1 - (1 / 2) * κA * δ) := by
  have hden : 0 < 1 - (1 / 2) * κA * δ := by linarith
  rw [le_div_iff₀ hden]
  linarith

/-- **Remark 1(ii) (Exact Peano-Kernel `K_2(s)` ODE Trapezoidal Error Identity & Moments):**
On `[a, b]` with midpoint `m = (a + b)/2`, step `δ = b - a`, and non-negative Peano kernel
`K_2(s) = ((δ^2 / 4) - (s - m)^2) / 2`:
1. `K_2(s) ≥ 0` for all `s ∈ [a, b]` and `∫_a^b K_2(s) ds = (b - a)^3 / 12`;
2. Any constant input term `c_u` satisfies `∫_a^b (m - s) c_u ds = 0`;
3. For any `C^1` function `x` with `ẋ(s) = g(s) + c_u + d(s)` where `g` has continuous derivative `g'`
   and `d` is continuous (or integrable),
   `∫_a^b x(s) ds - ((b - a)/2)(x(a) + x(b)) = -∫_a^b K_2(s) g'(s) ds + ∫_a^b (m - s) d(s) ds`. -/
theorem trapezoidal_peano_kernel_identity {a b cu : ℝ} (_hab : a ≤ b)
    {x x' g g' d : ℝ → ℝ}
    (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    (hg : ∀ s, HasDerivAt g (g' s) s) (hg' : Continuous g')
    (hd : Continuous d)
    (hode : ∀ s, x' s = g s + cu + d s) :
    let m := (a + b) / 2
    let δ := b - a
    let K2 := fun s : ℝ => (δ ^ 2 / 4 - (s - m) ^ 2) / 2
    (∀ s, a ≤ s → s ≤ b → 0 ≤ K2 s)
      ∧ (∫ s in a..b, K2 s) = (b - a) ^ 3 / 12
      ∧ (∫ s in a..b, (m - s) * cu) = 0
      ∧ (∫ s in a..b, x s) - ((b - a) / 2) * (x a + x b)
          = -(∫ s in a..b, K2 s * g' s) + ∫ s in a..b, (m - s) * d s := by
  intro m δ K2
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun s => (hx s).continuousAt
  have hgc : Continuous g := continuous_iff_continuousAt.2 fun s => (hg s).continuousAt
  have hK2_nn : ∀ s, a ≤ s → s ≤ b → 0 ≤ K2 s := by
    intro s hsa hsb
    dsimp only [K2, δ, m]
    have h1 : (s - (a + b) / 2) ^ 2 ≤ ((b - a) / 2) ^ 2 := by nlinarith
    linarith
  have hK2_int : (∫ s in a..b, K2 s) = (b - a) ^ 3 / 12 := by
    set FK : ℝ → ℝ := fun s => ((δ ^ 2 / 4) * (s - m) - (s - m) ^ 3 / 3) / 2
    have hdFK : ∀ s, HasDerivAt FK (K2 s) s := by
      intro s
      have hsm : HasDerivAt (fun u => u - m) 1 s := by simpa using (hasDerivAt_id s).sub_const m
      have h1 := hsm.const_mul (δ ^ 2 / 4)
      have h2 := (hsm.pow 3).div_const 3
      refine ((h1.sub h2).div_const 2).congr_deriv ?_
      dsimp only [K2]; ring
    rw [integral_eq_sub_of_hasDerivAt (fun s _ => hdFK s)
      ((by dsimp only [K2]; fun_prop : Continuous K2).intervalIntegrable (μ := MeasureTheory.volume) a b)]
    dsimp only [FK, δ, m]; ring
  have hcu_int : (∫ s in a..b, (m - s) * cu) = 0 := by
    set Fc : ℝ → ℝ := fun s => -((s - m) ^ 2 / 2) * cu
    have hdFc : ∀ s, HasDerivAt Fc ((m - s) * cu) s := by
      intro s
      have hsm : HasDerivAt (fun u => u - m) 1 s := by simpa using (hasDerivAt_id s).sub_const m
      refine (((hsm.pow 2).div_const 2).neg.mul_const cu).congr_deriv ?_
      ring
    rw [integral_eq_sub_of_hasDerivAt (fun s _ => hdFc s)
      ((by fun_prop : Continuous fun s => (m - s) * cu).intervalIntegrable (μ := MeasureTheory.volume) a b)]
    dsimp only [Fc, m]; ring
  -- Step 1: First-order trapezoidal integration by parts: `∫ x - (δ/2)(x a + x b) = ∫ (m - s) x'(s) ds`
  have htrap1 : (∫ s in a..b, x s) - ((b - a) / 2) * (x a + x b)
      = ∫ s in a..b, (m - s) * x' s := by
    set F1 : ℝ → ℝ := fun s => (s - m) * x s
    have hdF1 : ∀ s, HasDerivAt F1 (x s + (s - m) * x' s) s := by
      intro s
      have hsm : HasDerivAt (fun u => u - m) 1 s := by simpa using (hasDerivAt_id s).sub_const m
      exact (hsm.mul (hx s)).congr_deriv (by ring)
    have i_x : IntervalIntegrable x MeasureTheory.volume a b := hxc.intervalIntegrable a b
    have i_sx : IntervalIntegrable (fun s => (s - m) * x' s) MeasureTheory.volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have hftc1 := integral_eq_sub_of_hasDerivAt (fun s _ => hdF1 s) (i_x.add i_sx)
    rw [intervalIntegral.integral_add i_x i_sx] at hftc1
    have hneg_sx : (∫ s in a..b, (m - s) * x' s) = -(∫ s in a..b, (s - m) * x' s) := by
      have : (fun s => (m - s) * x' s) = fun s => -((s - m) * x' s) := by ext s; ring
      rw [this, intervalIntegral.integral_neg]
    rw [hneg_sx]
    dsimp only [F1, m] at hftc1
    linarith
  -- Step 2: Second integration by parts on smooth `g`: `∫ (m - s) g(s) ds = -∫ K2(s) g'(s) ds`
  have hpeano_g : (∫ s in a..b, (m - s) * g s) = -(∫ s in a..b, K2 s * g' s) := by
    set F2 : ℝ → ℝ := fun s => K2 s * g s
    have hdK2 : ∀ s, HasDerivAt K2 (m - s) s := by
      intro s
      have hsm : HasDerivAt (fun u => u - m) 1 s := by simpa using (hasDerivAt_id s).sub_const m
      have h1 := ((hasDerivAt_const s (δ ^ 2 / 4)).sub (hsm.pow 2)).div_const 2
      exact h1.congr_deriv (by ring)
    have hdF2 : ∀ s, HasDerivAt F2 ((m - s) * g s + K2 s * g' s) s :=
      fun s => (hdK2 s).mul (hg s)
    have i_mg : IntervalIntegrable (fun s => (m - s) * g s) MeasureTheory.volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have i_kg : IntervalIntegrable (fun s => K2 s * g' s) MeasureTheory.volume a b :=
      (by dsimp only [K2]; fun_prop : Continuous _).intervalIntegrable a b
    have hftc2 := integral_eq_sub_of_hasDerivAt (fun s _ => hdF2 s) (i_mg.add i_kg)
    rw [intervalIntegral.integral_add i_mg i_kg] at hftc2
    have hF2_end : F2 b - F2 a = 0 := by dsimp only [F2, K2, δ, m]; ring
    linarith
  -- Combine `x' s = g s + cu + d s`:
  have hsplit : (∫ s in a..b, (m - s) * x' s)
      = (∫ s in a..b, (m - s) * g s) + (∫ s in a..b, (m - s) * cu) + ∫ s in a..b, (m - s) * d s := by
    have heq : (fun s => (m - s) * x' s)
        = fun s => ((m - s) * g s + (m - s) * cu) + (m - s) * d s := by
      ext s; rw [hode s]; ring
    have ig : IntervalIntegrable (fun s => (m - s) * g s) MeasureTheory.volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have ic : IntervalIntegrable (fun s => (m - s) * cu) MeasureTheory.volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have id_int : IntervalIntegrable (fun s => (m - s) * d s) MeasureTheory.volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    rw [heq, intervalIntegral.integral_add (ig.add ic) id_int, intervalIntegral.integral_add ig ic]
  refine ⟨hK2_nn, hK2_int, hcu_int, ?_⟩
  rw [htrap1, hsplit, hpeano_g, hcu_int, add_zero]

end IntegralWindow

/-! ## 2. Proposition 1 & Appendix A.1: Data-Consistent Matrix Ellipsoid -/

section MatrixEllipsoid

variable {n p M : Type*} [Fintype n] [Fintype p] [Fintype M]

/-- **Proposition 1 (Step 1a):** full row rank of `W_0` (`ker(W_0ᵀ) = {0}`) implies `A = W_0 W_0ᵀ ≻ 0`. -/
theorem prop1_gramian_posDef (W0 : Matrix p M ℝ)
    (hrank : ∀ v : p → ℝ, v ≠ 0 → W0ᵀ *ᵥ v ≠ 0) :
    (W0 * W0ᵀ).PosDef := by
  rw [posDef_iff_real]
  refine ⟨by rw [transpose_mul, transpose_transpose], fun v hv => ?_⟩
  have hq : v ⬝ᵥ (W0 * W0ᵀ) *ᵥ v = (W0ᵀ *ᵥ v) ⬝ᵥ (W0ᵀ *ᵥ v) := by
    rw [← mulVec_mulVec, dot_mulVec_transpose, dotProduct_comm]
  rw [hq]
  exact dot_self_pos (hrank v hv)

/-- **Proposition 1 (Step 1b & Step 2):** true plant `Z_*ᵀ` belongs to `𝒞` when `D_0 D_0ᵀ ≼ Δ_d`. -/
theorem prop1_true_plant_mem (Y1 D0 : Matrix n M ℝ) (W0 : Matrix p M ℝ)
    (Zs : Matrix p n ℝ) (Δd : Matrix n n ℝ)
    (hreg : Y1 = Zsᵀ * W0 + D0) (hD : (Δd - D0 * D0ᵀ).PosSemidef) :
    (Δd - (Y1 - Zsᵀ * W0) * (Y1 - Zsᵀ * W0)ᵀ).PosSemidef := by
  have heq : Y1 - Zsᵀ * W0 = D0 := by rw [hreg, add_sub_cancel_left]
  rwa [heq]

/-- **Proposition 1 (Step 1c):** orthogonal-projector decomposition
`Q := Bᵀ A⁻¹ B - C = Δ_d - D_0 (I_M - Π_W) D_0ᵀ ≽ 0` when `Y_1 = Z_*ᵀ W_0 + D_0` and `D_0 D_0ᵀ ≼ Δ_d`. -/
theorem prop1_Q_posSemidef [DecidableEq p] [DecidableEq M]
    (Y1 D0 : Matrix n M ℝ) (W0 : Matrix p M ℝ) (Zs : Matrix p n ℝ) (Δd : Matrix n n ℝ)
    (hreg : Y1 = Zsᵀ * W0 + D0) (hA : (W0 * W0ᵀ).PosDef)
    (hD : (Δd - D0 * D0ᵀ).PosSemidef) :
    let A := W0 * W0ᵀ
    let B := -(W0 * Y1ᵀ)
    let C := Y1 * Y1ᵀ - Δd
    let Q := Bᵀ * A⁻¹ * B - C
    Q.PosSemidef := by
  intro A B C Q
  set PiW : Matrix M M ℝ := W0ᵀ * A⁻¹ * W0
  have hAsym : Aᵀ = A := hA.rsymm
  have hAinv_sym : A⁻¹ᵀ = A⁻¹ := inv_symm hAsym
  have hPisym : PiWᵀ = PiW := by
    simp only [PiW, transpose_mul, transpose_transpose, hAinv_sym, Matrix.mul_assoc]
  have hW_ann : W0 * (1 - PiW) = 0 := by
    simp only [PiW, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc]
    have hWA : W0 * W0ᵀ * A⁻¹ = 1 := mul_nonsing_inv A hA.rdet
    rw [hWA, Matrix.one_mul, sub_self]
  have hPi_idem : (1 - PiW) * (1 - PiW) = 1 - PiW := by
    have hPi2 : PiW * PiW = PiW := by
      simp only [PiW]
      calc W0ᵀ * A⁻¹ * W0 * (W0ᵀ * A⁻¹ * W0)
          = W0ᵀ * A⁻¹ * ((W0 * W0ᵀ) * A⁻¹) * W0 := by simp only [Matrix.mul_assoc]
        _ = W0ᵀ * A⁻¹ * (1 : Matrix p p ℝ) * W0 := by rw [mul_nonsing_inv A hA.rdet]
        _ = PiW := by simp [PiW]
    simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_one, Matrix.one_mul, hPi2]
    abel
  have hY_ann : Y1 * (1 - PiW) = D0 * (1 - PiW) := by
    rw [hreg, Matrix.add_mul, Matrix.mul_assoc, hW_ann, Matrix.mul_zero, zero_add]
  have hQ_eq : Q = (Δd - D0 * D0ᵀ) + D0 * PiW * D0ᵀ := by
    have hBB : Bᵀ * A⁻¹ * B = Y1 * PiW * Y1ᵀ := by
      simp only [B, PiW, transpose_neg, transpose_mul, transpose_transpose, Matrix.neg_mul,
        Matrix.mul_neg, neg_neg, Matrix.mul_assoc]
    have hYPi : Y1 * (1 - PiW) * Y1ᵀ = D0 * (1 - PiW) * D0ᵀ := by
      have hidem_tr : (1 - PiW) * (1 - PiW)ᵀ = 1 - PiW := by
        rw [transpose_sub, transpose_one, hPisym, hPi_idem]
      calc Y1 * (1 - PiW) * Y1ᵀ
          = Y1 * ((1 - PiW) * (1 - PiW)ᵀ) * Y1ᵀ := by rw [hidem_tr]
        _ = (Y1 * (1 - PiW)) * (Y1 * (1 - PiW))ᵀ := by
              rw [transpose_mul]; simp only [Matrix.mul_assoc]
        _ = (D0 * (1 - PiW)) * (D0 * (1 - PiW))ᵀ := by rw [hY_ann]
        _ = D0 * ((1 - PiW) * (1 - PiW)ᵀ) * D0ᵀ := by
              rw [transpose_mul]; simp only [Matrix.mul_assoc]
        _ = D0 * (1 - PiW) * D0ᵀ := by rw [hidem_tr]
    have hexpY : Y1 * (1 - PiW) * Y1ᵀ = Y1 * Y1ᵀ - Y1 * PiW * Y1ᵀ := by
      rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul]
    have hexpD : D0 * (1 - PiW) * D0ᵀ = D0 * D0ᵀ - D0 * PiW * D0ᵀ := by
      rw [Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul]
    rw [hexpY, hexpD] at hYPi
    simp only [Q, C, hBB]
    calc Y1 * PiW * Y1ᵀ - (Y1 * Y1ᵀ - Δd)
        = Δd - (Y1 * Y1ᵀ - Y1 * PiW * Y1ᵀ) := by abel
      _ = Δd - (D0 * D0ᵀ - D0 * PiW * D0ᵀ) := by rw [hYPi]
      _ = (Δd - D0 * D0ᵀ) + D0 * PiW * D0ᵀ := by abel
  rw [hQ_eq, posSemidef_iff_real]
  have hAinv_pd : A⁻¹.PosDef := posDef_inv hA
  refine ⟨?_, fun x => ?_⟩
  · rw [transpose_add, hD.rsymm, transpose_mul, transpose_mul, transpose_transpose, hPisym]
    simp only [Matrix.mul_assoc]
  · rw [add_mulVec, dotProduct_add]
    have h1 := hD.rnonneg x
    have h2 : 0 ≤ x ⬝ᵥ (D0 * PiW * D0ᵀ) *ᵥ x := by
      have heq : D0 * PiW * D0ᵀ = (W0 * D0ᵀ)ᵀ * A⁻¹ * (W0 * D0ᵀ) := by
        simp only [PiW, transpose_mul, transpose_transpose, Matrix.mul_assoc]
      rw [heq, quad_conj (W0 * D0ᵀ) A⁻¹ x]
      exact hAinv_pd.rnonneg _
    linarith

/-- **Proposition 1 (Step 2, Eq. (7) First Equality):** exact equivalence between
`(Y_1 - Zᵀ W_0)(Y_1 - Zᵀ W_0)ᵀ ≼ Δ_d` and `(Z - Z_c)ᵀ A (Z - Z_c) ≼ Q`. -/
theorem prop1_ellipsoid_quadratic_iff [DecidableEq p]
    (Y1 : Matrix n M ℝ) (W0 : Matrix p M ℝ) (Δd : Matrix n n ℝ)
    (hA : (W0 * W0ᵀ).PosDef) (_hΔ : Δdᵀ = Δd) (Z : Matrix p n ℝ) :
    let A := W0 * W0ᵀ
    let B := -(W0 * Y1ᵀ)
    let C := Y1 * Y1ᵀ - Δd
    let Zc := -(A⁻¹ * B)
    let Q := Bᵀ * A⁻¹ * B - C
    (Δd - (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ).PosSemidef
      ↔ (Q - (Z - Zc)ᵀ * A * (Z - Zc)).PosSemidef := by
  intro A B C Zc Q
  have hident : Δd - (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ = Q - (Z - Zc)ᵀ * A * (Z - Zc) := by
    have hAZc : A * Zc = -B := by
      dsimp only [Zc]
      rw [Matrix.mul_neg, ← Matrix.mul_assoc, mul_nonsing_inv A hA.rdet, Matrix.one_mul]
    have hZcT_A : Zcᵀ * A = -Bᵀ := by
      have := congrArg Matrix.transpose hAZc
      rwa [transpose_mul, hA.rsymm, transpose_neg] at this
    have hZcT_AZc : Zcᵀ * A * Zc = Bᵀ * A⁻¹ * B := by
      rw [hZcT_A, Matrix.neg_mul]
      dsimp only [Zc]
      rw [Matrix.mul_neg, neg_neg, Matrix.mul_assoc]
    have hBt : Bᵀ = -(Y1 * W0ᵀ) := by
      dsimp only [B]
      rw [transpose_neg, transpose_mul, transpose_transpose]
    have hLHS : Δd - (Y1 - Zᵀ * W0) * (Y1 - Zᵀ * W0)ᵀ
        = -C - Zᵀ * B - Bᵀ * Z - Zᵀ * A * Z := by
      rw [transpose_sub, transpose_mul, transpose_transpose,
        Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, hBt]
      dsimp only [A, B, C]
      simp only [Matrix.mul_neg, Matrix.neg_mul, Matrix.mul_assoc]
      abel
    have hRHS : Q - (Z - Zc)ᵀ * A * (Z - Zc)
        = -C - Zᵀ * B - Bᵀ * Z - Zᵀ * A * Z := by
      rw [transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.sub_mul, Matrix.sub_mul,
        hZcT_AZc, hZcT_A, Matrix.mul_assoc Zᵀ A Zc, hAZc]
      dsimp only [Q]
      simp only [Matrix.mul_neg, Matrix.neg_mul]
      abel
    rw [hLHS, hRHS]
  rw [hident]

/-- **Proposition 1 (Step 3a, Forward Inclusion `ℰ ⊆ 𝒞`):** -/
theorem prop1_ellipsoid_param_subset [DecidableEq n] [DecidableEq p]
    {A : Matrix p p ℝ} {Q : Matrix n n ℝ} {Ahalf : Matrix p p ℝ} {Qhalf : Matrix n n ℝ}
    (hAsym : Ahalfᵀ = Ahalf) (hAu : IsUnit Ahalf.det) (hAsq : Ahalf * Ahalf = A)
    (hQsym : Qhalfᵀ = Qhalf) (hQsq : Qhalf * Qhalf = Q)
    (Zc : Matrix p n ℝ) {Υ : Matrix p n ℝ} (hΥ : (1 - Υᵀ * Υ).PosSemidef) :
    let Z : Matrix p n ℝ := Zc + Ahalf⁻¹ * Υ * Qhalf
    (Q - (Z - Zc)ᵀ * A * (Z - Zc)).PosSemidef := by
  intro Z
  have hZZc : Z - Zc = Ahalf⁻¹ * Υ * Qhalf := add_sub_cancel_left _ _
  have hprod : (Z - Zc)ᵀ * A * (Z - Zc) = Qhalf * (Υᵀ * Υ) * Qhalf := by
    rw [hZZc, ← hAsq, transpose_mul, transpose_mul, inv_symm hAsym, hQsym]
    have h1 : Ahalf⁻¹ * Ahalf = 1 := nonsing_inv_mul Ahalf hAu
    have h2 : Ahalf * Ahalf⁻¹ = 1 := mul_nonsing_inv Ahalf hAu
    calc Qhalf * (Υᵀ * Ahalf⁻¹) * (Ahalf * Ahalf) * (Ahalf⁻¹ * Υ * Qhalf)
        = Qhalf * Υᵀ * (Ahalf⁻¹ * Ahalf) * (Ahalf * Ahalf⁻¹) * Υ * Qhalf := by
            simp only [Matrix.mul_assoc]
      _ = Qhalf * (Υᵀ * Υ) * Qhalf := by
            rw [h1, h2]; simp only [Matrix.mul_one, Matrix.mul_assoc]
  have hdiff : Q - (Z - Zc)ᵀ * A * (Z - Zc) = Qhalfᵀ * (1 - Υᵀ * Υ) * Qhalf := by
    rw [hprod, hQsym, ← hQsq, Matrix.mul_sub, Matrix.mul_one, Matrix.sub_mul]
  rw [hdiff, posSemidef_iff_real]
  refine ⟨?_, fun x => ?_⟩
  · rw [transpose_mul, transpose_mul, transpose_transpose, hΥ.rsymm, Matrix.mul_assoc]
  · rw [quad_conj Qhalf (1 - Υᵀ * Υ) x]
    exact hΥ.rnonneg _

/-- **Proposition 1 (Step 3b, Reverse Inclusion `𝒞 ⊆ ℰ` including Rank-Deficient `Q ≽ 0`):** -/
theorem prop1_ellipsoid_param_complete [DecidableEq n] [DecidableEq p]
    {A Ahalf : Matrix p p ℝ} {Q U : Matrix n n ℝ} {σ : n → ℝ}
    (hAsym : Ahalfᵀ = Ahalf) (hAu : IsUnit Ahalf.det) (hAsq : Ahalf * Ahalf = A)
    (hUtU : Uᵀ * U = 1) (hUUt : U * Uᵀ = 1) (_hσ : ∀ i, 0 ≤ σ i)
    (hQ : Q = U * diagonal (fun i => σ i ^ 2) * Uᵀ)
    {Zc Z : Matrix p n ℝ} (hZ : (Q - (Z - Zc)ᵀ * A * (Z - Zc)).PosSemidef) :
    let Qhalf := U * diagonal σ * Uᵀ
    ∃ Υ : Matrix p n ℝ, (1 - Υᵀ * Υ).PosSemidef ∧
      Zᵀ = Zcᵀ + Qhalf * Υᵀ * Ahalf⁻¹ := by
  intro Qhalf
  classical
  set σplus : n → ℝ := fun i => if σ i = 0 then 0 else (σ i)⁻¹
  set W : Matrix p n ℝ := Ahalf * (Z - Zc) * U
  set Υ : Matrix p n ℝ := W * diagonal σplus * Uᵀ
  refine ⟨Υ, ?_, ?_⟩
  · have hsym : (1 - Υᵀ * Υ)ᵀ = 1 - Υᵀ * Υ := by
      rw [transpose_sub, transpose_one, transpose_mul, transpose_transpose]
    rw [posSemidef_iff_real]
    refine ⟨hsym, fun v => ?_⟩
    set y : n → ℝ := Uᵀ *ᵥ v
    set yplus : n → ℝ := diagonal σplus *ᵥ y
    have hz_quad := hZ.rnonneg (U *ᵥ yplus)
    rw [sub_mulVec, dotProduct_sub] at hz_quad
    have hQ_eval : (U *ᵥ yplus) ⬝ᵥ Q *ᵥ (U *ᵥ yplus)
        = ∑ i : n, (if σ i = 0 then (0 : ℝ) else 1) * (y i) ^ 2 := by
      rw [hQ]
      have h1 : Uᵀ *ᵥ (U *ᵥ yplus) = yplus := by rw [mulVec_mulVec, hUtU, one_mulVec]
      have h2 : (U *ᵥ yplus) ⬝ᵥ (U * diagonal (fun i => σ i ^ 2) * Uᵀ) *ᵥ (U *ᵥ yplus)
          = yplus ⬝ᵥ diagonal (fun i => σ i ^ 2) *ᵥ yplus := by
        have := quad_conj Uᵀ (diagonal (fun i => σ i ^ 2)) (U *ᵥ yplus)
        rwa [transpose_transpose, h1] at this
      rw [h2]
      simp only [yplus, mulVec_diagonal, dotProduct]
      refine Finset.sum_congr rfl fun i _ => ?_
      simp only [σplus]
      split_ifs with h0
      · simp [h0]
      · field_simp [h0]
    have hW_eval : (U *ᵥ yplus) ⬝ᵥ ((Z - Zc)ᵀ * A * (Z - Zc)) *ᵥ (U *ᵥ yplus)
        = v ⬝ᵥ (Υᵀ * Υ) *ᵥ v := by
      have h1 : (Z - Zc)ᵀ * A * (Z - Zc) = (Ahalf * (Z - Zc))ᵀ * (Ahalf * (Z - Zc)) := by
        rw [transpose_mul, hAsym, ← hAsq]
        simp only [Matrix.mul_assoc]
      rw [h1, quad_mtm (Ahalf * (Z - Zc)) (U *ᵥ yplus), quad_mtm Υ v]
      have hWy : (Ahalf * (Z - Zc)) *ᵥ (U *ᵥ yplus) = Υ *ᵥ v := by
        simp only [Υ, W, yplus, y, ← mulVec_mulVec]
      rw [hWy]
    have hle_sum : ∑ i : n, (if σ i = 0 then (0 : ℝ) else 1) * (y i) ^ 2 ≤ v ⬝ᵥ v := by
      have hv_norm : v ⬝ᵥ v = ∑ i : n, (y i) ^ 2 := by
        have hyt : y ⬝ᵥ y = v ⬝ᵥ v := by
          have := quad_mtm Uᵀ v
          rw [transpose_transpose, hUUt, one_mulVec] at this
          exact this.symm
        simpa [dotProduct, sq] using hyt.symm
      rw [hv_norm]
      refine Finset.sum_le_sum fun i _ => ?_
      split_ifs
      · simp [sq_nonneg]
      · linarith
    rw [sub_mulVec, one_mulVec, dotProduct_sub]
    linarith
  · have hW_zero : ∀ i : n, σ i = 0 → ∀ k : p, W k i = 0 := by
      intro i hi0 k
      set ei : n → ℝ := Pi.single i 1
      have hz_ei := hZ.rnonneg (U *ᵥ ei)
      rw [sub_mulVec, dotProduct_sub] at hz_ei
      have hQ0 : (U *ᵥ ei) ⬝ᵥ Q *ᵥ (U *ᵥ ei) = 0 := by
        rw [hQ]
        have h1 : Uᵀ *ᵥ (U *ᵥ ei) = ei := by rw [mulVec_mulVec, hUtU, one_mulVec]
        have h2 : (U *ᵥ ei) ⬝ᵥ (U * diagonal (fun j => σ j ^ 2) * Uᵀ) *ᵥ (U *ᵥ ei)
            = ei ⬝ᵥ diagonal (fun j => σ j ^ 2) *ᵥ ei := by
          have := quad_conj Uᵀ (diagonal (fun j => σ j ^ 2)) (U *ᵥ ei)
          rwa [transpose_transpose, h1] at this
        rw [h2]
        simp [ei, hi0]
      have hW_norm : (U *ᵥ ei) ⬝ᵥ ((Z - Zc)ᵀ * A * (Z - Zc)) *ᵥ (U *ᵥ ei)
          = (W *ᵥ ei) ⬝ᵥ (W *ᵥ ei) := by
        have h1 : (Z - Zc)ᵀ * A * (Z - Zc) = (Ahalf * (Z - Zc))ᵀ * (Ahalf * (Z - Zc)) := by
          rw [transpose_mul, hAsym, ← hAsq]; simp only [Matrix.mul_assoc]
        rw [h1, quad_mtm (Ahalf * (Z - Zc)) (U *ᵥ ei)]
        have hWe : (Ahalf * (Z - Zc)) *ᵥ (U *ᵥ ei) = W *ᵥ ei := by
          simp only [W, ← mulVec_mulVec]
        rw [hWe]
      rw [hQ0, hW_norm] at hz_ei
      have hle0 : (W *ᵥ ei) ⬝ᵥ (W *ᵥ ei) ≤ 0 := by linarith
      have heq0 : W *ᵥ ei = 0 :=
        dotProduct_self_eq_zero.1 (le_antisymm hle0 (dot_self_nonneg _))
      have hki := congr_fun heq0 k
      simpa [ei, mulVec] using hki
    have hW_diag : W * diagonal (fun i => σplus i * σ i) = W := by
      ext k i
      simp only [mul_diagonal, σplus]
      split_ifs with hi0
      · simp [hW_zero i hi0 k]
      · rw [inv_mul_cancel₀ hi0, mul_one]
    have hΥQ : Υ * Qhalf = Ahalf * (Z - Zc) := by
      calc (W * diagonal σplus * Uᵀ) * (U * diagonal σ * Uᵀ)
          = W * diagonal σplus * (Uᵀ * U) * diagonal σ * Uᵀ := by simp only [Matrix.mul_assoc]
        _ = W * (diagonal σplus * diagonal σ) * Uᵀ := by
              rw [hUtU, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = W * diagonal (fun i => σplus i * σ i) * Uᵀ := by rw [diagonal_mul_diagonal]
        _ = W * Uᵀ := by rw [hW_diag]
        _ = Ahalf * (Z - Zc) * (U * Uᵀ) := by simp only [W, Matrix.mul_assoc]
        _ = Ahalf * (Z - Zc) := by rw [hUUt, Matrix.mul_one]
    have hQhalf_sym : Qhalfᵀ = Qhalf := by
      simp only [Qhalf, transpose_mul, transpose_transpose, diagonal_transpose, Matrix.mul_assoc]
    have htr : Qhalf * Υᵀ = (Z - Zc)ᵀ * Ahalf := by
      calc Qhalf * Υᵀ = Qhalfᵀ * Υᵀ := by rw [hQhalf_sym]
        _ = (Υ * Qhalf)ᵀ := (transpose_mul Υ Qhalf).symm
        _ = (Ahalf * (Z - Zc))ᵀ := by rw [hΥQ]
        _ = (Z - Zc)ᵀ * Ahalf := by rw [transpose_mul, hAsym]
    have hmul : Qhalf * Υᵀ * Ahalf⁻¹ = Zᵀ - Zcᵀ := by
      calc Qhalf * Υᵀ * Ahalf⁻¹
          = ((Z - Zc)ᵀ * Ahalf) * Ahalf⁻¹ := by rw [htr]
        _ = (Z - Zc)ᵀ * (Ahalf * Ahalf⁻¹) := by rw [Matrix.mul_assoc]
        _ = Zᵀ - Zcᵀ := by rw [mul_nonsing_inv Ahalf hAu, Matrix.mul_one, transpose_sub]
    rw [hmul]
    abel

/-- **Proposition 1 (Step 4, Eq. (8)):** closed-loop mapping `[A, B] ↦ [A, B K]` via `S_K = diag(I_n, K)`. -/
theorem prop1_closed_loop_map [DecidableEq n] {nu : Type*} [Fintype nu]
    (Ac : Matrix n n ℝ) (Bc : Matrix n nu ℝ) (Qhalf : Matrix n n ℝ)
    (AhalfInv : Matrix (n ⊕ nu) (n ⊕ nu) ℝ) (Υ : Matrix (n ⊕ nu) n ℝ) (K : Matrix nu n ℝ) :
    let SK : Matrix (n ⊕ nu) (n ⊕ n) ℝ := fromBlocks 1 0 0 K
    (fromCols Ac Bc + Qhalf * Υᵀ * AhalfInv) * SK
      = fromCols Ac (Bc * K) + Qhalf * Υᵀ * (AhalfInv * SK) := by
  intro SK
  have h1 : fromCols Ac Bc * SK = fromCols Ac (Bc * K) := by
    simp only [SK, fromCols_mul_fromBlocks, Matrix.mul_one, Matrix.mul_zero, add_zero, zero_add]
  rw [Matrix.add_mul, h1, Matrix.mul_assoc, Matrix.mul_assoc]

end MatrixEllipsoid

/-! ## 3. Lemma 1 & Appendix A.2: Strict Petersen's Lemma -/

section PetersensLemma

variable {q r1 r2 : Type*} [Fintype q] [Fintype r1] [Fintype r2]

/-- Norm-contraction equivalence: `(1 - Δᵀ Δ).PosSemidef ↔ ∀ x, ‖Δ x‖_2^2 ≤ ‖x‖_2^2`. -/
theorem contraction_iff_norm_le [DecidableEq r2] (Δ : Matrix r1 r2 ℝ) :
    (1 - Δᵀ * Δ).PosSemidef ↔ ∀ x : r2 → ℝ, (Δ *ᵥ x) ⬝ᵥ (Δ *ᵥ x) ≤ x ⬝ᵥ x := by
  rw [posSemidef_iff_real]
  have hsym : (1 - Δᵀ * Δ)ᵀ = 1 - Δᵀ * Δ := by
    rw [transpose_sub, transpose_one, transpose_mul, transpose_transpose]
  constructor
  · rintro ⟨_, hnn⟩ x
    have hx := hnn x
    rw [sub_mulVec, one_mulVec, dotProduct_sub, quad_mtm Δ x] at hx
    linarith
  · intro hle
    refine ⟨hsym, fun x => ?_⟩
    rw [sub_mulVec, one_mulVec, dotProduct_sub, quad_mtm Δ x]
    linarith [hle x]

/-- **Lemma 1 (Sufficiency, Appendix A.2):** -/
theorem lemma1_petersen_quad_bound [DecidableEq r2]
    (M : Matrix q q ℝ) (E : Matrix q r1 ℝ) (G : Matrix r2 q ℝ)
    {Δ : Matrix r1 r2 ℝ} (hΔ : (1 - Δᵀ * Δ).PosSemidef) {lam : ℝ} (hlam : 0 < lam)
    (v : q → ℝ) :
    v ⬝ᵥ (M + (E * Δ * G + (E * Δ * G)ᵀ)) *ᵥ v
      ≤ v ⬝ᵥ (M + lam • (E * Eᵀ) + lam⁻¹ • (Gᵀ * G)) *ᵥ v := by
  set a : r1 → ℝ := Eᵀ *ᵥ v
  set b : r1 → ℝ := Δ *ᵥ (G *ᵥ v)
  have hsq : 0 ≤ (lam • a - b) ⬝ᵥ (lam • a - b) := dot_self_nonneg _
  have hexp : (lam • a - b) ⬝ᵥ (lam • a - b)
      = lam ^ 2 * (a ⬝ᵥ a) - 2 * lam * (a ⬝ᵥ b) + (b ⬝ᵥ b) := by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    rw [dotProduct_comm b a]
    ring
  have hb_le : b ⬝ᵥ b ≤ (G *ᵥ v) ⬝ᵥ (G *ᵥ v) :=
    (contraction_iff_norm_le Δ).1 hΔ (G *ᵥ v)
  have hcross : 2 * (a ⬝ᵥ b) ≤ lam * (a ⬝ᵥ a) + lam⁻¹ * ((G *ᵥ v) ⬝ᵥ (G *ᵥ v)) := by
    have h1 : 2 * lam * (a ⬝ᵥ b) ≤ lam ^ 2 * (a ⬝ᵥ a) + ((G *ᵥ v) ⬝ᵥ (G *ᵥ v)) := by linarith
    have h2 := mul_le_mul_of_nonneg_left h1 (inv_pos.2 hlam).le
    have hl1 : lam⁻¹ * (2 * lam * (a ⬝ᵥ b)) = 2 * (a ⬝ᵥ b) := by field_simp
    have hl2 : lam⁻¹ * (lam ^ 2 * (a ⬝ᵥ a) + (G *ᵥ v) ⬝ᵥ (G *ᵥ v))
        = lam * (a ⬝ᵥ a) + lam⁻¹ * ((G *ᵥ v) ⬝ᵥ (G *ᵥ v)) := by field_simp
    linarith
  have hLHS : v ⬝ᵥ (M + (E * Δ * G + (E * Δ * G)ᵀ)) *ᵥ v
      = v ⬝ᵥ M *ᵥ v + 2 * (a ⬝ᵥ b) := by
    rw [add_mulVec, dotProduct_add]
    have hsym_q : v ⬝ᵥ (E * Δ * G + (E * Δ * G)ᵀ) *ᵥ v = 2 * (v ⬝ᵥ (E * Δ * G) *ᵥ v) :=
      quad_symmPart (E * Δ * G) v
    have hab : v ⬝ᵥ (E * Δ * G) *ᵥ v = a ⬝ᵥ b := by
      simp only [a, b, Matrix.mul_assoc, ← mulVec_mulVec, dot_mulVec_transpose E v _,
        dotProduct_comm]
    rw [hsym_q, hab]
  have hRHS : v ⬝ᵥ (M + lam • (E * Eᵀ) + lam⁻¹ • (Gᵀ * G)) *ᵥ v
      = v ⬝ᵥ M *ᵥ v + lam * (a ⬝ᵥ a) + lam⁻¹ * ((G *ᵥ v) ⬝ᵥ (G *ᵥ v)) := by
    simp only [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul, smul_eq_mul]
    have haa : v ⬝ᵥ (E * Eᵀ) *ᵥ v = a ⬝ᵥ a := by
      have := quad_mtm Eᵀ v
      rwa [transpose_transpose] at this
    have hgg : v ⬝ᵥ (Gᵀ * G) *ᵥ v = (G *ᵥ v) ⬝ᵥ (G *ᵥ v) := quad_mtm G v
    rw [haa, hgg]
  linarith

theorem lemma1_petersen_suff [DecidableEq r2] {M : Matrix q q ℝ} (hMsym : Mᵀ = M)
    (E : Matrix q r1 ℝ) (G : Matrix r2 q ℝ) {lam : ℝ} (hlam : 0 < lam)
    (hLMI : (-(M + lam • (E * Eᵀ) + lam⁻¹ • (Gᵀ * G))).PosDef)
    {Δ : Matrix r1 r2 ℝ} (hΔ : (1 - Δᵀ * Δ).PosSemidef) :
    (-(M + (E * Δ * G + (E * Δ * G)ᵀ))).PosDef := by
  rw [posDef_iff_real]
  refine ⟨?_, fun v hv => ?_⟩
  · rw [transpose_neg, transpose_add, hMsym, transpose_add, transpose_transpose,
      add_comm (E * Δ * G)ᵀ]
  · have h1 := lemma1_petersen_quad_bound M E G hΔ hlam v
    have h2 := hLMI.rpos hv
    rw [neg_mulVec, dotProduct_neg] at h2 ⊢
    linarith

/-- **Lemma 1 (Schur-Complement Form):**
`[M + λ Gᵀ G, E; Eᵀ, -λ I] ≺ 0 ↔ M + λ Gᵀ G + λ⁻¹ E Eᵀ ≺ 0` for `λ > 0`. -/
theorem lemma1_petersen_schur_iff [DecidableEq r1] {M : Matrix q q ℝ} (hMsym : Mᵀ = M)
    (E : Matrix q r1 ℝ) (G : Matrix r2 q ℝ) {lam : ℝ} (hlam : 0 < lam) :
    (-(Matrix.fromBlocks (M + lam • (Gᵀ * G)) E Eᵀ (-(lam • (1 : Matrix r1 r1 ℝ))))).PosDef
      ↔ (-(M + lam • (Gᵀ * G) + lam⁻¹ • (E * Eᵀ))).PosDef := by
  have hAsym : (M + lam • (Gᵀ * G))ᵀ = M + lam • (Gᵀ * G) := by
    rw [transpose_add, hMsym, transpose_smul, transpose_mul, transpose_transpose]
  have hDpos : (lam • (1 : Matrix r1 r1 ℝ)).PosDef := by
    rw [posDef_iff_real]
    refine ⟨by simp [transpose_smul], fun x hx => ?_⟩
    rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
    exact mul_pos hlam (dot_self_pos hx)
  have h1 := schur_negDef_iff hAsym Eᵀ hDpos
  have heqE : (Eᵀ)ᵀ = E := transpose_transpose E
  have hinv : (lam • (1 : Matrix r1 r1 ℝ))⁻¹ = lam⁻¹ • (1 : Matrix r1 r1 ℝ) := by
    apply Matrix.inv_eq_right_inv
    rw [Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul, smul_smul, mul_inv_cancel₀ hlam.ne',
      one_smul]
  rw [heqE] at h1
  rw [h1, hinv]
  have hsimp : E * (lam⁻¹ • (1 : Matrix r1 r1 ℝ)) * Eᵀ = lam⁻¹ • (E * Eᵀ) := by
    rw [Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one]
  rw [hsimp]

/-- **Appendix A.2 Rank-1 Ball Attainment Witness:** -/
theorem lemma1_rank1_ball_witness [DecidableEq r2] {g : r2 → ℝ} (hg : g ≠ 0) {u : r1 → ℝ}
    (hu : u ⬝ᵥ u ≤ g ⬝ᵥ g) :
    let Δv : Matrix r1 r2 ℝ := (g ⬝ᵥ g)⁻¹ • vecMulVec u g
    (1 - Δvᵀ * Δv).PosSemidef ∧ Δv *ᵥ g = u := by
  intro Δv
  have hgpos : 0 < g ⬝ᵥ g := dot_self_pos hg
  have hmul : ∀ x : r2 → ℝ, Δv *ᵥ x = ((g ⬝ᵥ g)⁻¹ * (g ⬝ᵥ x)) • u := by
    intro x
    have hv : vecMulVec u g *ᵥ x = (g ⬝ᵥ x) • u := by
      ext i
      simp only [vecMulVec_apply, mulVec, dotProduct, Pi.smul_apply, smul_eq_mul]
      calc ∑ j, u i * g j * x j
          = u i * ∑ j, g j * x j := by
              rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => by ring
        _ = (∑ j, g j * x j) * u i := mul_comm _ _
    dsimp only [Δv]
    rw [smul_mulVec, hv, smul_smul]
  refine ⟨(contraction_iff_norm_le Δv).2 fun x => ?_, ?_⟩
  · rw [hmul x, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
    have hcs_vec : 0 ≤ ((g ⬝ᵥ x) • g - (g ⬝ᵥ g) • x) ⬝ᵥ ((g ⬝ᵥ x) • g - (g ⬝ᵥ g) • x) :=
      dot_self_nonneg _
    have hcs_exp : ((g ⬝ᵥ x) • g - (g ⬝ᵥ g) • x) ⬝ᵥ ((g ⬝ᵥ x) • g - (g ⬝ᵥ g) • x)
        = (g ⬝ᵥ g) * ((g ⬝ᵥ g) * (x ⬝ᵥ x) - (g ⬝ᵥ x) ^ 2) := by
      simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul]
      rw [dotProduct_comm x g]
      ring
    have hcs : (g ⬝ᵥ x) ^ 2 ≤ (g ⬝ᵥ g) * (x ⬝ᵥ x) := by
      have := nonneg_of_mul_nonneg_right
        (by linarith : 0 ≤ (g ⬝ᵥ g) * ((g ⬝ᵥ g) * (x ⬝ᵥ x) - (g ⬝ᵥ x) ^ 2)) hgpos
      linarith
    calc (g ⬝ᵥ g)⁻¹ * (g ⬝ᵥ x) * ((g ⬝ᵥ g)⁻¹ * (g ⬝ᵥ x) * (u ⬝ᵥ u))
        = ((g ⬝ᵥ g)⁻¹ ^ 2 * (g ⬝ᵥ x) ^ 2) * (u ⬝ᵥ u) := by ring
      _ ≤ ((g ⬝ᵥ g)⁻¹ ^ 2 * (g ⬝ᵥ x) ^ 2) * (g ⬝ᵥ g) :=
            mul_le_mul_of_nonneg_left hu (by positivity)
      _ = (g ⬝ᵥ g)⁻¹ * (g ⬝ᵥ x) ^ 2 := by field_simp
      _ ≤ (g ⬝ᵥ g)⁻¹ * ((g ⬝ᵥ g) * (x ⬝ᵥ x)) :=
            mul_le_mul_of_nonneg_left hcs (inv_pos.2 hgpos).le
      _ = x ⬝ᵥ x := by field_simp
  · rw [hmul g, inv_mul_cancel₀ hgpos.ne', one_smul]

end PetersensLemma

/-! ## 4. Lemma 3 & Appendix A.4: Affine and Conic Completion-of-Squares Bounds -/

section CompletionOfSquares

variable {dr dxi : Type*} [Fintype dr] [Fintype dxi]

/-- **Lemma 3 (Affine Bound, Appendix A.4):** -/
theorem lemma3_affine_cos [DecidableEq dr] {R : Matrix dr dr ℝ} (hR : R.PosDef)
    (E : Matrix dr dxi ℝ) (M : Matrix dxi dr ℝ) {β : ℝ} (hβ : 0 < β) (ξ : dxi → ℝ) :
    -(β⁻¹ * ((E *ᵥ ξ) ⬝ᵥ R *ᵥ (E *ᵥ ξ)))
      ≤ 2 * (ξ ⬝ᵥ (M * E) *ᵥ ξ) + β * (ξ ⬝ᵥ (M * R⁻¹ * Mᵀ) *ᵥ ξ) := by
  set u : dr → ℝ := E *ᵥ ξ
  set g : dr → ℝ := β • (Mᵀ *ᵥ ξ)
  have hsq_pos : 0 ≤ (u + R⁻¹ *ᵥ g) ⬝ᵥ R *ᵥ (u + R⁻¹ *ᵥ g) := hR.rnonneg _
  rw [complete_sq_add hR.rsymm hR.rdet u g] at hsq_pos
  have h1 : u ⬝ᵥ g = β * (ξ ⬝ᵥ (M * E) *ᵥ ξ) := by
    simp only [u, g, dotProduct_smul, smul_eq_mul]
    congr 1
    rw [← mulVec_mulVec, dot_mulVec_transpose M ξ (E *ᵥ ξ), dotProduct_comm]
  have h2 : g ⬝ᵥ R⁻¹ *ᵥ g = β ^ 2 * (ξ ⬝ᵥ (M * R⁻¹ * Mᵀ) *ᵥ ξ) := by
    simp only [g, mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    have hconj : (Mᵀ *ᵥ ξ) ⬝ᵥ R⁻¹ *ᵥ (Mᵀ *ᵥ ξ) = ξ ⬝ᵥ (M * R⁻¹ * Mᵀ) *ᵥ ξ := by
      have := quad_conj Mᵀ R⁻¹ ξ
      rw [transpose_transpose] at this
      exact this.symm
    rw [hconj]; ring
  rw [h1, h2] at hsq_pos
  have hmul := mul_le_mul_of_nonneg_left hsq_pos (inv_pos.2 hβ).le
  have hexp : β⁻¹ * (u ⬝ᵥ R *ᵥ u + 2 * (β * (ξ ⬝ᵥ (M * E) *ᵥ ξ))
      + β ^ 2 * (ξ ⬝ᵥ (M * R⁻¹ * Mᵀ) *ᵥ ξ))
      = β⁻¹ * (u ⬝ᵥ R *ᵥ u) + 2 * (ξ ⬝ᵥ (M * E) *ᵥ ξ) + β * (ξ ⬝ᵥ (M * R⁻¹ * Mᵀ) *ᵥ ξ) := by
    field_simp
  linarith

/-- **Lemma 3 (Tightness at `M = -β⁻¹ Eᵀ R`):** -/
theorem lemma3_affine_cos_tight [DecidableEq dr] {R : Matrix dr dr ℝ} (hR : R.PosDef)
    (E : Matrix dr dxi ℝ) {β : ℝ} (hβ : 0 < β) (ξ : dxi → ℝ) :
    let M : Matrix dxi dr ℝ := -(β⁻¹ • (Eᵀ * R))
    2 * (ξ ⬝ᵥ (M * E) *ᵥ ξ) + β * (ξ ⬝ᵥ (M * R⁻¹ * Mᵀ) *ᵥ ξ)
      = -(β⁻¹ * ((E *ᵥ ξ) ⬝ᵥ R *ᵥ (E *ᵥ ξ))) := by
  intro M
  have hME : M * E = -(β⁻¹ • (Eᵀ * R * E)) := by
    dsimp only [M]
    rw [Matrix.neg_mul, Matrix.smul_mul, Matrix.mul_assoc]
  have hMRM : M * R⁻¹ * Mᵀ = (β⁻¹ ^ 2) • (Eᵀ * R * E) := by
    dsimp only [M]
    simp only [transpose_neg, transpose_smul, transpose_mul, transpose_transpose, hR.rsymm,
      Matrix.neg_mul, Matrix.mul_neg, smul_neg, neg_neg, Matrix.smul_mul, Matrix.mul_smul, smul_smul]
    congr 1
    · ring
    · calc Eᵀ * R * R⁻¹ * (R * E)
          = Eᵀ * (R * R⁻¹) * R * E := by simp only [Matrix.mul_assoc]
        _ = Eᵀ * R * E := by rw [mul_nonsing_inv R hR.rdet, Matrix.mul_one, Matrix.mul_assoc]
  rw [hME, hMRM]
  simp only [neg_mulVec, smul_mulVec, dotProduct_neg, dotProduct_smul, smul_eq_mul,
    quad_conj E R ξ]
  field_simp
  ring

/-- **Lemma 3 (Conic Completion-of-Squares Equivalence):** -/
theorem lemma3_conic_cos [DecidableEq dr] {W : Matrix dxi dxi ℝ} (hW : Wᵀ = W)
    {R : Matrix dr dr ℝ} (hR : R.PosDef) (E : Matrix dr dxi ℝ) (M : Matrix dxi dr ℝ)
    (hconic : (Matrix.fromBlocks W M Mᵀ R).PosSemidef) {β : ℝ} (hβ : 0 < β) (ξ : dxi → ℝ) :
    -(β⁻¹ * ((E *ᵥ ξ) ⬝ᵥ R *ᵥ (E *ᵥ ξ)))
      ≤ 2 * (ξ ⬝ᵥ (M * E) *ᵥ ξ) + β * (ξ ⬝ᵥ W *ᵥ ξ) := by
  have hschur : (W - M * R⁻¹ * Mᵀ).PosSemidef := by
    have h := (schur_posSemidef_iff hW Mᵀ hR).1
    rw [transpose_transpose] at h
    exact h hconic
  have h1 := lemma3_affine_cos hR E M hβ ξ
  have h2 : 0 ≤ β * (ξ ⬝ᵥ (W - M * R⁻¹ * Mᵀ) *ᵥ ξ) :=
    mul_nonneg hβ.le (hschur.rnonneg ξ)
  rw [sub_mulVec, dotProduct_sub] at h2
  linarith

end CompletionOfSquares

/-! ## 5. Lemma 4 & Appendix A.5: Finite-Interval GKYP & Bernstein–Bézier Specialization -/

section FiniteIntervalGKYP

variable {q : Type*} [Fintype q]

/-- The 2×2 block Finite-Interval GKYP matrix `𝒦(Φ_0, Φ_1, Φ_2; W_K)` of Eq. (12). -/
noncomputable def gkypMatrix (Φ0 Φ1 Φ2 WK : Matrix q q ℝ) : Matrix (q ⊕ q) (q ⊕ q) ℝ :=
  Matrix.fromBlocks Φ0 ((2 : ℝ)⁻¹ • Φ1 + WK) ((2 : ℝ)⁻¹ • Φ1 + WKᵀ) (Φ2 - (WK + WKᵀ))

/-- **Lemma 4(1) (Exact Quadratic Contraction Identity, Appendix A.5):** -/
theorem lemma4_gkyp_quad_identity {Φ0 Φ1 Φ2 : Matrix q q ℝ} (h1 : Φ1ᵀ = Φ1)
    (WK : Matrix q q ℝ) (α : ℝ) (v : q → ℝ) :
    Sum.elim v (α • v) ⬝ᵥ gkypMatrix Φ0 Φ1 Φ2 WK *ᵥ Sum.elim v (α • v)
      = v ⬝ᵥ (Φ0 + α • Φ1 + (α ^ 2) • Φ2) *ᵥ v
        + α * (1 - α) * (v ⬝ᵥ (WK + WKᵀ) *ᵥ v) := by
  have htr : ((2 : ℝ)⁻¹ • Φ1 + WKᵀ)ᵀ = (2 : ℝ)⁻¹ • Φ1 + WK := by
    rw [transpose_add, transpose_smul, h1, transpose_transpose]
  unfold gkypMatrix
  rw [← htr, fromBlocks_quad]
  have hwk : v ⬝ᵥ WKᵀ *ᵥ v = v ⬝ᵥ WK *ᵥ v := by
    rw [dot_mulVec_transpose, transpose_transpose, dotProduct_comm]
  simp only [add_mulVec, sub_mulVec, smul_mulVec, mulVec_smul, dotProduct_add, dotProduct_sub,
    smul_dotProduct, dotProduct_smul, smul_eq_mul, hwk]
  ring

/-- **Lemma 4(1) (Sufficiency on `[0, 1]`):** -/
theorem lemma4_gkyp_suff {Φ0 Φ1 Φ2 WK : Matrix q q ℝ}
    (h0 : Φ0ᵀ = Φ0) (h1 : Φ1ᵀ = Φ1) (h2 : Φ2ᵀ = Φ2)
    (hWK : (WK + WKᵀ).PosSemidef)
    (hK : (-(gkypMatrix Φ0 Φ1 Φ2 WK)).PosDef)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    (-(Φ0 + α • Φ1 + (α ^ 2) • Φ2)).PosDef := by
  rw [posDef_iff_real]
  refine ⟨?_, fun v hv => ?_⟩
  · simp [transpose_neg, transpose_add, transpose_smul, h0, h1, h2]
  · have hne : Sum.elim v (α • v) ≠ 0 := by
      intro hz; apply hv; ext i; exact congr_fun hz (Sum.inl i)
    have hk := hK.rpos hne
    rw [neg_mulVec, dotProduct_neg, lemma4_gkyp_quad_identity h1 WK α v] at hk
    have hnn : 0 ≤ α * (1 - α) * (v ⬝ᵥ (WK + WKᵀ) *ᵥ v) :=
      mul_nonneg (mul_nonneg hα0 (by linarith)) (hWK.rnonneg v)
    rw [neg_mulVec, dotProduct_neg]
    linarith

/-- **Lemma 4(2) (Exact Degree-2 Bernstein–Bézier Matrix Identity, Eq. (13)):** -/
theorem lemma4_bernstein_identity (Φ0 Φ1 Φ2 : Matrix q q ℝ) (α : ℝ) :
    ((1 - α) ^ 2) • Φ0 + (2 * α * (1 - α)) • ((2 : ℝ)⁻¹ • (Φ0 + (Φ0 + Φ1 + Φ2) - Φ2))
        + (α ^ 2) • (Φ0 + Φ1 + Φ2)
      = Φ0 + α • Φ1 + (α ^ 2) • Φ2 := by
  ext i j
  simp [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply]
  ring

/-- **Lemma 4(2) (Sufficiency of the Three `q × q` Bernstein–Bézier Control Points on `[0, 1]`):** -/
theorem lemma4_bernstein_suff {Φ0 Φ1 Φ2 : Matrix q q ℝ}
    (h0 : (-Φ0).PosDef)
    (h1 : (-(Φ0 + Φ1 + Φ2)).PosDef)
    (hmid : (-((2 : ℝ)⁻¹ • (Φ0 + (Φ0 + Φ1 + Φ2) - Φ2))).PosDef)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    (-(Φ0 + α • Φ1 + (α ^ 2) • Φ2)).PosDef := by
  have hs0 : Φ0ᵀ = Φ0 := by have := h0.rsymm; rwa [transpose_neg, neg_inj] at this
  have hs123 : (Φ0 + Φ1 + Φ2)ᵀ = Φ0 + Φ1 + Φ2 := by
    have := h1.rsymm; rwa [transpose_neg, neg_inj] at this
  have hsmid : ((2 : ℝ)⁻¹ • (Φ0 + (Φ0 + Φ1 + Φ2) - Φ2))ᵀ
      = (2 : ℝ)⁻¹ • (Φ0 + (Φ0 + Φ1 + Φ2) - Φ2) := by
    have := hmid.rsymm; rwa [transpose_neg, neg_inj] at this
  have h201 : (2 : ℝ) • Φ0 + Φ1 = Φ0 + (Φ0 + Φ1 + Φ2) - Φ2 := by
    ext i j; simp [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply]; ring
  have hs_lin : Φ1ᵀ = Φ1 := by
    rw [← h201, transpose_smul] at hsmid
    have hsm2 := (smul_right_inj (by norm_num : (2 : ℝ)⁻¹ ≠ 0)).1 hsmid
    rw [transpose_add, transpose_smul, hs0] at hsm2
    exact add_left_cancel hsm2
  have hs_quad : Φ2ᵀ = Φ2 := by
    rw [transpose_add, transpose_add, hs0, hs_lin] at hs123
    exact add_left_cancel hs123
  rw [posDef_iff_real]
  refine ⟨by simp [transpose_neg, transpose_add, transpose_smul, hs0, hs_lin, hs_quad], fun v hv => ?_⟩
  have q0 := h0.rpos hv
  have q1 := h1.rpos hv
  have qm := hmid.rpos hv
  rw [neg_mulVec, dotProduct_neg] at q0 q1 qm ⊢
  rw [← lemma4_bernstein_identity Φ0 Φ1 Φ2 α]
  set val0 := v ⬝ᵥ Φ0 *ᵥ v
  set val1 := v ⬝ᵥ (Φ0 + Φ1 + Φ2) *ᵥ v
  set valm := v ⬝ᵥ ((2 : ℝ)⁻¹ • (Φ0 + (Φ0 + Φ1 + Φ2) - Φ2)) *ᵥ v
  have hexp : v ⬝ᵥ (((1 - α) ^ 2) • Φ0
        + (2 * α * (1 - α)) • ((2 : ℝ)⁻¹ • (Φ0 + (Φ0 + Φ1 + Φ2) - Φ2))
        + (α ^ 2) • (Φ0 + Φ1 + Φ2)) *ᵥ v
      = (1 - α) ^ 2 * val0 + 2 * α * (1 - α) * valm + α ^ 2 * val1 := by
    simp only [val0, val1, valm, add_mulVec, sub_mulVec, smul_mulVec,
      dotProduct_add, dotProduct_sub, dotProduct_smul, smul_eq_mul]
  rw [hexp]
  have w0 : 0 ≤ (1 - α) ^ 2 := sq_nonneg _
  have wm : 0 ≤ 2 * α * (1 - α) := by nlinarith
  rcases eq_or_lt_of_le hα0 with rfl | hαpos
  · norm_num; linarith
  · have hw1 : 0 < α ^ 2 := sq_pos_of_pos hαpos
    have m0 := mul_nonneg w0 q0.le
    have mm := mul_nonneg wm qm.le
    have m1 := mul_pos hw1 q1
    linarith

end FiniteIntervalGKYP

end DataDrivenDelayControl
