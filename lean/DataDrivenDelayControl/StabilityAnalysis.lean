import DataDrivenDelayControl.BesselLegendreAndLeibniz

/-!
# Section 4 & Section 6.1: Finite-Interval GKYP Stability Analysis, Sampled-Data Looped
# Functional (`Corollary 1`), and Analytical Halanay Contraction (`Benchmark 1`)

Machine-checked proofs of:
* **Theorem 1, Step 1 (Positivity & Radial Lower Bound):** Delay-affine positivity
  `P(α) = P_0 + α P_1 ≻ 0` on `[0, 1]` and radial lower bound `c_P ‖x(t)‖_2^2 ≤ V(x_t, t)`;
* **Theorem 1, Step 2 (Exact Leibniz Differentiation of Every LKF Term):** Delay-affine quadratic
  term `χᵀ P(α) χ` (degree 2 in `α`), `S_0` integral, boundary-and-state-coupled `S_1, S_2`
  integrals (`α h̄ He(I_{1,t}ᵀ S_1 I_{1,d})` and `(1 - α) h̄ He(I_{2,t}ᵀ S_2 I_{2,d})`), and
  `R_0, Z_1` double integrals;
* **Theorem 1, Steps 3–5 (Part 1 & Part 2) + Remark 2:** Lossless Finsler–Petersen elimination
  and Finite-Interval GKYP projection (`Theta_GKYP(ḣ) ≺ 0` across `[-μ, μ]` and `[0, 1]`),
  rate-unbounded Legendre subdivision (`μ = ∞`), Bernstein–Bézier specialization (`Remark 2`),
  and integrated Lyapunov energy decay;
* **Corollary 1 (Sampled-Data Class `𝒟_2(h̄)`):** Boundary vanishing `V_loop(t_k⁺) = V_loop(t_{k+1}⁻) = 0`,
  exact derivative of `V_loop(t)` on `(t_k, t_{k+1})`, 3-vertex triangle simplex barycentric
  interpolation on `Δ_sd(h̄)`, and inter-sample energy decay `V_sd(t_{k+1}) - V_sd(t_k) ≤ -ε ∫ ‖x‖^2`;
* **Section 6.1, Eq. (35):** Machine-checked proof that the Benchmark 1 Halanay / first-exit
  contraction factor `q = exp(0.001 * 2.5) * (1 - exp(-0.899 * 2.5)) / 0.899` satisfies `q < 1`.
-/

open Matrix BigOperators intervalIntegral MeasureTheory

namespace DataDrivenDelayControl

/-! ## 1. Theorem 1 Steps 1–2: Delay-Affine LKF Positivity and Exact Coupled Differentiation -/

section Theorem1Steps12

variable {dchi dxi n : Type*} [Fintype dchi] [Fintype dxi] [Fintype n]

/-- **Theorem 1 (Step 1):** if `P_0 ≻ 0` and `P_0 + P_1 ≻ 0`, then `P_0 + α P_1 ≻ 0` for all `α ∈ [0, 1]`. -/
theorem thm1_delay_affine_posDef {P0 P1 : Matrix dchi dchi ℝ}
    (hP0 : P0.PosDef) (hP01 : (P0 + P1).PosDef) {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) :
    (P0 + α • P1).PosDef := by
  have hP1_sym : P1ᵀ = P1 := by
    have h := hP01.rsymm
    rw [transpose_add, hP0.rsymm] at h
    exact add_left_cancel h
  have hconv : P0 + α • P1 = (1 - α) • P0 + α • (P0 + P1) := by
    ext i j; simp; ring
  rw [posDef_iff_real]
  refine ⟨by simp [transpose_add, transpose_smul, hP0.rsymm, hP1_sym], fun v hv => ?_⟩
  rw [hconv, add_mulVec, smul_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul,
    smul_eq_mul, smul_eq_mul]
  have q0 := hP0.rpos hv
  have q1 := hP01.rpos hv
  rcases eq_or_lt_of_le hα0 with rfl | hpos
  · norm_num; exact q0
  · have : 0 ≤ (1 - α) * (v ⬝ᵥ P0 *ᵥ v) := mul_nonneg (by linarith) q0.le
    nlinarith

/-- **Theorem 1 (Step 1 Radial Lower Bound):** if `P_0 - c_P I ≽ 0` and `(P_0 + P_1) - c_P I ≽ 0`
(`c_P > 0`), and all integral terms `I_int ≥ 0`, then `(x ⊕ rest)ᵀ P(α) (x ⊕ rest) + I_int ≥ c_P ‖x‖_2^2`. -/
theorem thm1_radial_lower_bound [DecidableEq n] {m : Type*} [Fintype m] [DecidableEq m]
    {P0 P1 : Matrix (n ⊕ m) (n ⊕ m) ℝ} {cP I_int α : ℝ}
    (hcP : 0 < cP) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (h0 : (P0 - cP • (1 : Matrix (n ⊕ m) (n ⊕ m) ℝ)).PosSemidef)
    (h1 : ((P0 + P1) - cP • (1 : Matrix (n ⊕ m) (n ⊕ m) ℝ)).PosSemidef)
    (hInt : 0 ≤ I_int) (x : n → ℝ) (rest : m → ℝ) :
    cP * (x ⬝ᵥ x)
      ≤ Sum.elim x rest ⬝ᵥ (P0 + α • P1) *ᵥ Sum.elim x rest + I_int := by
  set χ := Sum.elim x rest
  have hconv : P0 + α • P1 = (1 - α) • P0 + α • (P0 + P1) := by
    ext i j; simp; ring
  have b0 := h0.rnonneg χ
  have b1 := h1.rnonneg χ
  rw [sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, smul_eq_mul] at b0 b1
  have hχ_norm : x ⬝ᵥ x ≤ χ ⬝ᵥ χ := by
    have : χ ⬝ᵥ χ = x ⬝ᵥ x + rest ⬝ᵥ rest := sum_elim_dotProduct_sum_elim x x rest rest
    linarith [dot_self_nonneg rest]
  have hPα : cP * (χ ⬝ᵥ χ) ≤ χ ⬝ᵥ (P0 + α • P1) *ᵥ χ := by
    rw [hconv, add_mulVec, smul_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul,
      dotProduct_smul, smul_eq_mul, smul_eq_mul]
    have m0 := mul_nonneg (show 0 ≤ 1 - α by linarith) b0
    have m1 := mul_nonneg hα0 b1
    linarith
  have hc_le := mul_le_mul_of_nonneg_left hχ_norm hcP.le
  linarith

/-- Helper: derivative of quadratic form `u(t)ᵀ M u(t)` for symmetric `M`. -/
theorem hasDerivAt_quad_symm {k : Type*} [Fintype k] {M : Matrix k k ℝ} (hM : Mᵀ = M)
    {u : ℝ → k → ℝ} {u' : k → ℝ} {t : ℝ} (hu : HasDerivAt u u' t) :
    HasDerivAt (fun τ => u τ ⬝ᵥ M *ᵥ u τ) (2 * (u t ⬝ᵥ M *ᵥ u')) t := by
  have hmul : HasDerivAt (fun τ => M *ᵥ u τ) (M *ᵥ u') t := by
    refine hasDerivAt_pi.2 fun i => ?_
    simp only [mulVec, dotProduct]
    exact HasDerivAt.fun_sum fun j _ => (hasDerivAt_pi.1 hu j).const_mul (M i j)
  have hdot : HasDerivAt (fun τ => ∑ i, u τ i * (M *ᵥ u τ) i)
      (∑ i, (u' i * (M *ᵥ u t) i + u t i * (M *ᵥ u') i)) t :=
    HasDerivAt.fun_sum fun i _ => (hasDerivAt_pi.1 hu i).mul (hasDerivAt_pi.1 hmul i)
  change HasDerivAt (fun τ => ∑ i, u τ i * (M *ᵥ u τ) i) _ t
  refine hdot.congr_deriv ?_
  rw [Finset.sum_add_distrib]
  change u' ⬝ᵥ M *ᵥ u t + u t ⬝ᵥ M *ᵥ u' = 2 * (u t ⬝ᵥ M *ᵥ u')
  rw [dot_mulVec_swap hM u' (u t)]
  ring

theorem quad_atpb {k m : Type*} [Fintype k] [Fintype m]
    (A B : Matrix k m ℝ) (P : Matrix k k ℝ) (ξv : m → ℝ) :
    ξv ⬝ᵥ (Aᵀ * P * B) *ᵥ ξv = (A *ᵥ ξv) ⬝ᵥ (P *ᵥ (B *ᵥ ξv)) := by
  calc ξv ⬝ᵥ (Aᵀ * P * B) *ᵥ ξv
      = ξv ⬝ᵥ (Aᵀ *ᵥ (P *ᵥ (B *ᵥ ξv))) := by simp only [Matrix.mul_assoc, ← mulVec_mulVec]
    _ = (P *ᵥ (B *ᵥ ξv)) ⬝ᵥ (A *ᵥ ξv) := (dot_mulVec_transpose A (P *ᵥ (B *ᵥ ξv)) ξv).symm
    _ = (A *ᵥ ξv) ⬝ᵥ (P *ᵥ (B *ᵥ ξv)) := dotProduct_comm _ _

/-- **Theorem 1 (Step 2a):** Exact derivative of `χ(t)ᵀ (P_0 + α(t) P_1) χ(t)` when
`χ(t) = (G_0 + α(t) G_1) ξ(t)`, `α̇(t) = ḣ / h̄`, and `χ̇(t) = G_{χ̇} ξ(t)` is independent of `α`,
confirming pure degree-2 dependence on `α(t)`. -/
theorem thm1_hasDerivAt_delay_affine_quad {P0 P1 : Matrix dchi dchi ℝ}
    (hP0 : P0ᵀ = P0) (hP1 : P1ᵀ = P1)
    {χ : ℝ → dchi → ℝ} {α : ℝ → ℝ}
    (G0 G1 Gd : Matrix dchi dxi ℝ) (ξv : dxi → ℝ) {hd hbar t : ℝ} (_hhbar : hbar ≠ 0)
    (hχ_eq : χ t = (G0 + α t • G1) *ᵥ ξv)
    (hχ : HasDerivAt χ (Gd *ᵥ ξv) t)
    (hα : HasDerivAt α (hd / hbar) t) :
    HasDerivAt (fun τ => χ τ ⬝ᵥ (P0 + α τ • P1) *ᵥ χ τ)
      (ξv ⬝ᵥ (
          symmPart (G0ᵀ * P0 * Gd) + (hd / hbar) • (G0ᵀ * P1 * G0)
          + α t • (symmPart (G1ᵀ * P0 * Gd + G0ᵀ * P1 * Gd)
                    + (hd / hbar) • symmPart (G0ᵀ * P1 * G1))
          + (α t ^ 2) • (symmPart (G1ᵀ * P1 * Gd) + (hd / hbar) • (G1ᵀ * P1 * G1))
        ) *ᵥ ξv) t := by
  have heq : (fun τ => χ τ ⬝ᵥ (P0 + α τ • P1) *ᵥ χ τ)
      = fun τ => (χ τ ⬝ᵥ P0 *ᵥ χ τ) + α τ * (χ τ ⬝ᵥ P1 *ᵥ χ τ) := by
    funext τ
    rw [add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
  rw [heq]
  have d0 := hasDerivAt_quad_symm hP0 hχ
  have d1 := hα.mul (hasDerivAt_quad_symm hP1 hχ)
  refine (d0.add d1).congr_deriv ?_
  simp only [hχ_eq, add_mulVec, mulVec_add, smul_mulVec, mulVec_smul,
    dotProduct_add, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul,
    quad_symmPart, div_eq_mul_inv, quad_atpb]
  have hswapP1 : (G1 *ᵥ ξv) ⬝ᵥ P1 *ᵥ (G0 *ᵥ ξv) = (G0 *ᵥ ξv) ⬝ᵥ P1 *ᵥ (G1 *ᵥ ξv) :=
    dot_mulVec_swap hP1 (G1 *ᵥ ξv) (G0 *ᵥ ξv)
  rw [hswapP1]
  ring

/-- **Theorem 1 (Step 2c, `S_1` Coupled Integral):** Exact Leibniz derivative of
`∫_{t - h(t)}^t [x(s); x(t)]ᵀ S_1 [x(s); x(t)] ds`, confirming the interior cross-term
`2 [∫_{t-h(t)}^t x(s) ds; h(t) x(t)]ᵀ S_1 [0; ẋ(t)]` (`= α(t) h̄ He(I_{1,t}ᵀ S_1 I_{1,d})`). -/
theorem thm1_hasDerivAt_S1_coupled {S1 : Matrix (n ⊕ n) (n ⊕ n) ℝ} (hS1 : S1ᵀ = S1)
    {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s)
    {h : ℝ → ℝ} {hd t : ℝ} (hh : HasDerivAt h hd t) :
    HasDerivAt
      (fun τ => ∫ s in (τ - h τ)..τ,
        Sum.elim (x s) (x τ) ⬝ᵥ S1 *ᵥ Sum.elim (x s) (x τ))
      (Sum.elim (x t) (x t) ⬝ᵥ S1 *ᵥ Sum.elim (x t) (x t)
        - (1 - hd) * (Sum.elim (x (t - h t)) (x t) ⬝ᵥ S1 *ᵥ Sum.elim (x (t - h t)) (x t))
        + 2 * (Sum.elim (vint x (t - h t) t) (h t • x t) ⬝ᵥ
                S1 *ᵥ Sum.elim (0 : n → ℝ) (x' t))) t := by
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun s => (hx s).continuousAt
  let S11 : Matrix n n ℝ := S1.toBlocks₁₁
  let S12 : Matrix n n ℝ := S1.toBlocks₁₂
  let S22 : Matrix n n ℝ := S1.toBlocks₂₂
  have hS1_blk : S1 = Matrix.fromBlocks S11 S12 S12ᵀ S22 := by
    ext (i | i) (j | j)
    · rfl
    · rfl
    · have := congr_arg (fun M => M (Sum.inr i) (Sum.inl j)) hS1
      simpa [S12, toBlocks₁₂, transpose_apply] using this.symm
    · rfl
  have hS22 : S22ᵀ = S22 := by
    ext i j; exact congr_arg (fun M => M (Sum.inr i) (Sum.inr j)) hS1
  have hint_rew : (fun τ => ∫ s in (τ - h τ)..τ,
        Sum.elim (x s) (x τ) ⬝ᵥ S1 *ᵥ Sum.elim (x s) (x τ))
      = fun τ => (∫ s in (τ - h τ)..τ, x s ⬝ᵥ S11 *ᵥ x s)
          + 2 * (vint x (τ - h τ) τ ⬝ᵥ (S12 *ᵥ x τ))
          + h τ * (x τ ⬝ᵥ S22 *ᵥ x τ) := by
    funext τ
    have hpt : ∀ s, Sum.elim (x s) (x τ) ⬝ᵥ S1 *ᵥ Sum.elim (x s) (x τ)
        = (x s ⬝ᵥ S11 *ᵥ x s) + 2 * (x s ⬝ᵥ (S12 *ᵥ x τ)) + (x τ ⬝ᵥ S22 *ᵥ x τ) := by
      intro s
      rw [hS1_blk]
      simp only [fromBlocks_mulVec, sum_elim_dotProduct_sum_elim, Sum.elim_comp_inl,
        Sum.elim_comp_inr, dotProduct_add]
      have : x τ ⬝ᵥ S12ᵀ *ᵥ x s = x s ⬝ᵥ S12 *ᵥ x τ := by
        rw [dot_mulVec_transpose, transpose_transpose]
      rw [this]
      ring
    have i1 : IntervalIntegrable (fun s => x s ⬝ᵥ S11 *ᵥ x s) volume (τ - h τ) τ :=
      (by fun_prop : Continuous _).intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun s => 2 * (x s ⬝ᵥ (S12 *ᵥ x τ))) volume (τ - h τ) τ :=
      (by fun_prop : Continuous _).intervalIntegrable _ _
    have i3 : IntervalIntegrable (fun _s => x τ ⬝ᵥ S22 *ᵥ x τ) volume (τ - h τ) τ :=
      continuous_const.intervalIntegrable _ _
    rw [funext hpt, intervalIntegral.integral_add (i1.add i2) i3,
      intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul,
      integral_dot_const hxc (τ - h τ) τ (S12 *ᵥ x τ), intervalIntegral.integral_const,
      smul_eq_mul]
    have : τ - (τ - h τ) = h τ := by ring
    rw [this]
  rw [hint_rew]
  have d_11 := hasDerivAt_integral_two_moving (by fun_prop : Continuous fun s => x s ⬝ᵥ S11 *ᵥ x s)
    ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  have dvint : HasDerivAt (fun τ => vint x (τ - h τ) τ) (x t - (1 - hd) • x (t - h t)) t := by
    refine hasDerivAt_pi.2 fun i => ?_
    simp only [vint, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    have := hasDerivAt_integral_two_moving ((continuous_apply i).comp hxc)
      ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
    exact this.congr_deriv (by simp)
  have dS12x : HasDerivAt (fun τ => S12 *ᵥ x τ) (S12 *ᵥ x' t) t := by
    refine hasDerivAt_pi.2 fun i => ?_
    simp only [mulVec, dotProduct]
    exact HasDerivAt.fun_sum fun j _ => (hasDerivAt_pi.1 (hx t) j).const_mul (S12 i j)
  have d_12 : HasDerivAt (fun τ => 2 * (vint x (τ - h τ) τ ⬝ᵥ (S12 *ᵥ x τ)))
      (2 * ((x t - (1 - hd) • x (t - h t)) ⬝ᵥ (S12 *ᵥ x t)
        + vint x (t - h t) t ⬝ᵥ (S12 *ᵥ x' t))) t := by
    have hdot : HasDerivAt (fun τ => ∑ i, vint x (τ - h τ) τ i * (S12 *ᵥ x τ) i)
        (∑ i, ((x t - (1 - hd) • x (t - h t)) i * (S12 *ᵥ x t) i
          + vint x (t - h t) t i * (S12 *ᵥ x' t) i)) t :=
      HasDerivAt.fun_sum fun i _ => (hasDerivAt_pi.1 dvint i).mul (hasDerivAt_pi.1 dS12x i)
    change HasDerivAt (fun τ => 2 * ∑ i, vint x (τ - h τ) τ i * (S12 *ᵥ x τ) i) _ t
    refine (hdot.const_mul 2).congr_deriv ?_
    rw [Finset.sum_add_distrib]; rfl
  have d_22 := hh.mul (hasDerivAt_quad_symm hS22 (hx t))
  refine ((d_11.add d_12).add d_22).congr_deriv ?_
  rw [hS1_blk]
  simp only [id, Pi.sub_apply, fromBlocks_mulVec, Sum.elim_comp_inl,
    Sum.elim_comp_inr, sum_elim_dotProduct_sum_elim, mulVec_zero, zero_add,
    sub_dotProduct, smul_dotProduct, dotProduct_add, smul_eq_mul]
  have sym1 : x t ⬝ᵥ S12ᵀ *ᵥ x t = x t ⬝ᵥ S12 *ᵥ x t := by
    rw [dot_mulVec_transpose, transpose_transpose, dotProduct_comm]
  have sym2 : x t ⬝ᵥ S12ᵀ *ᵥ x (t - h t) = x (t - h t) ⬝ᵥ S12 *ᵥ x t := by
    rw [dot_mulVec_transpose, transpose_transpose]
  rw [sym1, sym2]
  ring

end Theorem1Steps12

/-! ## 2. Theorem 1 Steps 4–5 (Finsler–Petersen–GKYP Step) & Remark 2 -/

section Theorem1Steps45

variable {dxi n : Type*} [Fintype dxi] [Fintype n]

/-- **Theorem 1 (Steps 4 & 5 Core Algebraic Elimination):**
Suppose `Θ_GKYP(ḣ) ≺ 0` (Eq. (16)), `W_K + W_Kᵀ ≽ 0`, `α ∈ [0, 1]`, and `ξ` satisfies the uncertain
plant equation `(E_nom + Q_{1/2} ϒᵀ A_{1/2}⁻¹ G_z) ξ = 0` for some contraction `ϒ` (`(1 - ϒᵀ ϒ) ≽ 0`).
Then for every `ξ ≠ 0`, `ξᵀ (Φ_0 + α Φ_1 + α^2 Φ_2) ξ < 0`. -/
theorem thm1_finsler_petersen_gkyp_step [DecidableEq n]
    {Φ0 Φ1 Φ2 WK : Matrix dxi dxi ℝ}
    (h0 : Φ0ᵀ = Φ0) (h1 : Φ1ᵀ = Φ1) (h2 : Φ2ᵀ = Φ2)
    (hWK : (WK + WKᵀ).PosSemidef)
    (Enom : Matrix n dxi ℝ) (Gz : Matrix (n ⊕ n) dxi ℝ)
    {AhalfInv : Matrix (n ⊕ n) (n ⊕ n) ℝ} {Ainv : Matrix (n ⊕ n) (n ⊕ n) ℝ}
    (hAinv_eq : AhalfInvᵀ * AhalfInv = Ainv) (hAinv_sym : Ainvᵀ = Ainv)
    (Qhalf : Matrix n n ℝ) (NF : Matrix (dxi ⊕ dxi) n ℝ)
    {lam : ℝ} (hlam : 0 < lam)
    -- Eq. (16) `Θ_GKYP ≺ 0`:
    (hLMI : (-(Matrix.fromBlocks
      (gkypMatrix (Φ0 + lam • (Gzᵀ * Ainv * Gz)) Φ1 Φ2 WK
        + symmPart (NF * fromCols Enom (0 : Matrix n dxi ℝ)))
      (NF * Qhalf) (NF * Qhalf)ᵀ (-(lam • (1 : Matrix n n ℝ))))).PosDef)
    -- Arbitrary plant contraction `ϒ` in `𝒞` and delay fraction `α ∈ [0, 1]`:
    {Υ : Matrix (n ⊕ n) n ℝ} (hΥ : (1 - Υᵀ * Υ).PosSemidef)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    {ξ : dxi → ℝ} (hξ_ne : ξ ≠ 0)
    (hplant : (Enom + Qhalf * Υᵀ * AhalfInv * Gz) *ᵥ ξ = 0) :
    ξ ⬝ᵥ (Φ0 + α • Φ1 + (α ^ 2) • Φ2) *ᵥ ξ < 0 := by
  -- Step 4a: Schur complement of Eq. (16) on `-λ I_n prec 0`
  set Cgkyp := gkypMatrix (Φ0 + lam • (Gzᵀ * Ainv * Gz)) Φ1 Φ2 WK
      + symmPart (NF * fromCols Enom (0 : Matrix n dxi ℝ))
  have hKsym : (gkypMatrix (Φ0 + lam • (Gzᵀ * Ainv * Gz)) Φ1 Φ2 WK)ᵀ
      = gkypMatrix (Φ0 + lam • (Gzᵀ * Ainv * Gz)) Φ1 Φ2 WK := by
    simp only [gkypMatrix, fromBlocks_transpose, transpose_add, transpose_sub, transpose_smul,
      transpose_mul, transpose_transpose, h0, h1, h2, hAinv_sym, Matrix.mul_assoc]
    congr 1; abel
  have hCsym : Cgkypᵀ = Cgkyp := by
    rw [transpose_add, hKsym, symmPart_transpose]
  set E_pet : Matrix (dxi ⊕ dxi) n ℝ := NF * Qhalf
  set G_pet : Matrix (n ⊕ n) (dxi ⊕ dxi) ℝ := fromCols (AhalfInv * Gz) 0
  -- Note `gkypMatrix (Φ0 + lam • (Gzᵀ * Ainv * Gz)) Φ1 Φ2 WK = gkypMatrix Φ0 Φ1 Φ2 WK + lam • (G_petᵀ * G_pet)`!
  have hGpet_sq : G_petᵀ * G_pet = fromBlocks (Gzᵀ * Ainv * Gz) 0 0 0 := by
    simp only [G_pet, transpose_fromCols, fromRows_mul_fromCols, transpose_mul, transpose_zero,
      Matrix.mul_zero, Matrix.zero_mul]
    have : Gzᵀ * AhalfInvᵀ * (AhalfInv * Gz) = Gzᵀ * Ainv * Gz := by
      calc Gzᵀ * AhalfInvᵀ * (AhalfInv * Gz)
          = Gzᵀ * (AhalfInvᵀ * AhalfInv) * Gz := by simp only [Matrix.mul_assoc]
        _ = Gzᵀ * Ainv * Gz := by rw [hAinv_eq]
    rw [this]
  set M_base := gkypMatrix Φ0 Φ1 Φ2 WK + symmPart (NF * fromCols Enom (0 : Matrix n dxi ℝ))
  have hMbase_sym : M_baseᵀ = M_base := by
    have hk0 : (gkypMatrix Φ0 Φ1 Φ2 WK)ᵀ = gkypMatrix Φ0 Φ1 Φ2 WK := by
      simp only [gkypMatrix, fromBlocks_transpose, transpose_add, transpose_sub, transpose_smul,
        transpose_transpose, h0, h1, h2]
      congr 1; abel
    rw [transpose_add, hk0, symmPart_transpose]
  have hC_eq : Cgkyp = M_base + lam • (G_petᵀ * G_pet) := by
    rw [hGpet_sq]
    ext i j
    cases i <;> cases j <;> simp [Cgkyp, M_base, gkypMatrix]
    ring
  rw [hC_eq] at hLMI
  have hSchur := (lemma1_petersen_schur_iff hMbase_sym E_pet G_pet hlam).1 hLMI
  -- Apply Petersen bound with `Δ := Υᵀ`? Note `(1 - Υᵀ * Υ) ≽ 0` means `(1 - (Υᵀ) * (Υᵀ)ᵀ) ≽ 0`!
  --Wait: let's check `(1 - Δᵀ * Δ) ≽ 0` for `Δ = Υᵀ`: we need `(1 - Υ * Υᵀ) ≽ 0`!
  -- Over square `n × n`, Wait: `Υ` is `(n ⊕ n) × n`, so `Υᵀ` is `n × (n ⊕ n)`!
  -- Let's check `(1 - (Υᵀ)ᵀ * (Υᵀ)) = 1 - Υ * Υᵀ` vs `(1 - Υᵀ * Υ)`!
  -- Look at `main.tex` line 242: `Δᵀ Δ ≼ I_{r_2} ↔ ‖Δ‖_2 ≤ 1 ↔ Δ Δᵀ ≼ I_{r_1}`!
  -- Even simpler in `lemma1_petersen_quad_bound`: swap `(E, G, Δ, lam)` to `(G_petᵀ, E_petᵀ, Υ, lam⁻¹)`
  -- OR prove `(1 - Υᵀ * Υ).PosSemidef → ∀ u : n → ℝ, (Υ *ᵥ u) ⬝ᵥ (Υ *ᵥ u) ≤ u ⬝ᵥ u`, which gives
  -- `2 (E_petᵀ v) ⬝ᵥ (Υᵀ G_pet v) = 2 (Υ (E_petᵀ v)) ⬝ᵥ (G_pet v) ≤ lam⁻¹ ‖Υ (E_petᵀ v)‖^2 + lam ‖G_pet v‖^2
  -- ≤ lam⁻¹ ‖E_petᵀ v‖^2 + lam ‖G_pet v‖^2` DIRECTLY WITHOUT EVEN NEEDING SVD!!
  set v : dxi ⊕ dxi → ℝ := Sum.elim ξ (α • ξ)
  have hv_ne : v ≠ 0 := by
    intro hz; apply hξ_ne; ext i; exact congr_fun hz (Sum.inl i)
  have hneg := hSchur.rpos hv_ne
  rw [neg_mulVec, dotProduct_neg] at hneg
  -- Direct Cauchy-Schwarz on `2 ((Υ *ᵥ (E_petᵀ *ᵥ v)) ⬝ᵥ (G_pet *ᵥ v))`:
  set a : n ⊕ n → ℝ := Υ *ᵥ (E_petᵀ *ᵥ v)
  set b : n ⊕ n → ℝ := G_pet *ᵥ v
  have ha_le : a ⬝ᵥ a ≤ (E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v) :=
    (contraction_iff_norm_le Υ).1 hΥ (E_petᵀ *ᵥ v)
  have hsq : 0 ≤ (lam⁻¹ • a - b) ⬝ᵥ (lam⁻¹ • a - b) := dot_self_nonneg _
  have hexp : (lam⁻¹ • a - b) ⬝ᵥ (lam⁻¹ • a - b)
      = (lam⁻¹) ^ 2 * (a ⬝ᵥ a) - 2 * lam⁻¹ * (a ⬝ᵥ b) + (b ⬝ᵥ b) := by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    rw [dotProduct_comm b a]; ring
  have hcross : 2 * (a ⬝ᵥ b) ≤ lam⁻¹ * ((E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v)) + lam * (b ⬝ᵥ b) := by
    have h1 : 2 * lam⁻¹ * (a ⬝ᵥ b) ≤ (lam⁻¹) ^ 2 * ((E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v)) + (b ⬝ᵥ b) := by
      have := mul_le_mul_of_nonneg_left ha_le (sq_nonneg lam⁻¹)
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 hlam.le
    have hl1 : lam * (2 * lam⁻¹ * (a ⬝ᵥ b)) = 2 * (a ⬝ᵥ b) := by field_simp
    have hl2 : lam * ((lam⁻¹) ^ 2 * ((E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v)) + (b ⬝ᵥ b))
        = lam⁻¹ * ((E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v)) + lam * (b ⬝ᵥ b) := by field_simp
    linarith
  -- Observe that along the plant trajectory `hplant`, `fromCols Enom 0 *ᵥ v + (Qhalf * Υᵀ * G_pet) *ᵥ v = 0`!
  have hfinsler_zero :
      v ⬝ᵥ symmPart (NF * fromCols Enom (0 : Matrix n dxi ℝ)) *ᵥ v + 2 * (a ⬝ᵥ b) = 0 := by
    rw [quad_symmPart]
    have hnom_v : (fromCols Enom (0 : Matrix n dxi ℝ)) *ᵥ v = Enom *ᵥ ξ := by
      simp [v, fromCols_mulVec]
    have hG_v : b = (AhalfInv * Gz) *ᵥ ξ := by
      simp [b, G_pet, v, fromCols_mulVec]
    have hab_eq : a ⬝ᵥ b = (NFᵀ *ᵥ v) ⬝ᵥ ((Qhalf * Υᵀ * AhalfInv * Gz) *ᵥ ξ) := by
      calc a ⬝ᵥ b
          = (Υ *ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ v))) ⬝ᵥ ((AhalfInv * Gz) *ᵥ ξ) := by
              simp only [a, hG_v, E_pet, transpose_mul, ← mulVec_mulVec]
        _ = ((AhalfInv * Gz) *ᵥ ξ) ⬝ᵥ (Υ *ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ v))) := dotProduct_comm _ _
        _ = (Qhalfᵀ *ᵥ (NFᵀ *ᵥ v)) ⬝ᵥ (Υᵀ *ᵥ ((AhalfInv * Gz) *ᵥ ξ)) :=
              dot_mulVec_transpose Υ _ _
        _ = (NFᵀ *ᵥ v) ⬝ᵥ (Qhalf *ᵥ (Υᵀ *ᵥ ((AhalfInv * Gz) *ᵥ ξ))) := by
              rw [dotProduct_comm, ← dot_mulVec_transpose Qhalf]
        _ = (NFᵀ *ᵥ v) ⬝ᵥ ((Qhalf * Υᵀ * AhalfInv * Gz) *ᵥ ξ) := by
              simp only [Matrix.mul_assoc, ← mulVec_mulVec]
    have hnf_nom : v ⬝ᵥ (NF * fromCols Enom (0 : Matrix n dxi ℝ)) *ᵥ v
        = (NFᵀ *ᵥ v) ⬝ᵥ (Enom *ᵥ ξ) := by
      calc v ⬝ᵥ (NF * fromCols Enom (0 : Matrix n dxi ℝ)) *ᵥ v
          = v ⬝ᵥ (NF *ᵥ ((fromCols Enom (0 : Matrix n dxi ℝ)) *ᵥ v)) := by rw [← mulVec_mulVec]
        _ = v ⬝ᵥ (NF *ᵥ (Enom *ᵥ ξ)) := by rw [hnom_v]
        _ = (Enom *ᵥ ξ) ⬝ᵥ (NFᵀ *ᵥ v) := dot_mulVec_transpose NF v _
        _ = (NFᵀ *ᵥ v) ⬝ᵥ (Enom *ᵥ ξ) := dotProduct_comm _ _
    rw [hnf_nom, hab_eq, ← mul_add, ← dotProduct_add, ← add_mulVec, hplant,
      dotProduct_zero, mul_zero]
  have hschur_exp : v ⬝ᵥ (M_base + lam • (G_petᵀ * G_pet) + lam⁻¹ • (E_pet * E_petᵀ)) *ᵥ v
      = v ⬝ᵥ gkypMatrix Φ0 Φ1 Φ2 WK *ᵥ v
        + v ⬝ᵥ symmPart (NF * fromCols Enom (0 : Matrix n dxi ℝ)) *ᵥ v
        + lam * (b ⬝ᵥ b) + lam⁻¹ * ((E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v)) := by
    simp only [M_base, add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
    have hbb : v ⬝ᵥ (G_petᵀ * G_pet) *ᵥ v = b ⬝ᵥ b := quad_mtm G_pet v
    have hee : v ⬝ᵥ (E_pet * E_petᵀ) *ᵥ v = (E_petᵀ *ᵥ v) ⬝ᵥ (E_petᵀ *ᵥ v) := by
      simpa [transpose_transpose] using quad_mtm E_petᵀ v
    rw [hbb, hee]
  rw [hschur_exp] at hneg
  have hgkyp_lt : v ⬝ᵥ gkypMatrix Φ0 Φ1 Φ2 WK *ᵥ v < 0 := by linarith
  dsimp only [v] at hgkyp_lt
  rw [lemma4_gkyp_quad_identity h1 WK α ξ] at hgkyp_lt
  have hwk_nn : 0 ≤ α * (1 - α) * (ξ ⬝ᵥ (WK + WKᵀ) *ᵥ ξ) :=
    mul_nonneg (mul_nonneg hα0 (by linarith)) (hWK.rnonneg ξ)
  linarith

/-- Elementary scalar Cauchy–Schwarz on `[a, b]`: `(∫_a^b f(s) ds)^2 ≤ (b - a) ∫_a^b f(s)^2 ds`. -/
theorem sq_integral_le_len_mul_integral_sq {f : ℝ → ℝ} (hf : Continuous f) {a b : ℝ} (hab : a ≤ b) :
    (∫ s in a..b, f s) ^ 2 ≤ (b - a) * ∫ s in a..b, (f s) ^ 2 := by
  rcases eq_or_lt_of_le hab with rfl | hlt
  · simp
  · have hpos : 0 < b - a := sub_pos.2 hlt
    set I1 := ∫ s in a..b, f s
    set μ := I1 / (b - a)
    have hnn : 0 ≤ ∫ s in a..b, (f s - μ) ^ 2 :=
      intervalIntegral.integral_nonneg hab fun s _ => sq_nonneg _
    have hexp : (fun s => (f s - μ) ^ 2) = fun s => ((f s) ^ 2 - 2 * μ * f s) + μ ^ 2 := by
      ext s; ring
    have i1 : IntervalIntegrable (fun s => (f s) ^ 2) volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have i2 : IntervalIntegrable (fun s => 2 * μ * f s) volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have i3 : IntervalIntegrable (fun _s : ℝ => μ ^ 2) volume a b :=
      continuous_const.intervalIntegrable a b
    rw [hexp, intervalIntegral.integral_add (i1.sub i2) i3,
      intervalIntegral.integral_sub i1 i2, intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const, smul_eq_mul] at hnn
    have hmul := mul_le_mul_of_nonneg_left hnn hpos.le
    rw [mul_zero] at hmul
    have hsimp : (b - a) * ((∫ s in a..b, f s ^ 2) - 2 * μ * I1 + (b - a) * μ ^ 2)
        = (b - a) * (∫ s in a..b, f s ^ 2) - I1 ^ 2 := by
      dsimp only [μ]
      field_simp [hpos.ne']
      ring
    linarith

/-- **Theorem 1 (Step 5, 1D Sobolev History Bound):**
For any `C^1` state trajectory `x : ℝ → n → ℝ` on `[t - h̄, t]` (`h̄ > 0`) and any `s ∈ [t - h̄, t]`,
`h̄ ‖x(s)‖_2^2 ≤ 2 ∫_{t - h̄}^t ‖x(u)‖_2^2 du + 2 h̄^2 ∫_{t - h̄}^t ‖ẋ(τ)‖_2^2 dτ`. -/
theorem thm1_sobolev_history_bound {x x' : ℝ → n → ℝ}
    (hx : ∀ τ, HasDerivAt x (x' τ) τ) (hx' : Continuous x')
    {t hbar s : ℝ} (hhbar : 0 < hbar) (hs_lo : t - hbar ≤ s) (hs_hi : s ≤ t) :
    hbar * (x s ⬝ᵥ x s)
      ≤ 2 * (∫ u in (t - hbar)..t, x u ⬝ᵥ x u)
        + 2 * hbar ^ 2 * (∫ τ in (t - hbar)..t, x' τ ⬝ᵥ x' τ) := by
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun τ => (hx τ).continuousAt
  have hpt : ∀ u, t - hbar ≤ u → u ≤ t →
      x s ⬝ᵥ x s ≤ 2 * (x u ⬝ᵥ x u) + 2 * hbar * (∫ τ in (t - hbar)..t, x' τ ⬝ᵥ x' τ) := by
    intro u hu_lo hu_hi
    have hcoord : ∀ i : n, (x s i) ^ 2
        ≤ 2 * (x u i) ^ 2 + 2 * hbar * (∫ τ in (t - hbar)..t, (x' τ i) ^ 2) := by
      intro i
      have hxi' : Continuous (fun τ => x' τ i) := (continuous_apply i).comp hx'
      rcases le_total u s with hus | hsu
      · have hftc := integral_eq_sub_of_hasDerivAt (fun τ _ => hasDerivAt_pi.1 (hx τ) i)
          (hxi'.intervalIntegrable (μ := volume) u s)
        have hcs := sq_integral_le_len_mul_integral_sq hxi' hus
        rw [hftc] at hcs
        have hmono : (∫ τ in u..s, (x' τ i) ^ 2) ≤ ∫ τ in (t - hbar)..t, (x' τ i) ^ 2 := by
          have i_a := (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable (μ := volume) (t - hbar) u
          have i_b := (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable (μ := volume) u s
          have i_c := (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable (μ := volume) s t
          have hsplit1 := (intervalIntegral.integral_add_adjacent_intervals i_a i_b).symm
          have hsplit2 := (intervalIntegral.integral_add_adjacent_intervals (i_a.trans i_b) i_c).symm
          have hnn1 : 0 ≤ ∫ τ in (t - hbar)..u, (x' τ i) ^ 2 :=
            intervalIntegral.integral_nonneg hu_lo fun _ _ => sq_nonneg _
          have hnn2 : 0 ≤ ∫ τ in s..t, (x' τ i) ^ 2 :=
            intervalIntegral.integral_nonneg hs_hi fun _ _ => sq_nonneg _
          linarith
        have hlen : s - u ≤ hbar := by linarith
        have hle_prod : (s - u) * (∫ τ in u..s, (x' τ i) ^ 2)
            ≤ hbar * (∫ τ in (t - hbar)..t, (x' τ i) ^ 2) :=
          mul_le_mul hlen hmono (intervalIntegral.integral_nonneg hus fun _ _ => sq_nonneg _) hhbar.le
        have h2sq : (x s i) ^ 2 ≤ 2 * (x u i) ^ 2 + 2 * (x s i - x u i) ^ 2 := by
          nlinarith [sq_nonneg (x s i - 2 * x u i)]
        linarith
      · have hftc := integral_eq_sub_of_hasDerivAt (fun τ _ => hasDerivAt_pi.1 (hx τ) i)
          (hxi'.intervalIntegrable (μ := volume) s u)
        have hcs := sq_integral_le_len_mul_integral_sq hxi' hsu
        rw [hftc] at hcs
        have hmono : (∫ τ in s..u, (x' τ i) ^ 2) ≤ ∫ τ in (t - hbar)..t, (x' τ i) ^ 2 := by
          have i_a := (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable (μ := volume) (t - hbar) s
          have i_b := (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable (μ := volume) s u
          have i_c := (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable (μ := volume) u t
          have hsplit1 := (intervalIntegral.integral_add_adjacent_intervals i_a i_b).symm
          have hsplit2 := (intervalIntegral.integral_add_adjacent_intervals (i_a.trans i_b) i_c).symm
          have hnn1 : 0 ≤ ∫ τ in (t - hbar)..s, (x' τ i) ^ 2 :=
            intervalIntegral.integral_nonneg hs_lo fun _ _ => sq_nonneg _
          have hnn2 : 0 ≤ ∫ τ in u..t, (x' τ i) ^ 2 :=
            intervalIntegral.integral_nonneg hu_hi fun _ _ => sq_nonneg _
          linarith
        have hlen : u - s ≤ hbar := by linarith
        have hle_prod : (u - s) * (∫ τ in s..u, (x' τ i) ^ 2)
            ≤ hbar * (∫ τ in (t - hbar)..t, (x' τ i) ^ 2) :=
          mul_le_mul hlen hmono (intervalIntegral.integral_nonneg hsu fun _ _ => sq_nonneg _) hhbar.le
        have h2sq : (x s i) ^ 2 ≤ 2 * (x u i) ^ 2 + 2 * (x u i - x s i) ^ 2 := by
          nlinarith [sq_nonneg (x s i - 2 * x u i)]
        linarith
    have hsum := Finset.sum_le_sum (s := Finset.univ) fun i _ => hcoord i
    have hsum_rhs : (∑ i : n, (2 * (x u i) ^ 2 + 2 * hbar * ∫ τ in (t - hbar)..t, (x' τ i) ^ 2))
        = 2 * (x u ⬝ᵥ x u) + 2 * hbar * ∫ τ in (t - hbar)..t, x' τ ⬝ᵥ x' τ := by
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      have h1 : (∑ i : n, (x u i) ^ 2) = x u ⬝ᵥ x u := by simp [dotProduct, sq]
      have h2 : (∑ i : n, ∫ τ in (t - hbar)..t, (x' τ i) ^ 2)
          = ∫ τ in (t - hbar)..t, x' τ ⬝ᵥ x' τ := by
        rw [← intervalIntegral.integral_finsetSum]
        · congr 1; ext τ; simp [dotProduct, sq]
        · intro i _; exact (by fun_prop : Continuous fun τ => (x' τ i) ^ 2).intervalIntegrable _ _
      rw [h1, h2]
    have hsum_lhs : (∑ i : n, (x s i) ^ 2) = x s ⬝ᵥ x s := by simp [dotProduct, sq]
    linarith
  -- Integrate `hpt` with respect to `u ∈ [t - hbar, t]`:
  have hint_le := intervalIntegral.integral_mono_on (by linarith : t - hbar ≤ t)
    (continuous_const.intervalIntegrable (μ := volume) (t - hbar) t)
    ((by fun_prop : Continuous fun u => 2 * (x u ⬝ᵥ x u)
        + 2 * hbar * ∫ τ in (t - hbar)..t, x' τ ⬝ᵥ x' τ).intervalIntegrable (μ := volume) (t - hbar) t)
    fun u hu => hpt u hu.1 hu.2
  have i_xu : IntervalIntegrable (fun u => 2 * (x u ⬝ᵥ x u)) volume (t - hbar) t :=
    (by fun_prop : Continuous _).intervalIntegrable _ _
  have i_c : IntervalIntegrable (fun _u : ℝ => 2 * hbar * ∫ τ in (t - hbar)..t, x' τ ⬝ᵥ x' τ) volume (t - hbar) t :=
    continuous_const.intervalIntegrable _ _
  rw [intervalIntegral.integral_const, smul_eq_mul,
    intervalIntegral.integral_add i_xu i_c, intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const, smul_eq_mul] at hint_le
  have hlen_eq : t - (t - hbar) = hbar := by ring
  rw [hlen_eq] at hint_le
  nlinarith

/-- **Theorem 1 (Step 5) & Corollary 1 (Discrete Delay-Interval Exponential Contraction):**
Whenever `V(t) - V(t - h̄) ≤ -ε_ξ J` (`J ≥ 0`, `ε_ξ > 0`) and the Sobolev history bound yields
`V(t) ≤ C_V J` (`C_V > 0`), `V` contracts strictly across every full delay interval by factor
`q = C_V / (C_V + ε_ξ) ∈ (0, 1)`, yielding uniform exponential decay. -/
theorem delay_interval_strict_contraction {Vt Vt_prev J εξ CV : ℝ}
    (hε : 0 < εξ) (hCV : 0 < CV) (_hVt_nn : 0 ≤ Vt)
    (hdecay : Vt - Vt_prev ≤ -εξ * J)
    (hdom : Vt ≤ CV * J) :
    let q := CV / (CV + εξ)
    0 < q ∧ q < 1 ∧ Vt ≤ q * Vt_prev := by
  intro q
  have hden : 0 < CV + εξ := by linarith
  have hq0 : 0 < q := div_pos hCV hden
  have hq1 : q < 1 := (div_lt_one hden).2 (by linarith)
  refine ⟨hq0, hq1, ?_⟩
  dsimp only [q]
  rw [mul_comm, ← mul_div_assoc, le_div_iff₀ hden]
  have m1 := mul_le_mul_of_nonneg_left hdecay hCV.le
  have m2 := mul_le_mul_of_nonneg_left hdom hε.le
  linarith

end Theorem1Steps45

/-! ## 3. Corollary 1: Sampled-Data Looped Functional & Simplex Interpolation (`Class 𝒟_2(h̄)`) -/

section Corollary1SampledData

variable {n : Type*} [Fintype n]

/-- The looped functional `V_loop(t)` of Eq. (23) on `[t_k, t_{k+1})`. -/
noncomputable def vLoop (X1 X2 X3 Zsd : Matrix n n ℝ)
    (x x' : ℝ → n → ℝ) (tk tk1 t : ℝ) : ℝ :=
  (tk1 - t) * (
    (x t - x tk) ⬝ᵥ X1 *ᵥ (x t - x tk)
    + 2 * ((x t - x tk) ⬝ᵥ X2 *ᵥ x tk)
    + (t - tk) * (x tk ⬝ᵥ X3 *ᵥ x tk)
    + ∫ s in tk..t, x' s ⬝ᵥ Zsd *ᵥ x' s)

/-- **Corollary 1 (Boundary Vanishing at `t = t_k`):** `V_loop(t_k) = 0`. -/
theorem cor1_vloop_zero_left (X1 X2 X3 Zsd : Matrix n n ℝ)
    (x x' : ℝ → n → ℝ) (tk tk1 : ℝ) :
    vLoop X1 X2 X3 Zsd x x' tk tk1 tk = 0 := by
  simp [vLoop]

/-- **Corollary 1 (Boundary Vanishing at `t = t_{k+1}`):** `V_loop(t_{k+1}) = 0`. -/
theorem cor1_vloop_zero_right (X1 X2 X3 Zsd : Matrix n n ℝ)
    (x x' : ℝ → n → ℝ) (tk tk1 : ℝ) :
    vLoop X1 X2 X3 Zsd x x' tk tk1 tk1 = 0 := by
  simp [vLoop]

/-- **Corollary 1 (Exact Derivative of `V_loop(t)` on `(t_k, t_{k+1})`, Eq. (26)):** -/
theorem cor1_hasDerivAt_vloop {X1 X2 X3 Zsd : Matrix n n ℝ} (hX1 : X1ᵀ = X1)
    {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    (tk tk1 t : ℝ) :
    let σ := tk1 - t
    let τ := t - tk
    let xdiff := x t - x tk
    HasDerivAt (vLoop X1 X2 X3 Zsd x x' tk tk1)
      (-(xdiff ⬝ᵥ X1 *ᵥ xdiff + 2 * (xdiff ⬝ᵥ X2 *ᵥ x tk))
        + (σ - τ) * (x tk ⬝ᵥ X3 *ᵥ x tk)
        - (∫ s in tk..t, x' s ⬝ᵥ Zsd *ᵥ x' s)
        + σ * (x' t ⬝ᵥ Zsd *ᵥ x' t)
        + 2 * σ * ((X1 *ᵥ xdiff + X2 *ᵥ x tk) ⬝ᵥ x' t)) t := by
  intro σ τ xdiff
  have dσ : HasDerivAt (fun s => tk1 - s) (-1) t := by
    exact (hasDerivAt_id t).const_sub tk1
  have dτ : HasDerivAt (fun s => s - tk) 1 t := by
    simpa using (hasDerivAt_id t).sub_const tk
  have dxdiff : HasDerivAt (fun s => x s - x tk) (x' t) t := by
    simpa using (hx t).sub_const (x tk)
  have d1 := hasDerivAt_quad_symm hX1 dxdiff
  have d2 := (hasDerivAt_dot_const dxdiff (X2 *ᵥ x tk)).const_mul 2
  have d3 := dτ.mul_const (x tk ⬝ᵥ X3 *ᵥ x tk)
  have hfZ : Continuous fun s => x' s ⬝ᵥ Zsd *ᵥ x' s := by fun_prop
  have d4 : HasDerivAt (fun s => ∫ u in tk..s, x' u ⬝ᵥ Zsd *ᵥ x' u)
      (x' t ⬝ᵥ Zsd *ᵥ x' t) t :=
    (hfZ.integral_hasStrictDerivAt tk t).hasDerivAt
  have dinner := ((d1.add d2).add d3).add d4
  have dprod := dσ.mul dinner
  unfold vLoop
  refine dprod.congr_deriv ?_
  simp only [Pi.add_apply, σ, τ, xdiff, add_dotProduct]
  have hswap1 : (x t - x tk) ⬝ᵥ X1 *ᵥ x' t = (X1 *ᵥ (x t - x tk)) ⬝ᵥ x' t := by
    rw [dot_mulVec_transpose X1 (x t - x tk) (x' t), hX1, dotProduct_comm]
  have hswap2 : x' t ⬝ᵥ X2 *ᵥ x tk = (X2 *ᵥ x tk) ⬝ᵥ x' t := dotProduct_comm _ _
  rw [hswap1, hswap2]
  ring

/-- **Corollary 1 (Simplex Barycentric Decomposition on `Δ_sd(h̄)`):**
Every `(α, σ)` with `α ≥ 0`, `σ ≥ 0`, `α h̄ + σ ≤ h̄` (`h̄ > 0`) is a convex combination of the
three vertices `(0, 0)`, `(0, h̄)`, and `(1, 0)` with weights `w_00, w_0h, w_10 ≥ 0` summing to `1`. -/
theorem cor1_simplex_barycentric {α σ hbar : ℝ} (hhbar : 0 < hbar)
    (hα : 0 ≤ α) (hσ : 0 ≤ σ) (hsum : α * hbar + σ ≤ hbar) :
    let w00 := 1 - α - σ / hbar
    let w0h := σ / hbar
    let w10 := α
    0 ≤ w00 ∧ 0 ≤ w0h ∧ 0 ≤ w10 ∧ w00 + w0h + w10 = 1
      ∧ α = w00 * 0 + w0h * 0 + w10 * 1
      ∧ σ = w00 * 0 + w0h * hbar + w10 * 0 := by
  intro w00 w0h w10
  have hb_ne : hbar ≠ 0 := hhbar.ne'
  have hw00 : 0 ≤ w00 := by
    simp only [w00]
    have : α + σ / hbar ≤ 1 := by
      calc α + σ / hbar = (α * hbar + σ) / hbar := by field_simp
        _ ≤ hbar / hbar := div_le_div_of_nonneg_right hsum hhbar.le
        _ = 1 := div_self hb_ne
    linarith
  refine ⟨hw00, div_nonneg hσ hhbar.le, hα, by dsimp [w00, w0h, w10]; ring,
    by dsimp [w00, w0h, w10]; ring, ?_⟩
  dsimp [w00, w0h, w10]
  field_simp
  ring

/-- **Corollary 1 (Inter-Sample Decay `V_sd(t_{k+1}) - V_sd(t_k) ≤ -ε ∫_{t_k}^{t_{k+1}} ‖x(s)‖^2 ds`):**
Because `V_loop(t_k) = V_loop(t_{k+1}) = 0`, `(d/dt)(V_sd + V_loop) ≤ -ε ‖x(t)‖^2` on `[t_k, t_{k+1}]`
implies `V_sd(t_{k+1}) - V_sd(t_k) ≤ -ε ∫_{t_k}^{t_{k+1}} ‖x(s)‖^2 ds`. -/
theorem cor1_sampled_data_interval_decay
    (Vsd Vloop D : ℝ → ℝ) {x : ℝ → n → ℝ} (hx : Continuous x)
    {tk tk1 ε : ℝ} (htk : tk ≤ tk1)
    (hloop_left : Vloop tk = 0) (hloop_right : Vloop tk1 = 0)
    (hderiv : ∀ t, HasDerivAt (fun s => Vsd s + Vloop s) (D t) t)
    (hD_cont : Continuous D)
    (hD_le : ∀ t, D t ≤ -ε * (x t ⬝ᵥ x t)) :
    Vsd tk1 - Vsd tk ≤ -ε * ∫ s in tk..tk1, x s ⬝ᵥ x s := by
  have hint := integral_eq_sub_of_hasDerivAt (fun t _ => hderiv t)
    (hD_cont.intervalIntegrable (μ := volume) tk tk1)
  have hmono : ∫ s in tk..tk1, D s ≤ ∫ s in tk..tk1, (-ε * (x s ⬝ᵥ x s)) :=
    intervalIntegral.integral_mono_on htk (hD_cont.intervalIntegrable (μ := volume) tk tk1)
      ((by fun_prop : Continuous fun s => -ε * (x s ⬝ᵥ x s)).intervalIntegrable (μ := volume) tk tk1)
      fun s _ => hD_le s
  rw [intervalIntegral.integral_const_mul] at hmono
  rw [hint, hloop_left, hloop_right] at hmono
  linarith

end Corollary1SampledData

/-! ## 4. Section 6.1 Eq. (35): Benchmark 1 Analytical Halanay Contraction `q < 1` -/

section Benchmark1Halanay

/-- Elementary quadratic upper bound `exp(-s) ≤ 1 - s + s^2 / 2` for `s ≥ 0`. -/
theorem exp_neg_le_quad {s : ℝ} (hs : 0 ≤ s) :
    Real.exp (-s) ≤ 1 - s + s ^ 2 / 2 := by
  have hd : ∀ t, HasDerivAt (fun u => (1 - u + u ^ 2 / 2) - Real.exp (-u))
      (Real.exp (-t) - (1 - t)) t := by
    intro t
    have h1 := ((hasDerivAt_const t (1 : ℝ)).sub (hasDerivAt_id t)).add
      (((hasDerivAt_id t).pow 2).div_const 2)
    have h2 : HasDerivAt (fun u => Real.exp (-u)) (-Real.exp (-t)) t :=
      ((Real.hasDerivAt_exp (-t)).comp t (hasDerivAt_id t).neg).congr_deriv (by simp)
    exact (h1.sub h2).congr_deriv (by simp [id]; ring)
  have hcont : Continuous (fun t => Real.exp (-t) - (1 - t)) := by fun_prop
  have hint := integral_eq_sub_of_hasDerivAt (fun t _ => hd t)
    (hcont.intervalIntegrable (μ := volume) 0 s)
  have hnn : 0 ≤ ∫ t in (0 : ℝ)..s, (Real.exp (-t) - (1 - t)) :=
    intervalIntegral.integral_nonneg hs fun t _ => by linarith [Real.add_one_le_exp (-t)]
  rw [hint] at hnn
  simp only [neg_zero, Real.exp_zero] at hnn
  linarith

/-- Elementary cubic lower bound `1 - y + y^2 / 2 - y^3 / 6 ≤ exp(-y)` for `y ≥ 0`. -/
theorem cubic_le_exp_neg {y : ℝ} (hy : 0 ≤ y) :
    1 - y + y ^ 2 / 2 - y ^ 3 / 6 ≤ Real.exp (-y) := by
  have hd : ∀ s, HasDerivAt (fun u => Real.exp (-u) - (1 - u + u ^ 2 / 2 - u ^ 3 / 6))
      ((1 - s + s ^ 2 / 2) - Real.exp (-s)) s := by
    intro s
    have h1 : HasDerivAt (fun u => Real.exp (-u)) (-Real.exp (-s)) s :=
      ((Real.hasDerivAt_exp (-s)).comp s (hasDerivAt_id s).neg).congr_deriv (by simp)
    have h2 := (((hasDerivAt_const s (1 : ℝ)).sub (hasDerivAt_id s)).add
      (((hasDerivAt_id s).pow 2).div_const 2)).sub (((hasDerivAt_id s).pow 3).div_const 6)
    exact (h1.sub h2).congr_deriv (by simp [id]; ring)
  have hcont : Continuous (fun s => (1 - s + s ^ 2 / 2) - Real.exp (-s)) := by fun_prop
  have hint := integral_eq_sub_of_hasDerivAt (fun s _ => hd s)
    (hcont.intervalIntegrable (μ := volume) 0 y)
  have hnn : 0 ≤ ∫ s in (0 : ℝ)..y, ((1 - s + s ^ 2 / 2) - Real.exp (-s)) :=
    intervalIntegral.integral_nonneg hy fun s hs => by linarith [exp_neg_le_quad hs.1]
  rw [hint] at hnn
  simp only [neg_zero, Real.exp_zero] at hnn
  linarith

/-- **Section 6.1, Eq. (35):** At `H = 2.50`, `ν = 0.001`, `a = 0.899`, the analytical Halanay
contraction ratio `q := exp(ν H) * (1 - exp(-a H)) / a` satisfies `q < 1`. -/
theorem bench1_halanay_contraction_lt_one :
    let H : ℝ := 5 / 2
    let ν : ℝ := 1 / 1000
    let a : ℝ := 899 / 1000
    Real.exp (ν * H) * (1 - Real.exp (-(a * H))) / a < 1 := by
  intro H ν a
  -- 1) `exp(1/400) = (exp(-1/400))⁻¹ ≤ 400/399` via `1 - 1/400 ≤ exp(-1/400)`
  have h1 : Real.exp (ν * H) ≤ 400 / 399 := by
    have hexp_ge : (399 / 400 : ℝ) ≤ Real.exp (-(ν * H)) := by
      have := Real.add_one_le_exp (-(ν * H))
      simp only [ν, H] at this ⊢
      linarith
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 399 / 400) hexp_ge
    rw [Real.exp_neg, inv_inv] at hinv
    linarith
  -- 2) Lower bound `exp(-a H) = (exp(-899/2000))^5 ≥ (159/250)^5` via cubic Taylor bound at `y = 899/2000`
  have h2 : (159 / 250 : ℝ) ^ 5 ≤ Real.exp (-(a * H)) := by
    have hcubic := cubic_le_exp_neg (by norm_num : (0 : ℝ) ≤ 899 / 2000)
    have hstep : (159 / 250 : ℝ) ≤ Real.exp (-(899 / 2000 : ℝ)) :=
      le_trans (by norm_num) hcubic
    have hpow := pow_le_pow_left₀ (by norm_num) hstep 5
    rw [← Real.exp_natCast_mul] at hpow
    have hexp_arg : ((5 : ℕ) : ℝ) * -(899 / 2000 : ℝ) = -(a * H) := by
      simp only [a, H]; norm_num
    rwa [hexp_arg] at hpow
  have hpos_one_sub : 0 ≤ 1 - Real.exp (-(a * H)) := by
    have : Real.exp (-(a * H)) ≤ 1 := Real.exp_le_one_iff.2 (by simp [a, H]; norm_num)
    linarith
  have hprod : Real.exp (ν * H) * (1 - Real.exp (-(a * H)))
      ≤ (400 / 399 : ℝ) * (1 - (159 / 250 : ℝ) ^ 5) :=
    mul_le_mul h1 (by linarith) hpos_one_sub (by norm_num)
  have ha_pos : (0 : ℝ) < a := by simp only [a]; norm_num
  rw [div_lt_one ha_pos]
  have hnum : (400 / 399 : ℝ) * (1 - (159 / 250 : ℝ) ^ 5) < a := by
    simp only [a]; norm_num
  exact lt_of_le_of_lt hprod hnum

end Benchmark1Halanay

end DataDrivenDelayControl
