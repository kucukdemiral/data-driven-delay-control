import DataDrivenDelayControl.EllipsoidAndLemmas

/-!
# Lemma 2, Eqs. (8a)–(8e), Eqs. (10a)–(10b), Eq. (18) & Appendix A.3, A.6:
# Bessel–Legendre Integral Inequalities up to `p = 3` and Exact Leibniz Derivative / Subdivision Laws

Machine-checked proofs from first principles (`HasDerivAt` and `intervalIntegral`) of:
* **Lemma 2 & Appendix A.3 (`p ∈ {0, 1, 2, 3}`):** Shifted Legendre polynomials `L_0, L_1, L_2, L_3`,
  exact integration-by-parts identities for `ζ_0, ζ_1, ζ_2, ζ_3`, Legendre orthogonality on `[a, b]`,
  and the full 3rd-order Bessel–Legendre integral inequality (plus orders `p = 0, 1, 2`);
* **Eqs. (8a)–(8e) & Appendix A.6:** Exact Leibniz differentiation of the scaled split-interval
  Legendre moments `α(t) ω_{1,r}(t)` and `(1 - α(t)) ω_{2,r}(t)` for `r = 0, 1, 2` (`p = 3`),
  verifying every coefficient and `ḣ`-sign (`-(6 - 3ḣ)`, `-2ḣ`, `+(2ḣ)`);
* **Eqs. (10a)–(10b) & Line 326:** Exact polynomial Legendre subdivision identities for `Ω_0`, `Ω_1`,
  and `Ω_2` (`p = 1, 2, 3`) across `[t - h̄, t - h] ∪ [t - h, t]`;
* **Eq. (18):** Exact Leibniz differentiation of both the fixed-horizon double integral (`R_0`)
  and the time-varying-delay double integral (`Z_1`, `∫_{t - h(t)}^t (s - t + h(t)) ẋᵀ Z_1 ẋ ds`).
-/

open Matrix BigOperators intervalIntegral MeasureTheory

namespace DataDrivenDelayControl

/-! ## 1. Shifted Legendre Polynomials and Lemma 2 (`p ∈ {0, 1, 2, 3}`, Appendix A.3) -/

section BesselLegendre

variable {n : Type*} [Fintype n]

/-- Normalized affine coordinate `u(a, b, s) := 2(s - a)/(b - a) - 1 = (2s - a - b)/(b - a)`. -/
noncomputable def legU (a b s : ℝ) : ℝ := (2 * s - a - b) / (b - a)

/-- Legendre polynomials `L_0, L_1, L_2, L_3` on `[-1, 1]`. -/
noncomputable def legL0 (_u : ℝ) : ℝ := 1
noncomputable def legL1 (u : ℝ) : ℝ := u
noncomputable def legL2 (u : ℝ) : ℝ := (3 * u ^ 2 - 1) / 2
noncomputable def legL3 (u : ℝ) : ℝ := (5 * u ^ 3 - 3 * u) / 2

/-- Normalized shifted-Legendre moments `Ω_r(a, b)` (`r = 0, 1, 2`). -/
noncomputable def omegaMom0 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  (b - a)⁻¹ • vint x a b

noncomputable def omegaMom1 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  (b - a)⁻¹ • vint (fun s => legL1 (legU a b s) • x s) a b

noncomputable def omegaMom2 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  (b - a)⁻¹ • vint (fun s => legL2 (legU a b s) • x s) a b

/-- The four Bessel–Legendre combinations `ζ_0, ζ_1, ζ_2, ζ_3` of Lemma 2. -/
noncomputable def blZeta0 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  x b - x a

noncomputable def blZeta1 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  x b + x a - (2 : ℝ) • omegaMom0 x a b

noncomputable def blZeta2 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  x b - x a - (6 : ℝ) • omegaMom1 x a b

noncomputable def blZeta3 (x : ℝ → n → ℝ) (a b : ℝ) : n → ℝ :=
  x b + x a - (2 : ℝ) • omegaMom0 x a b - (10 : ℝ) • omegaMom2 x a b

theorem hasDerivAt_legU (a b s : ℝ) :
    HasDerivAt (legU a b) (2 / (b - a)) s := by
  unfold legU
  have h := ((((hasDerivAt_id s).const_mul 2).sub_const a).sub_const b).div_const (b - a)
  simpa using h

theorem legU_left {a b : ℝ} (hab : a < b) : legU a b a = -1 := by
  have hne : b - a ≠ 0 := (sub_pos.2 hab).ne'
  unfold legU; field_simp; ring

theorem legU_right {a b : ℝ} (hab : a < b) : legU a b b = 1 := by
  have hne : b - a ≠ 0 := (sub_pos.2 hab).ne'
  unfold legU; field_simp; ring

theorem hasDerivAt_dot_const {x : ℝ → n → ℝ} {x' : n → ℝ} {s : ℝ}
    (hx : HasDerivAt x x' s) (c : n → ℝ) :
    HasDerivAt (fun s => x s ⬝ᵥ c) (x' ⬝ᵥ c) s := by
  simp only [dotProduct]
  exact HasDerivAt.fun_sum fun i _ => (hasDerivAt_pi.1 hx i).mul_const (c i)

theorem integral_dot_const {x : ℝ → n → ℝ} (hx : Continuous x) (a b : ℝ) (c : n → ℝ) :
    ∫ s in a..b, x s ⬝ᵥ c = vint x a b ⬝ᵥ c := by
  simp only [dotProduct, vint]
  rw [intervalIntegral.integral_finsetSum]
  · refine Finset.sum_congr rfl fun i _ => intervalIntegral.integral_mul_const _ _
  · intro i _; exact (((continuous_apply i).comp hx).mul continuous_const).intervalIntegrable _ _

theorem vint_smul_const (c : ℝ) {f : ℝ → n → ℝ} (_hf : Continuous f) (a b : ℝ) :
    vint (fun s => c • f s) a b = c • vint f a b := by
  ext i
  simp only [vint, Pi.smul_apply, smul_eq_mul]
  exact intervalIntegral.integral_const_mul c _

/-- Integration by parts for `r = 1, 2, 3` in Appendix A.3: `∫_a^b L_r(u(s)) ẋ(s) ds = ζ_r(a, b)`. -/
theorem vint_legL1_deriv {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s)
    (hx' : Continuous x') {a b : ℝ} (hab : a < b) :
    vint (fun s => legL1 (legU a b s) • x' s) a b = blZeta1 x a b := by
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun s => (hx s).continuousAt
  have hℓ : b - a ≠ 0 := (sub_pos.2 hab).ne'
  ext i
  simp only [vint, blZeta1, omegaMom0, Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  have hF : ∀ s, HasDerivAt (fun s => legL1 (legU a b s) * x s i)
      ((2 / (b - a)) * x s i + legL1 (legU a b s) * x' s i) s := fun s => by
    unfold legL1
    exact (hasDerivAt_legU a b s).mul (hasDerivAt_pi.1 (hx s) i)
  have hint := integral_eq_sub_of_hasDerivAt (fun s _ => hF s)
    (by unfold legL1 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b)
  have i1 : IntervalIntegrable (fun s => (2 / (b - a)) * x s i) volume a b :=
    (continuous_const.mul ((continuous_apply i).comp hxc)).intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun s => legL1 (legU a b s) * x' s i) volume a b := by
    unfold legL1 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  rw [intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul,
    legU_right hab, legU_left hab] at hint
  unfold legL1 at hint ⊢
  have : 2 * ((b - a)⁻¹ * ∫ s in a..b, x s i) = 2 / (b - a) * ∫ s in a..b, x s i := by ring
  linarith

theorem vint_legL2_deriv {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s)
    (hx' : Continuous x') {a b : ℝ} (hab : a < b) :
    vint (fun s => legL2 (legU a b s) • x' s) a b = blZeta2 x a b := by
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun s => (hx s).continuousAt
  have hℓ : b - a ≠ 0 := (sub_pos.2 hab).ne'
  ext i
  simp only [vint, blZeta2, omegaMom1, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
  have hL2 : ∀ s, HasDerivAt (fun s => legL2 (legU a b s))
      ((6 / (b - a)) * legL1 (legU a b s)) s := fun s => by
    unfold legL2 legL1
    have hp := ((((hasDerivAt_legU a b s).pow 2).const_mul 3).sub_const 1).div_const 2
    refine hp.congr_deriv ?_
    field_simp; ring
  have hF : ∀ s, HasDerivAt (fun s => legL2 (legU a b s) * x s i)
      ((6 / (b - a)) * (legL1 (legU a b s) * x s i) + legL2 (legU a b s) * x' s i) s := fun s => by
    have := (hL2 s).mul (hasDerivAt_pi.1 (hx s) i)
    exact this.congr_deriv (by ring)
  have hint := integral_eq_sub_of_hasDerivAt (fun s _ => hF s)
    (by unfold legL2 legL1 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b)
  have i1 : IntervalIntegrable (fun s => (6 / (b - a)) * (legL1 (legU a b s) * x s i)) volume a b := by
    unfold legL1 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  have i2 : IntervalIntegrable (fun s => legL2 (legU a b s) * x' s i) volume a b := by
    unfold legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  rw [intervalIntegral.integral_add i1 i2, intervalIntegral.integral_const_mul,
    legU_right hab, legU_left hab] at hint
  have h1 : legL2 1 = 1 := by unfold legL2; norm_num
  have hm1 : legL2 (-1) = 1 := by unfold legL2; norm_num
  rw [h1, hm1] at hint
  have : 6 * ((b - a)⁻¹ * ∫ s in a..b, legL1 (legU a b s) * x s i)
      = 6 / (b - a) * ∫ s in a..b, legL1 (legU a b s) * x s i := by ring
  linarith

theorem vint_legL3_deriv {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s)
    (hx' : Continuous x') {a b : ℝ} (hab : a < b) :
    vint (fun s => legL3 (legU a b s) • x' s) a b = blZeta3 x a b := by
  have hxc : Continuous x := continuous_iff_continuousAt.2 fun s => (hx s).continuousAt
  have hℓ : b - a ≠ 0 := (sub_pos.2 hab).ne'
  ext i
  simp only [vint, blZeta3, omegaMom0, omegaMom2, Pi.sub_apply, Pi.add_apply, Pi.smul_apply,
    smul_eq_mul]
  have hL3 : ∀ s, HasDerivAt (fun s => legL3 (legU a b s))
      ((2 / (b - a)) * x s i * 0 + ((10 / (b - a)) * legL2 (legU a b s) + (2 / (b - a)))) s := fun s => by
    unfold legL3 legL2
    have hp := ((((hasDerivAt_legU a b s).pow 3).const_mul 5).sub
      ((hasDerivAt_legU a b s).const_mul 3)).div_const 2
    refine hp.congr_deriv ?_
    field_simp; ring
  have hF : ∀ s, HasDerivAt (fun s => legL3 (legU a b s) * x s i)
      (((10 / (b - a)) * (legL2 (legU a b s) * x s i) + (2 / (b - a)) * x s i)
        + legL3 (legU a b s) * x' s i) s := fun s => by
    have := (hL3 s).mul (hasDerivAt_pi.1 (hx s) i)
    exact this.congr_deriv (by ring)
  have hint := integral_eq_sub_of_hasDerivAt (fun s _ => hF s)
    (by unfold legL3 legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b)
  have i12 : IntervalIntegrable
      (fun s => (10 / (b - a)) * (legL2 (legU a b s) * x s i) + (2 / (b - a)) * x s i) volume a b := by
    unfold legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  have i1 : IntervalIntegrable (fun s => (10 / (b - a)) * (legL2 (legU a b s) * x s i)) volume a b := by
    unfold legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  have i2 : IntervalIntegrable (fun s => (2 / (b - a)) * x s i) volume a b :=
    (continuous_const.mul ((continuous_apply i).comp hxc)).intervalIntegrable _ _
  have i3 : IntervalIntegrable (fun s => legL3 (legU a b s) * x' s i) volume a b := by
    unfold legL3 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  rw [intervalIntegral.integral_add i12 i3, intervalIntegral.integral_add i1 i2,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
    legU_right hab, legU_left hab] at hint
  have h1 : legL3 1 = 1 := by unfold legL3; norm_num
  have hm1 : legL3 (-1) = -1 := by unfold legL3; norm_num
  rw [h1, hm1] at hint
  have e0 : 2 * ((b - a)⁻¹ * ∫ s in a..b, x s i) = 2 / (b - a) * ∫ s in a..b, x s i := by ring
  have e2 : 10 * ((b - a)⁻¹ * ∫ s in a..b, legL2 (legU a b s) * x s i)
      = 10 / (b - a) * ∫ s in a..b, legL2 (legU a b s) * x s i := by ring
  linarith

/-- Polynomial moment integrals `∫_a^b u(s)^k ds` (`k = 0..6`) via exact antiderivative `(b-a)/(2(k+1)) u^{k+1}`. -/
theorem integral_legU_pow {a b : ℝ} (hab : a < b) (k : ℕ) :
    ∫ s in a..b, (legU a b s) ^ k = ((b - a) / (2 * (k + 1 : ℝ))) * (1 - (-1 : ℝ) ^ (k + 1)) := by
  have hℓ : b - a ≠ 0 := (sub_pos.2 hab).ne'
  have hk : (2 * (k + 1 : ℝ)) ≠ 0 := by positivity
  have hF : ∀ s, HasDerivAt (fun s => ((b - a) / (2 * (k + 1 : ℝ))) * (legU a b s) ^ (k + 1))
      ((legU a b s) ^ k) s := fun s => by
    have hp := ((hasDerivAt_legU a b s).pow (k + 1)).const_mul ((b - a) / (2 * (k + 1 : ℝ)))
    refine hp.congr_deriv ?_
    push_cast
    field_simp
  have hint := integral_eq_sub_of_hasDerivAt (fun s _ => hF s)
    (by unfold legU; exact (by fun_prop : Continuous _).intervalIntegrable a b)
  rw [hint, legU_right hab, legU_left hab, one_pow]
  ring

/-- **Lemma 2 (`p = 3` Full Bessel–Legendre Integral Inequality, Eq. (11) & Appendix A.3):**
For any `Q ≽ 0`, `a < b`, and `C¹` function `x : ℝ → n → ℝ`,
`-(b - a) ∫_a^b ẋ(s)ᵀ Q ẋ(s) ds ≤ -(ζ_0ᵀ Q ζ_0 + 3 ζ_1ᵀ Q ζ_1 + 5 ζ_2ᵀ Q ζ_2 + 7 ζ_3ᵀ Q ζ_3)`. -/
theorem lemma2_bessel_legendre_p3 {Q : Matrix n n ℝ} (hQ : Q.PosSemidef)
    {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    {a b : ℝ} (hab : a < b) :
    -((b - a) * ∫ s in a..b, x' s ⬝ᵥ Q *ᵥ x' s)
      ≤ -(blZeta0 x a b ⬝ᵥ Q *ᵥ blZeta0 x a b
          + 3 * (blZeta1 x a b ⬝ᵥ Q *ᵥ blZeta1 x a b)
          + 5 * (blZeta2 x a b ⬝ᵥ Q *ᵥ blZeta2 x a b)
          + 7 * (blZeta3 x a b ⬝ᵥ Q *ᵥ blZeta3 x a b)) := by
  have hℓ0 : 0 < b - a := sub_pos.2 hab
  have hℓ : b - a ≠ 0 := hℓ0.ne'
  set ℓ := b - a with hℓdef
  set ζ0 := blZeta0 x a b
  set ζ1 := blZeta1 x a b
  set ζ2 := blZeta2 x a b
  set ζ3 := blZeta3 x a b
  -- Define Legendre projection `p3(s) := ℓ⁻¹ (ζ0 + 3 L1 ζ1 + 5 L2 ζ2 + 7 L3 ζ3)` and residual `r3(s) := x'(s) - p3(s)`
  set p3 : ℝ → n → ℝ := fun s =>
    ℓ⁻¹ • (ζ0 + (3 * legL1 (legU a b s)) • ζ1
      + (5 * legL2 (legU a b s)) • ζ2 + (7 * legL3 (legU a b s)) • ζ3)
  have hint0 : ∀ c : n → ℝ, ∫ s in a..b, x' s ⬝ᵥ c = ζ0 ⬝ᵥ c := by
    intro c; rw [integral_dot_const hx' a b c, vint_deriv_eq_sub hx hx' a b]; rfl
  have hint1 : ∀ c : n → ℝ, ∫ s in a..b, legL1 (legU a b s) * (x' s ⬝ᵥ c) = ζ1 ⬝ᵥ c := by
    intro c
    have heq : (fun s => legL1 (legU a b s) * (x' s ⬝ᵥ c))
        = fun s => (legL1 (legU a b s) • x' s) ⬝ᵥ c := by
      funext s; rw [smul_dotProduct, smul_eq_mul]
    rw [heq, integral_dot_const (by unfold legL1 legU; fun_prop) a b c, vint_legL1_deriv hx hx' hab]
  have hint2 : ∀ c : n → ℝ, ∫ s in a..b, legL2 (legU a b s) * (x' s ⬝ᵥ c) = ζ2 ⬝ᵥ c := by
    intro c
    have heq : (fun s => legL2 (legU a b s) * (x' s ⬝ᵥ c))
        = fun s => (legL2 (legU a b s) • x' s) ⬝ᵥ c := by
      funext s; rw [smul_dotProduct, smul_eq_mul]
    rw [heq, integral_dot_const (by unfold legL2 legU; fun_prop) a b c, vint_legL2_deriv hx hx' hab]
  have hint3 : ∀ c : n → ℝ, ∫ s in a..b, legL3 (legU a b s) * (x' s ⬝ᵥ c) = ζ3 ⬝ᵥ c := by
    intro c
    have heq : (fun s => legL3 (legU a b s) * (x' s ⬝ᵥ c))
        = fun s => (legL3 (legU a b s) • x' s) ⬝ᵥ c := by
      funext s; rw [smul_dotProduct, smul_eq_mul]
    rw [heq, integral_dot_const (by unfold legL3 legU; fun_prop) a b c, vint_legL3_deriv hx hx' hab]
  -- Exact Legendre orthogonality integrals `∫ P(legU a b s) ds` via antiderivative of `P(u)`!
  have horth : ∀ (c0 c1 c2 c3 c4 c5 c6 : ℝ),
      ∫ s in a..b, (c0 + c1 * legU a b s + c2 * (legU a b s) ^ 2 + c3 * (legU a b s) ^ 3
          + c4 * (legU a b s) ^ 4 + c5 * (legU a b s) ^ 5 + c6 * (legU a b s) ^ 6)
        = ℓ * (c0 + c2 / 3 + c4 / 5 + c6 / 7) := by
    intro c0 c1 c2 c3 c4 c5 c6
    set F : ℝ → ℝ := fun s => (ℓ / 2) * (c0 * legU a b s + (c1 / 2) * (legU a b s) ^ 2
        + (c2 / 3) * (legU a b s) ^ 3 + (c3 / 4) * (legU a b s) ^ 4
        + (c4 / 5) * (legU a b s) ^ 5 + (c5 / 6) * (legU a b s) ^ 6
        + (c6 / 7) * (legU a b s) ^ 7)
    have hF : ∀ s, HasDerivAt F
        (c0 + c1 * legU a b s + c2 * (legU a b s) ^ 2 + c3 * (legU a b s) ^ 3
          + c4 * (legU a b s) ^ 4 + c5 * (legU a b s) ^ 5 + c6 * (legU a b s) ^ 6) s := fun s => by
      have du := hasDerivAt_legU a b s
      rw [← hℓdef] at du
      have hp := ((((((((du.const_mul c0).add ((du.pow 2).const_mul (c1 / 2))).add
        ((du.pow 3).const_mul (c2 / 3))).add ((du.pow 4).const_mul (c3 / 4))).add
        ((du.pow 5).const_mul (c4 / 5))).add ((du.pow 6).const_mul (c5 / 6))).add
        ((du.pow 7).const_mul (c6 / 7)))).const_mul (ℓ / 2)
      refine hp.congr_deriv ?_
      field_simp; ring
    have hi := integral_eq_sub_of_hasDerivAt (fun s _ => hF s)
      (by unfold legU; exact (by fun_prop : Continuous _).intervalIntegrable a b)
    rw [hi]
    simp only [F, legU_right hab, legU_left hab]
    ring
  -- Nonnegativity of `∫ (x'(s) - p3(s))ᵀ Q (x'(s) - p3(s)) ds`:
  have hnonneg : 0 ≤ ∫ s in a..b, (x' s - p3 s) ⬝ᵥ Q *ᵥ (x' s - p3 s) :=
    intervalIntegral.integral_nonneg hab.le fun s _ => hQ.rnonneg _
  set q00 := ζ0 ⬝ᵥ Q *ᵥ ζ0
  set q11 := ζ1 ⬝ᵥ Q *ᵥ ζ1
  set q22 := ζ2 ⬝ᵥ Q *ᵥ ζ2
  set q33 := ζ3 ⬝ᵥ Q *ᵥ ζ3
  set S_quad := q00 + 3 * q11 + 5 * q22 + 7 * q33
  -- Decompose `(x' - p3)ᵀ Q (x' - p3) = x'ᵀ Q x' - 2 p3ᵀ Q x' + p3ᵀ Q p3`
  have hdecomp : ∀ s, (x' s - p3 s) ⬝ᵥ Q *ᵥ (x' s - p3 s)
      = (x' s ⬝ᵥ Q *ᵥ x' s) - 2 * (p3 s ⬝ᵥ Q *ᵥ x' s) + (p3 s ⬝ᵥ Q *ᵥ p3 s) := by
    intro s
    rw [mulVec_sub, dotProduct_sub, sub_dotProduct, sub_dotProduct,
      dot_mulVec_swap hQ.rsymm (p3 s) (x' s)]
    ring
  have hcross_pt : ∀ s, p3 s ⬝ᵥ Q *ᵥ x' s
      = ℓ⁻¹ * ((x' s ⬝ᵥ (Q *ᵥ ζ0)) + 3 * (legL1 (legU a b s) * (x' s ⬝ᵥ (Q *ᵥ ζ1)))
          + 5 * (legL2 (legU a b s) * (x' s ⬝ᵥ (Q *ᵥ ζ2)))
          + 7 * (legL3 (legU a b s) * (x' s ⬝ᵥ (Q *ᵥ ζ3)))) := by
    intro s
    simp only [p3, smul_dotProduct, add_dotProduct, smul_eq_mul]
    rw [dot_mulVec_swap hQ.rsymm ζ0 (x' s), dot_mulVec_swap hQ.rsymm ζ1 (x' s),
      dot_mulVec_swap hQ.rsymm ζ2 (x' s), dot_mulVec_swap hQ.rsymm ζ3 (x' s)]
    ring
  have hcross_int : ∫ s in a..b, p3 s ⬝ᵥ Q *ᵥ x' s = ℓ⁻¹ * S_quad := by
    rw [funext hcross_pt, intervalIntegral.integral_const_mul]
    congr 1
    have ia : IntervalIntegrable (fun s => x' s ⬝ᵥ Q *ᵥ ζ0) volume a b :=
      (by fun_prop : Continuous _).intervalIntegrable a b
    have ib : IntervalIntegrable (fun s => 3 * (legL1 (legU a b s) * (x' s ⬝ᵥ Q *ᵥ ζ1))) volume a b := by
      unfold legL1 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
    have ic : IntervalIntegrable (fun s => 5 * (legL2 (legU a b s) * (x' s ⬝ᵥ Q *ᵥ ζ2))) volume a b := by
      unfold legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
    have id' : IntervalIntegrable (fun s => 7 * (legL3 (legU a b s) * (x' s ⬝ᵥ Q *ᵥ ζ3))) volume a b := by
      unfold legL3 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
    rw [intervalIntegral.integral_add ((ia.add ib).add ic) id',
      intervalIntegral.integral_add (ia.add ib) ic,
      intervalIntegral.integral_add ia ib,
      intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul,
      intervalIntegral.integral_const_mul,
      hint0 (Q *ᵥ ζ0), hint1 (Q *ᵥ ζ1), hint2 (Q *ᵥ ζ2), hint3 (Q *ᵥ ζ3)]
  -- Expand `p3(s)ᵀ Q p3(s)` as a degree-6 polynomial in `legU a b s` and apply `horth`!
  set q01 := ζ0 ⬝ᵥ Q *ᵥ ζ1
  set q02 := ζ0 ⬝ᵥ Q *ᵥ ζ2
  set q03 := ζ0 ⬝ᵥ Q *ᵥ ζ3
  set q12 := ζ1 ⬝ᵥ Q *ᵥ ζ2
  set q13 := ζ1 ⬝ᵥ Q *ᵥ ζ3
  set q23 := ζ2 ⬝ᵥ Q *ᵥ ζ3
  have hp3_poly : ∀ s, p3 s ⬝ᵥ Q *ᵥ p3 s
      = ℓ⁻¹ ^ 2 * (
          (q00 - 5 * q02 + (25 / 4) * q22)
          + (6 * q01 - 21 * q03 - 15 * q12 + (105 / 2) * q23) * legU a b s
          + (9 * q11 + 15 * q02 - (75 / 2) * q22 - 63 * q13 + (441 / 4) * q33) * (legU a b s) ^ 2
          + (35 * q03 + 45 * q12 - 245 * q23) * (legU a b s) ^ 3
          + ((225 / 4) * q22 + 105 * q13 - (735 / 2) * q33) * (legU a b s) ^ 4
          + ((525 / 2) * q23) * (legU a b s) ^ 5
          + ((1225 / 4) * q33) * (legU a b s) ^ 6) := by
    intro s
    simp only [p3, legL1, legL2, legL3, mulVec_smul, mulVec_add, smul_dotProduct,
      dotProduct_smul, add_dotProduct, dotProduct_add, smul_eq_mul]
    rw [dot_mulVec_swap hQ.rsymm ζ1 ζ0, dot_mulVec_swap hQ.rsymm ζ2 ζ0,
      dot_mulVec_swap hQ.rsymm ζ3 ζ0, dot_mulVec_swap hQ.rsymm ζ2 ζ1,
      dot_mulVec_swap hQ.rsymm ζ3 ζ1, dot_mulVec_swap hQ.rsymm ζ3 ζ2]
    simp only [q00, q11, q22, q33, q01, q02, q03, q12, q13, q23]
    ring
  have hp3_int : ∫ s in a..b, p3 s ⬝ᵥ Q *ᵥ p3 s = ℓ⁻¹ * S_quad := by
    rw [funext hp3_poly, intervalIntegral.integral_const_mul, horth]
    simp only [S_quad]
    field_simp
    ring
  have i_x' : IntervalIntegrable (fun s => x' s ⬝ᵥ Q *ᵥ x' s) volume a b :=
    (by fun_prop : Continuous _).intervalIntegrable a b
  have i_cr : IntervalIntegrable (fun s => 2 * (p3 s ⬝ᵥ Q *ᵥ x' s)) volume a b := by
    unfold p3 legL1 legL2 legL3 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  have i_p3 : IntervalIntegrable (fun s => p3 s ⬝ᵥ Q *ᵥ p3 s) volume a b := by
    unfold p3 legL1 legL2 legL3 legU; exact (by fun_prop : Continuous _).intervalIntegrable a b
  rw [funext hdecomp, intervalIntegral.integral_add (i_x'.sub i_cr) i_p3,
    intervalIntegral.integral_sub i_x' i_cr, intervalIntegral.integral_const_mul,
    hcross_int, hp3_int] at hnonneg
  have hkey : ℓ⁻¹ * S_quad ≤ ∫ s in a..b, x' s ⬝ᵥ Q *ᵥ x' s := by linarith
  have hmul := mul_le_mul_of_nonneg_left hkey hℓ0.le
  rw [show ℓ * (ℓ⁻¹ * S_quad) = S_quad by field_simp] at hmul
  linarith

/-- Lower-order Bessel–Legendre specializations `p = 2, 1, 0` follow immediately from `p = 3`
since `Q ≽ 0` makes every tail term `(2r + 1) ζ_rᵀ Q ζ_r ≥ 0`. -/
theorem lemma2_bessel_legendre_p2 {Q : Matrix n n ℝ} (hQ : Q.PosSemidef)
    {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    {a b : ℝ} (hab : a < b) :
    -((b - a) * ∫ s in a..b, x' s ⬝ᵥ Q *ᵥ x' s)
      ≤ -(blZeta0 x a b ⬝ᵥ Q *ᵥ blZeta0 x a b
          + 3 * (blZeta1 x a b ⬝ᵥ Q *ᵥ blZeta1 x a b)
          + 5 * (blZeta2 x a b ⬝ᵥ Q *ᵥ blZeta2 x a b)) := by
  have h3 := lemma2_bessel_legendre_p3 hQ hx hx' hab
  have ht : 0 ≤ 7 * (blZeta3 x a b ⬝ᵥ Q *ᵥ blZeta3 x a b) :=
    mul_nonneg (by norm_num) (hQ.rnonneg _)
  linarith

theorem lemma2_bessel_legendre_p1 {Q : Matrix n n ℝ} (hQ : Q.PosSemidef)
    {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    {a b : ℝ} (hab : a < b) :
    -((b - a) * ∫ s in a..b, x' s ⬝ᵥ Q *ᵥ x' s)
      ≤ -(blZeta0 x a b ⬝ᵥ Q *ᵥ blZeta0 x a b
          + 3 * (blZeta1 x a b ⬝ᵥ Q *ᵥ blZeta1 x a b)) := by
  have h2 := lemma2_bessel_legendre_p2 hQ hx hx' hab
  have ht : 0 ≤ 5 * (blZeta2 x a b ⬝ᵥ Q *ᵥ blZeta2 x a b) :=
    mul_nonneg (by norm_num) (hQ.rnonneg _)
  linarith

theorem lemma2_bessel_legendre_p0 {Q : Matrix n n ℝ} (hQ : Q.PosSemidef)
    {x x' : ℝ → n → ℝ} (hx : ∀ s, HasDerivAt x (x' s) s) (hx' : Continuous x')
    {a b : ℝ} (hab : a < b) :
    -((b - a) * ∫ s in a..b, x' s ⬝ᵥ Q *ᵥ x' s)
      ≤ -(blZeta0 x a b ⬝ᵥ Q *ᵥ blZeta0 x a b) := by
  have h1 := lemma2_bessel_legendre_p1 hQ hx hx' hab
  have ht : 0 ≤ 3 * (blZeta1 x a b ⬝ᵥ Q *ᵥ blZeta1 x a b) :=
    mul_nonneg (by norm_num) (hQ.rnonneg _)
  linarith

end BesselLegendre

/-! ## 2. Exact Leibniz Shifted-Legendre Derivative Laws (`Eqs. (8a)–(8e)` & `Eq. (18)`, Appendix A.6) -/

section LeibnizLegendre

variable {n : Type*} [Fintype n]

/-- Moving-limits Leibniz rule `d/dt ∫_{l(t)}^{r(t)} g(s) ds = r'(t) g(r(t)) - l'(t) g(l(t))`. -/
theorem hasDerivAt_integral_two_moving {g : ℝ → ℝ} (hg : Continuous g)
    {l r : ℝ → ℝ} {l' r' t : ℝ} (hl : HasDerivAt l l' t) (hr : HasDerivAt r r' t) :
    HasDerivAt (fun t => ∫ s in l t..r t, g s) (r' * g (r t) - l' * g (l t)) t := by
  have hG : ∀ u, HasDerivAt (fun u => ∫ s in (0 : ℝ)..u, g s) (g u) u :=
    fun u => (hg.integral_hasStrictDerivAt 0 u).hasDerivAt
  have h := ((hG (r t)).comp t hr).sub ((hG (l t)).comp t hl)
  have heq : (fun t => ∫ s in l t..r t, g s)
      = fun t => (∫ s in (0 : ℝ)..r t, g s) - ∫ s in (0 : ℝ)..l t, g s := by
    funext t'
    rw [integral_interval_sub_left (hg.intervalIntegrable _ _) (hg.intervalIntegrable _ _)]
  rw [heq]
  exact h.congr_deriv (by ring)

/-- Scaled split-interval moments `α(t) ω_{1,r}(t)` and `(1 - α(t)) ω_{2,r}(t)` (`h(t) = α(t) h̄`). -/
noncomputable def scaledOm1 (r : Fin 3) (hbar : ℝ) (x : ℝ → n → ℝ) (h : ℝ → ℝ) (t : ℝ) : n → ℝ :=
  match r with
  | 0 => hbar⁻¹ • vint x (t - h t) t
  | 1 => hbar⁻¹ • vint (fun s => ((2 * (s - t) / h t + 1) : ℝ) • x s) (t - h t) t
  | 2 => hbar⁻¹ • vint (fun s => (((3 * (2 * (s - t) / h t + 1) ^ 2 - 1) / 2) : ℝ) • x s) (t - h t) t

noncomputable def scaledOm2 (r : Fin 3) (hbar : ℝ) (x : ℝ → n → ℝ) (h : ℝ → ℝ) (t : ℝ) : n → ℝ :=
  match r with
  | 0 => hbar⁻¹ • vint x (t - hbar) (t - h t)
  | 1 => hbar⁻¹ • vint (fun s => ((2 * (s - t + hbar) / (hbar - h t) - 1) : ℝ) • x s)
            (t - hbar) (t - h t)
  | 2 => hbar⁻¹ • vint (fun s =>
            (((3 * (2 * (s - t + hbar) / (hbar - h t) - 1) ^ 2 - 1) / 2) : ℝ) • x s)
            (t - hbar) (t - h t)

/-- Unscaled moments `ω_{1,r}(t) = (h(t)/h̄)⁻¹ scaledOm1` and `ω_{2,r}(t) = ((h̄ - h(t))/h̄)⁻¹ scaledOm2`. -/
noncomputable def unscaledOm1 (r : Fin 3) (hbar : ℝ) (x : ℝ → n → ℝ) (h : ℝ → ℝ) (t : ℝ) : n → ℝ :=
  (hbar / h t) • scaledOm1 r hbar x h t

noncomputable def unscaledOm2 (r : Fin 3) (hbar : ℝ) (x : ℝ → n → ℝ) (h : ℝ → ℝ) (t : ℝ) : n → ℝ :=
  (hbar / (hbar - h t)) • scaledOm2 r hbar x h t

/-- **Eq. (8a) Left (`d_{1,0}(ḣ)`):**
`d/dt [α(t) ω_{1,0}(t)] = h̄⁻¹ (x(t) - (1 - ḣ) x(t - h(t)))`. -/
theorem leibniz_d1_0 {x : ℝ → n → ℝ} (hx : Continuous x) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hh : HasDerivAt h hd t) :
    HasDerivAt (scaledOm1 0 hbar x h)
      (hbar⁻¹ • (x t - (1 - hd) • x (t - h t))) t := by
  refine hasDerivAt_pi.2 fun i => ?_
  simp only [scaledOm1, vint, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  have hd_int := hasDerivAt_integral_two_moving ((continuous_apply i).comp hx)
    ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  exact (hd_int.const_mul hbar⁻¹).congr_deriv (by simp [id])

/-- **Eq. (8a) Right (`d_{2,0}(ḣ)`):**
`d/dt [(1 - α(t)) ω_{2,0}(t)] = h̄⁻¹ ((1 - ḣ) x(t - h(t)) - x(t - h̄))`. -/
theorem leibniz_d2_0 {x : ℝ → n → ℝ} (hx : Continuous x) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hh : HasDerivAt h hd t) :
    HasDerivAt (scaledOm2 0 hbar x h)
      (hbar⁻¹ • ((1 - hd) • x (t - h t) - x (t - hbar))) t := by
  refine hasDerivAt_pi.2 fun i => ?_
  simp only [scaledOm2, vint, Pi.smul_apply, Pi.sub_apply, smul_eq_mul]
  have hd_int := hasDerivAt_integral_two_moving ((continuous_apply i).comp hx)
    ((hasDerivAt_id t).sub_const hbar) ((hasDerivAt_id t).sub hh)
  exact (hd_int.const_mul hbar⁻¹).congr_deriv (by simp [id])

/-- **Eq. (8b) (`d_{1,1}(ḣ)`):** for `h(t) > 0`,
`d/dt [α(t) ω_{1,1}(t)] = h̄⁻¹ (x(t) + (1 - ḣ) x(t - h(t)) - (2 - ḣ) ω_{1,0}(t) - ḣ ω_{1,1}(t))`. -/
theorem leibniz_d1_1 {x : ℝ → n → ℝ} (hx : Continuous x) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hhbar : hbar ≠ 0) (hh : HasDerivAt h hd t) (hpos : 0 < h t)
    (hpos_nbhd : ∀ᶠ τ in nhds t, h τ ≠ 0) :
    HasDerivAt (scaledOm1 1 hbar x h)
      (hbar⁻¹ • (x t + (1 - hd) • x (t - h t)
        - (2 - hd) • unscaledOm1 0 hbar x h t
        - hd • unscaledOm1 1 hbar x h t)) t := by
  have hht_ne : h t ≠ 0 := hpos.ne'
  refine hasDerivAt_pi.2 fun i => ?_
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  have hsf : Continuous fun s => s * fi s := continuous_id.mul hfi
  set I0 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, fi s
  set I1 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, s * fi s
  have hI0 : HasDerivAt I0 (fi t - (1 - hd) * fi (t - h t)) t := by
    simpa [I0, id] using hasDerivAt_integral_two_moving hfi ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  have hI1 : HasDerivAt I1 (t * fi t - (1 - hd) * ((t - h t) * fi (t - h t))) t := by
    simpa [I1, id] using hasDerivAt_integral_two_moving hsf ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  set F : ℝ → ℝ := fun τ => hbar⁻¹ * ((2 / h τ) * I1 τ + (1 - 2 * τ / h τ) * I0 τ)
  have hloc : F =ᶠ[nhds t] fun τ => scaledOm1 1 hbar x h τ i := by
    filter_upwards [hpos_nbhd] with τ hτ
    simp only [F, scaledOm1, vint, Pi.smul_apply, smul_eq_mul, I0, I1, fi]
    have ia : IntervalIntegrable (fun s => (2 / h τ) * (s * x s i)) volume (τ - h τ) τ :=
      (continuous_const.mul hsf).intervalIntegrable _ _
    have ib : IntervalIntegrable (fun s => (1 - 2 * τ / h τ) * x s i) volume (τ - h τ) τ :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_add ia ib]
    congr 1; apply intervalIntegral.integral_congr; intro s _
    field_simp; ring
  have hd_inv : HasDerivAt (fun τ => 2 / h τ) (-(2 * hd) / (h t) ^ 2) t := by
    have := (hh.inv hht_ne).const_mul 2
    exact this.congr_deriv (by field_simp)
  have hd_lin : HasDerivAt (fun τ => 1 - 2 * τ / h τ)
      (-((2 * h t - 2 * t * hd) / (h t) ^ 2)) t := by
    have hq := (((hasDerivAt_id t).const_mul 2).div hh hht_ne)
    have := (hasDerivAt_const t (1 : ℝ)).sub hq
    exact this.congr_deriv (by simp [id])
  have hF_deriv := ((hd_inv.mul hI1).add (hd_lin.mul hI0)).const_mul hbar⁻¹
  have h_om0 : unscaledOm1 0 hbar x h t i = (h t)⁻¹ * I0 t := by
    simp only [unscaledOm1, scaledOm1, vint, Pi.smul_apply, smul_eq_mul, I0, fi]
    field_simp
  have h_om1 : unscaledOm1 1 hbar x h t i = (2 / h t) * ((h t)⁻¹ * I1 t) + (1 - 2 * t / h t) * ((h t)⁻¹ * I0 t) := by
    have hFt := hloc.self_of_nhds
    simp only [unscaledOm1, Pi.smul_apply, smul_eq_mul, ← hFt, F]
    field_simp
  refine (hF_deriv.congr_of_eventuallyEq hloc.symm).congr_deriv ?_
  simp only [Pi.smul_apply, Pi.sub_apply, Pi.add_apply, smul_eq_mul, h_om0, h_om1, fi]
  field_simp
  ring

/-- **Eq. (8c) (`d_{2,1}(ḣ)`):** for `h̄ - h(t) > 0`,
`d/dt [(1 - α(t)) ω_{2,1}(t)] = h̄⁻¹ ((1 - ḣ) x(t - h(t)) + x(t - h̄) - (2 - ḣ) ω_{2,0}(t) + ḣ ω_{2,1}(t))`
(verifying the `+ḣ ω_{2,1}` sign!). -/
theorem leibniz_d2_1 {x : ℝ → n → ℝ} (hx : Continuous x) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hhbar : hbar ≠ 0) (hh : HasDerivAt h hd t) (hrem_pos : 0 < hbar - h t)
    (hrem_nbhd : ∀ᶠ τ in nhds t, hbar - h τ ≠ 0) :
    HasDerivAt (scaledOm2 1 hbar x h)
      (hbar⁻¹ • ((1 - hd) • x (t - h t) + x (t - hbar)
        - (2 - hd) • unscaledOm2 0 hbar x h t
        + hd • unscaledOm2 1 hbar x h t)) t := by
  set rem : ℝ → ℝ := fun τ => hbar - h τ
  have hrem_ne : rem t ≠ 0 := hrem_pos.ne'
  have hrem_d : HasDerivAt rem (-hd) t := by
    exact hh.const_sub hbar
  refine hasDerivAt_pi.2 fun i => ?_
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  have hsf : Continuous fun s => s * fi s := continuous_id.mul hfi
  set J0 : ℝ → ℝ := fun τ => ∫ s in (τ - hbar)..(τ - h τ), fi s
  set J1 : ℝ → ℝ := fun τ => ∫ s in (τ - hbar)..(τ - h τ), s * fi s
  have hJ0 : HasDerivAt J0 ((1 - hd) * fi (t - h t) - fi (t - hbar)) t := by
    have := hasDerivAt_integral_two_moving hfi ((hasDerivAt_id t).sub_const hbar)
      ((hasDerivAt_id t).sub hh)
    exact this.congr_deriv (by simp [id])
  have hJ1 : HasDerivAt J1 ((1 - hd) * ((t - h t) * fi (t - h t)) - (t - hbar) * fi (t - hbar)) t := by
    have := hasDerivAt_integral_two_moving hsf ((hasDerivAt_id t).sub_const hbar)
      ((hasDerivAt_id t).sub hh)
    exact this.congr_deriv (by simp [id])
  set F : ℝ → ℝ := fun τ => hbar⁻¹ * ((2 / rem τ) * J1 τ + (2 * (hbar - τ) / rem τ - 1) * J0 τ)
  have hloc : F =ᶠ[nhds t] fun τ => scaledOm2 1 hbar x h τ i := by
    filter_upwards [hrem_nbhd] with τ hτ
    simp only [F, scaledOm2, vint, Pi.smul_apply, smul_eq_mul, J0, J1, fi, rem]
    have ia : IntervalIntegrable (fun s => (2 / (hbar - h τ)) * (s * x s i)) volume (τ - hbar) (τ - h τ) :=
      (continuous_const.mul hsf).intervalIntegrable _ _
    have ib : IntervalIntegrable (fun s => (2 * (hbar - τ) / (hbar - h τ) - 1) * x s i)
        volume (τ - hbar) (τ - h τ) :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_add ia ib]
    congr 1; apply intervalIntegral.integral_congr; intro s _
    field_simp; ring
  have hd_inv : HasDerivAt (fun τ => 2 / rem τ) ((2 * hd) / (rem t) ^ 2) t := by
    have := (hrem_d.inv hrem_ne).const_mul 2
    exact this.congr_deriv (by field_simp)
  have hd_lin : HasDerivAt (fun τ => 2 * (hbar - τ) / rem τ - 1)
      ((-2 * rem t + 2 * (hbar - t) * hd) / (rem t) ^ 2) t := by
    have hnum : HasDerivAt (fun τ => 2 * (hbar - τ)) (-2) t := by
      have := ((hasDerivAt_id t).const_sub hbar).const_mul 2
      exact this.congr_deriv (by ring)
    have := (hnum.div hrem_d hrem_ne).sub_const 1
    exact this.congr_deriv (by field_simp; ring)
  have hF_deriv := ((hd_inv.mul hJ1).add (hd_lin.mul hJ0)).const_mul hbar⁻¹
  have h_om0 : unscaledOm2 0 hbar x h t i = (rem t)⁻¹ * J0 t := by
    simp only [unscaledOm2, scaledOm2, vint, Pi.smul_apply, smul_eq_mul, J0, fi, rem]
    field_simp
  have h_om1 : unscaledOm2 1 hbar x h t i
      = (2 / rem t) * ((rem t)⁻¹ * J1 t) + (2 * (hbar - t) / rem t - 1) * ((rem t)⁻¹ * J0 t) := by
    have hFt := hloc.self_of_nhds
    simp only [unscaledOm2, Pi.smul_apply, smul_eq_mul, ← hFt, F, rem]
    field_simp
  refine (hF_deriv.congr_of_eventuallyEq hloc.symm).congr_deriv ?_
  simp only [Pi.smul_apply, Pi.sub_apply, Pi.add_apply, smul_eq_mul, h_om0, h_om1, fi, rem]
  field_simp
  ring

/-- **Eq. (8d) (`d_{1,2}(ḣ)` at `p = 3`):** for `h(t) > 0`,
`d/dt [α(t) ω_{1,2}(t)] = h̄⁻¹ (x(t) - (1 - ḣ) x(t - h(t)) - ḣ ω_{1,0}(t) - (6 - 3ḣ) ω_{1,1}(t) - 2ḣ ω_{1,2}(t))`. -/
theorem leibniz_d1_2 {x : ℝ → n → ℝ} (hx : Continuous x) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hhbar : hbar ≠ 0) (hh : HasDerivAt h hd t) (hpos : 0 < h t)
    (hpos_nbhd : ∀ᶠ τ in nhds t, h τ ≠ 0) :
    HasDerivAt (scaledOm1 2 hbar x h)
      (hbar⁻¹ • (x t - (1 - hd) • x (t - h t)
        - hd • unscaledOm1 0 hbar x h t
        - (6 - 3 * hd) • unscaledOm1 1 hbar x h t
        - (2 * hd) • unscaledOm1 2 hbar x h t)) t := by
  have hht_ne : h t ≠ 0 := hpos.ne'
  refine hasDerivAt_pi.2 fun i => ?_
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  have hsf : Continuous fun s => s * fi s := continuous_id.mul hfi
  have hs2f : Continuous fun s => s ^ 2 * fi s := (continuous_id.pow 2).mul hfi
  set I0 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, fi s
  set I1 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, s * fi s
  set I2 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, s ^ 2 * fi s
  have hI0 : HasDerivAt I0 (fi t - (1 - hd) * fi (t - h t)) t := by
    simpa [I0, id] using hasDerivAt_integral_two_moving hfi ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  have hI1 : HasDerivAt I1 (t * fi t - (1 - hd) * ((t - h t) * fi (t - h t))) t := by
    simpa [I1, id] using hasDerivAt_integral_two_moving hsf ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  have hI2 : HasDerivAt I2 (t ^ 2 * fi t - (1 - hd) * ((t - h t) ^ 2 * fi (t - h t))) t := by
    simpa [I2, id] using hasDerivAt_integral_two_moving hs2f ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  set c2 : ℝ → ℝ := fun τ => 6 / (h τ) ^ 2
  set c1 : ℝ → ℝ := fun τ => (6 * h τ - 12 * τ) / (h τ) ^ 2
  set c0 : ℝ → ℝ := fun τ => (6 * τ ^ 2 - 6 * τ * h τ + (h τ) ^ 2) / (h τ) ^ 2
  set F : ℝ → ℝ := fun τ => hbar⁻¹ * (c2 τ * I2 τ + c1 τ * I1 τ + c0 τ * I0 τ)
  have hloc : F =ᶠ[nhds t] fun τ => scaledOm1 2 hbar x h τ i := by
    filter_upwards [hpos_nbhd] with τ hτ
    simp only [F, c2, c1, c0, scaledOm1, vint, Pi.smul_apply, smul_eq_mul, I0, I1, I2, fi]
    have i_2 : IntervalIntegrable (fun s => c2 τ * (s ^ 2 * x s i)) volume (τ - h τ) τ :=
      (continuous_const.mul hs2f).intervalIntegrable _ _
    have i_1 : IntervalIntegrable (fun s => c1 τ * (s * x s i)) volume (τ - h τ) τ :=
      (continuous_const.mul hsf).intervalIntegrable _ _
    have i_0 : IntervalIntegrable (fun s => c0 τ * x s i) volume (τ - h τ) τ :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add i_2 i_1,
      ← intervalIntegral.integral_add (i_2.add i_1) i_0]
    congr 1; apply intervalIntegral.integral_congr; intro s _
    simp only [c2, c1, c0]; field_simp; ring
  have hh2_ne : (h t) ^ 2 ≠ 0 := pow_ne_zero 2 hht_ne
  have hh2_d : HasDerivAt (fun τ => (h τ) ^ 2) (2 * h t * hd) t := by
    have := hh.mul hh
    convert this using 1
    · funext τ; simp [Pi.mul_apply]; ring
    · ring
  have hc2 : HasDerivAt c2 (-(12 * hd) / (h t) ^ 3) t := by
    have := (hh2_d.inv hh2_ne).const_mul 6
    exact this.congr_deriv (by field_simp; ring)
  have hc1 : HasDerivAt c1
      (((6 * hd - 12) * (h t) ^ 2 - (6 * h t - 12 * t) * (2 * h t * hd)) / (h t) ^ 4) t := by
    have hn : HasDerivAt (fun τ => 6 * h τ - 12 * τ) (6 * hd - 12) t := by
      have := (hh.const_mul 6).sub ((hasDerivAt_id t).const_mul 12)
      exact this.congr_deriv (by simp [id])
    exact (hn.div hh2_d hh2_ne).congr_deriv (by field_simp)
  have hc0 : HasDerivAt c0
      (((12 * t - 6 * h t - 6 * t * hd + 2 * h t * hd) * (h t) ^ 2
        - (6 * t ^ 2 - 6 * t * h t + (h t) ^ 2) * (2 * h t * hd)) / (h t) ^ 4) t := by
    have hn : HasDerivAt (fun τ => 6 * τ ^ 2 - 6 * τ * h τ + (h τ) ^ 2)
        (12 * t - 6 * h t - 6 * t * hd + 2 * h t * hd) t := by
      have p1 := ((hasDerivAt_id t).pow 2).const_mul 6
      have p2 := ((hasDerivAt_id t).const_mul 6).mul hh
      have := (p1.sub p2).add hh2_d
      exact this.congr_deriv (by simp [id]; ring)
    exact (hn.div hh2_d hh2_ne).congr_deriv (by field_simp)
  have hF_deriv := (((hc2.mul hI2).add (hc1.mul hI1)).add (hc0.mul hI0)).const_mul hbar⁻¹
  have h_om0 : unscaledOm1 0 hbar x h t i = (h t)⁻¹ * I0 t := by
    simp only [unscaledOm1, scaledOm1, vint, Pi.smul_apply, smul_eq_mul, I0, fi]
    field_simp
  have h_om1 : unscaledOm1 1 hbar x h t i
      = (h t)⁻¹ * ((2 / h t) * I1 t + (1 - 2 * t / h t) * I0 t) := by
    simp only [unscaledOm1, scaledOm1, vint, Pi.smul_apply, smul_eq_mul, I0, I1, fi]
    have ia : IntervalIntegrable (fun s => (2 / h t) * (s * x s i)) volume (t - h t) t :=
      (continuous_const.mul hsf).intervalIntegrable _ _
    have ib : IntervalIntegrable (fun s => (1 - 2 * t / h t) * x s i) volume (t - h t) t :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    have heq : (∫ s in (t - h t)..t, (2 * (s - t) / h t + 1) * x s i)
        = (2 / h t) * (∫ s in (t - h t)..t, s * x s i)
          + (1 - 2 * t / h t) * ∫ s in (t - h t)..t, x s i := by
      rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
        ← intervalIntegral.integral_add ia ib]
      apply intervalIntegral.integral_congr; intro s _; field_simp; ring
    rw [heq]; field_simp
  have h_om2 : unscaledOm1 2 hbar x h t i
      = (h t)⁻¹ * (c2 t * I2 t + c1 t * I1 t + c0 t * I0 t) := by
    have hFt := hloc.self_of_nhds
    simp only [unscaledOm1, Pi.smul_apply, smul_eq_mul, ← hFt, F]
    field_simp
  refine (hF_deriv.congr_of_eventuallyEq hloc.symm).congr_deriv ?_
  simp only [Pi.smul_apply, Pi.sub_apply, smul_eq_mul, h_om0, h_om1, h_om2, c2, c1, c0, fi]
  field_simp
  ring

/-- **Eq. (8e) (`d_{2,2}(ḣ)` at `p = 3`):** for `h̄ - h(t) > 0`,
`d/dt [(1 - α(t)) ω_{2,2}(t)] = h̄⁻¹ ((1 - ḣ) x(t - h(t)) - x(t - h̄) + ḣ ω_{2,0}(t) - (6 - 3ḣ) ω_{2,1}(t) + 2ḣ ω_{2,2}(t))`
(verifying the `+ḣ ω_{2,0}`, `-(6 - 3ḣ) ω_{2,1}`, and `+2ḣ ω_{2,2}` signs!). -/
theorem leibniz_d2_2 {x : ℝ → n → ℝ} (hx : Continuous x) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hhbar : hbar ≠ 0) (hh : HasDerivAt h hd t) (hrem_pos : 0 < hbar - h t)
    (hrem_nbhd : ∀ᶠ τ in nhds t, hbar - h τ ≠ 0) :
    HasDerivAt (scaledOm2 2 hbar x h)
      (hbar⁻¹ • ((1 - hd) • x (t - h t) - x (t - hbar)
        + hd • unscaledOm2 0 hbar x h t
        - (6 - 3 * hd) • unscaledOm2 1 hbar x h t
        + (2 * hd) • unscaledOm2 2 hbar x h t)) t := by
  set rem : ℝ → ℝ := fun τ => hbar - h τ
  have hrem_ne : rem t ≠ 0 := hrem_pos.ne'
  have hrem_d : HasDerivAt rem (-hd) t := by
    exact hh.const_sub hbar
  refine hasDerivAt_pi.2 fun i => ?_
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  have hsf : Continuous fun s => s * fi s := continuous_id.mul hfi
  have hs2f : Continuous fun s => s ^ 2 * fi s := (continuous_id.pow 2).mul hfi
  set J0 : ℝ → ℝ := fun τ => ∫ s in (τ - hbar)..(τ - h τ), fi s
  set J1 : ℝ → ℝ := fun τ => ∫ s in (τ - hbar)..(τ - h τ), s * fi s
  set J2 : ℝ → ℝ := fun τ => ∫ s in (τ - hbar)..(τ - h τ), s ^ 2 * fi s
  have hJ0 : HasDerivAt J0 ((1 - hd) * fi (t - h t) - fi (t - hbar)) t := by
    have := hasDerivAt_integral_two_moving hfi ((hasDerivAt_id t).sub_const hbar)
      ((hasDerivAt_id t).sub hh)
    exact this.congr_deriv (by simp [id])
  have hJ1 : HasDerivAt J1 ((1 - hd) * ((t - h t) * fi (t - h t)) - (t - hbar) * fi (t - hbar)) t := by
    have := hasDerivAt_integral_two_moving hsf ((hasDerivAt_id t).sub_const hbar)
      ((hasDerivAt_id t).sub hh)
    exact this.congr_deriv (by simp [id])
  have hJ2 : HasDerivAt J2
      ((1 - hd) * ((t - h t) ^ 2 * fi (t - h t)) - (t - hbar) ^ 2 * fi (t - hbar)) t := by
    have := hasDerivAt_integral_two_moving hs2f ((hasDerivAt_id t).sub_const hbar)
      ((hasDerivAt_id t).sub hh)
    exact this.congr_deriv (by simp [id])
  set a0 : ℝ → ℝ := fun τ => τ - hbar
  set c2 : ℝ → ℝ := fun τ => 6 / (rem τ) ^ 2
  set c1 : ℝ → ℝ := fun τ => (-12 * a0 τ - 6 * rem τ) / (rem τ) ^ 2
  set c0 : ℝ → ℝ := fun τ => (6 * (a0 τ) ^ 2 + 6 * a0 τ * rem τ + (rem τ) ^ 2) / (rem τ) ^ 2
  set F : ℝ → ℝ := fun τ => hbar⁻¹ * (c2 τ * J2 τ + c1 τ * J1 τ + c0 τ * J0 τ)
  have hloc : F =ᶠ[nhds t] fun τ => scaledOm2 2 hbar x h τ i := by
    filter_upwards [hrem_nbhd] with τ hτ
    simp only [F, c2, c1, c0, a0, scaledOm2, vint, Pi.smul_apply, smul_eq_mul, J0, J1, J2, fi, rem]
    have i_2 : IntervalIntegrable (fun s => c2 τ * (s ^ 2 * x s i)) volume (τ - hbar) (τ - h τ) :=
      (continuous_const.mul hs2f).intervalIntegrable _ _
    have i_1 : IntervalIntegrable (fun s => c1 τ * (s * x s i)) volume (τ - hbar) (τ - h τ) :=
      (continuous_const.mul hsf).intervalIntegrable _ _
    have i_0 : IntervalIntegrable (fun s => c0 τ * x s i) volume (τ - hbar) (τ - h τ) :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add i_2 i_1,
      ← intervalIntegral.integral_add (i_2.add i_1) i_0]
    congr 1; apply intervalIntegral.integral_congr; intro s _
    simp only [c2, c1, c0, a0, rem]; field_simp; ring
  have hrem2_ne : (rem t) ^ 2 ≠ 0 := pow_ne_zero 2 hrem_ne
  have hrem2_d : HasDerivAt (fun τ => (rem τ) ^ 2) (-2 * rem t * hd) t := by
    have := hrem_d.mul hrem_d
    convert this using 1
    · funext τ; simp [Pi.mul_apply]; ring
    · ring
  have ha0_d : HasDerivAt a0 1 t := by
    simpa [a0] using (hasDerivAt_id t).sub_const hbar
  have hc2 : HasDerivAt c2 ((12 * hd) / (rem t) ^ 3) t := by
    have := (hrem2_d.inv hrem2_ne).const_mul 6
    exact this.congr_deriv (by field_simp; ring)
  have hc1 : HasDerivAt c1
      (((-12 + 6 * hd) * (rem t) ^ 2 - (-12 * a0 t - 6 * rem t) * (-2 * rem t * hd))
        / (rem t) ^ 4) t := by
    have hn : HasDerivAt (fun τ => -12 * a0 τ - 6 * rem τ) (-12 + 6 * hd) t := by
      have := (ha0_d.const_mul (-12)).sub (hrem_d.const_mul 6)
      exact this.congr_deriv (by ring)
    exact (hn.div hrem2_d hrem2_ne).congr_deriv (by field_simp)
  have hc0 : HasDerivAt c0
      (((12 * a0 t + 6 * rem t - 6 * a0 t * hd - 2 * rem t * hd) * (rem t) ^ 2
        - (6 * (a0 t) ^ 2 + 6 * a0 t * rem t + (rem t) ^ 2) * (-2 * rem t * hd))
        / (rem t) ^ 4) t := by
    have hn : HasDerivAt (fun τ => 6 * (a0 τ) ^ 2 + 6 * a0 τ * rem τ + (rem τ) ^ 2)
        (12 * a0 t + 6 * rem t - 6 * a0 t * hd - 2 * rem t * hd) t := by
      have p1 : HasDerivAt (fun τ => 6 * (a0 τ) ^ 2) (12 * a0 t) t := by
        have := (ha0_d.mul ha0_d).const_mul 6
        convert this using 1
        · funext τ; simp [Pi.mul_apply]; ring
        · ring
      have p2 := (ha0_d.const_mul 6).mul hrem_d
      have := (p1.add p2).add hrem2_d
      exact this.congr_deriv (by ring)
    exact (hn.div hrem2_d hrem2_ne).congr_deriv (by field_simp)
  have hF_deriv := (((hc2.mul hJ2).add (hc1.mul hJ1)).add (hc0.mul hJ0)).const_mul hbar⁻¹
  have h_om0 : unscaledOm2 0 hbar x h t i = (rem t)⁻¹ * J0 t := by
    simp only [unscaledOm2, scaledOm2, vint, Pi.smul_apply, smul_eq_mul, J0, fi, rem]
    field_simp
  have h_om1 : unscaledOm2 1 hbar x h t i
      = (rem t)⁻¹ * ((2 / rem t) * J1 t + (-2 * a0 t / rem t - 1) * J0 t) := by
    simp only [unscaledOm2, scaledOm2, vint, Pi.smul_apply, smul_eq_mul, J0, J1, fi, rem, a0]
    have ia : IntervalIntegrable (fun s => (2 / (hbar - h t)) * (s * x s i))
        volume (t - hbar) (t - h t) := (continuous_const.mul hsf).intervalIntegrable _ _
    have ib : IntervalIntegrable (fun s => (-2 * (t - hbar) / (hbar - h t) - 1) * x s i)
        volume (t - hbar) (t - h t) := (continuous_const.mul hfi).intervalIntegrable _ _
    have heq : (∫ s in (t - hbar)..(t - h t), (2 * (s - t + hbar) / (hbar - h t) - 1) * x s i)
        = (2 / (hbar - h t)) * (∫ s in (t - hbar)..(t - h t), s * x s i)
          + (-2 * (t - hbar) / (hbar - h t) - 1) * ∫ s in (t - hbar)..(t - h t), x s i := by
      rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
        ← intervalIntegral.integral_add ia ib]
      apply intervalIntegral.integral_congr; intro s _; field_simp; ring
    rw [heq]; field_simp
  have h_om2 : unscaledOm2 2 hbar x h t i
      = (rem t)⁻¹ * (c2 t * J2 t + c1 t * J1 t + c0 t * J0 t) := by
    have hFt := hloc.self_of_nhds
    simp only [unscaledOm2, Pi.smul_apply, smul_eq_mul, ← hFt, F, rem]
    field_simp
  refine (hF_deriv.congr_of_eventuallyEq hloc.symm).congr_deriv ?_
  simp only [Pi.smul_apply, Pi.sub_apply, Pi.add_apply, smul_eq_mul, h_om0, h_om1, h_om2,
    c2, c1, c0, a0, fi, rem]
  field_simp
  ring

/-- **Eq. (18) (Time-Varying Double-Integral Derivative for `Z_1`):**
`d/dt [h̄ ∫_{t - h(t)}^t (s - t + h(t)) f(s) ds] = h̄^2 α(t) f(t) - (1 - ḣ(t)) h̄ ∫_{t - h(t)}^t f(s) ds`,
where `h(t) = α(t) h̄`. -/
theorem hasDerivAt_double_Z1 {f : ℝ → ℝ} (hf : Continuous f) {h : ℝ → ℝ} {hd t hbar : ℝ}
    (hh : HasDerivAt h hd t) :
    HasDerivAt (fun τ => hbar * ∫ s in (τ - h τ)..τ, (s - τ + h τ) * f s)
      (hbar * h t * f t - (1 - hd) * hbar * ∫ s in (t - h t)..t, f s) t := by
  have hsf : Continuous fun s => s * f s := continuous_id.mul hf
  set F1 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, s * f s
  set F0 : ℝ → ℝ := fun τ => ∫ s in (τ - h τ)..τ, f s
  have heq : (fun τ => hbar * ∫ s in (τ - h τ)..τ, (s - τ + h τ) * f s)
      = fun τ => hbar * (F1 τ + (h τ - τ) * F0 τ) := by
    funext τ
    congr 1
    have i1 : IntervalIntegrable (fun s => s * f s) volume (τ - h τ) τ :=
      hsf.intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun s => (h τ - τ) * f s) volume (τ - h τ) τ :=
      (continuous_const.mul hf).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add i1 i2]
    apply intervalIntegral.integral_congr; intro s _; ring
  rw [heq]
  have d1 := hasDerivAt_integral_two_moving hsf ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  have d0 := hasDerivAt_integral_two_moving hf ((hasDerivAt_id t).sub hh) (hasDerivAt_id t)
  have dht : HasDerivAt (fun τ => h τ - τ) (hd - 1) t := hh.sub (hasDerivAt_id t)
  exact ((d1.add (dht.mul d0)).const_mul hbar).congr_deriv (by simp [F0, id]; ring)

end LeibnizLegendre

/-! ## 3. Exact Polynomial Legendre Subdivision Identities (`Eqs. (10a)–(10b)` & Line 326) -/

section LegendreSubdivision

variable {n : Type*} [Fintype n]

/-- **Eq. (10a) (`r = 0` Subdivision Identity):**
`Ω_0(t - h̄, t) = α ω_{1,0} + (1 - α) ω_{2,0}` for `h = α h̄ ∈ (0, h̄)`. -/
theorem legendre_subdiv_0 {x : ℝ → n → ℝ} (hx : Continuous x) {t h hbar : ℝ}
    (hhbar : 0 < hbar) (hh0 : 0 < h) (hh1 : h < hbar) :
    let α := h / hbar
    omegaMom0 x (t - hbar) t
      = α • omegaMom0 x (t - h) t + (1 - α) • omegaMom0 x (t - hbar) (t - h) := by
  intro α
  have hb_ne : hbar ≠ 0 := hhbar.ne'
  have hh_ne : h ≠ 0 := hh0.ne'
  have hr_ne : hbar - h ≠ 0 := (sub_pos.2 hh1).ne'
  have hd_full : t - (t - hbar) = hbar := by ring
  have hd_1 : t - (t - h) = h := by ring
  have hd_2 : t - h - (t - hbar) = hbar - h := by ring
  ext i
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  simp only [omegaMom0, vint, Pi.add_apply, Pi.smul_apply, smul_eq_mul, α]
  change (t - (t - hbar))⁻¹ * (∫ s in (t - hbar)..t, fi s)
    = h / hbar * ((t - (t - h))⁻¹ * ∫ s in (t - h)..t, fi s)
      + (1 - h / hbar) * ((t - h - (t - hbar))⁻¹ * ∫ s in (t - hbar)..(t - h), fi s)
  have hadj := intervalIntegral.integral_add_adjacent_intervals
    (hfi.intervalIntegrable (μ := volume) (t - hbar) (t - h))
    (hfi.intervalIntegrable (μ := volume) (t - h) t)
  rw [← hadj, hd_full, hd_1, hd_2]
  set A0 := ∫ s in (t - h)..t, fi s
  set B0 := ∫ s in (t - hbar)..(t - h), fi s
  simp only [inv_eq_one_div]
  field_simp
  ring

/-- **Eq. (10b) (`r = 1` Quadratic Subdivision Identity):**
`Ω_1(t - h̄, t) = α^2 ω_{1,1} + (1 - α)^2 ω_{2,1} + α(1 - α)(ω_{1,0} - ω_{2,0})`. -/
theorem legendre_subdiv_1 {x : ℝ → n → ℝ} (hx : Continuous x) {t h hbar : ℝ}
    (hhbar : 0 < hbar) (hh0 : 0 < h) (hh1 : h < hbar) :
    let α := h / hbar
    omegaMom1 x (t - hbar) t
      = (α ^ 2) • omegaMom1 x (t - h) t
        + ((1 - α) ^ 2) • omegaMom1 x (t - hbar) (t - h)
        + (α * (1 - α)) • (omegaMom0 x (t - h) t - omegaMom0 x (t - hbar) (t - h)) := by
  intro α
  have hb_ne : hbar ≠ 0 := hhbar.ne'
  have hh_ne : h ≠ 0 := hh0.ne'
  have hr_ne : hbar - h ≠ 0 := (sub_pos.2 hh1).ne'
  have hd_full : t - (t - hbar) = hbar := by ring
  have hd_1 : t - (t - h) = h := by ring
  have hd_2 : t - h - (t - hbar) = hbar - h := by ring
  ext i
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  simp only [omegaMom1, omegaMom0, vint, legL1, Pi.add_apply, Pi.sub_apply, Pi.smul_apply,
    smul_eq_mul]
  have hcont_full : Continuous fun s => legU (t - hbar) t s * fi s := by
    unfold legU; fun_prop
  have hadj := intervalIntegral.integral_add_adjacent_intervals
    (hcont_full.intervalIntegrable (μ := volume) (t - hbar) (t - h))
    (hcont_full.intervalIntegrable (μ := volume) (t - h) t)
  have hseg1 : (∫ s in (t - h)..t, legU (t - hbar) t s * fi s)
      = α * (∫ s in (t - h)..t, legU (t - h) t s * fi s)
        + (1 - α) * ∫ s in (t - h)..t, fi s := by
    have i1 : IntervalIntegrable (fun s => α * (legU (t - h) t s * fi s)) volume (t - h) t := by
      unfold legU; exact (by fun_prop : Continuous _).intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun s => (1 - α) * fi s) volume (t - h) t :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_add i1 i2]
    apply intervalIntegral.integral_congr; intro s _
    simp only [α, legU]; rw [hd_full, hd_1]; field_simp; ring
  have hseg2 : (∫ s in (t - hbar)..(t - h), legU (t - hbar) t s * fi s)
      = (1 - α) * (∫ s in (t - hbar)..(t - h), legU (t - hbar) (t - h) s * fi s)
        - α * ∫ s in (t - hbar)..(t - h), fi s := by
    have i1 : IntervalIntegrable
        (fun s => (1 - α) * (legU (t - hbar) (t - h) s * fi s)) volume (t - hbar) (t - h) := by
      unfold legU; exact (by fun_prop : Continuous _).intervalIntegrable _ _
    have i2 : IntervalIntegrable (fun s => α * fi s) volume (t - hbar) (t - h) :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_sub i1 i2]
    apply intervalIntegral.integral_congr; intro s _
    simp only [α, legU]; rw [hd_full, hd_2]; field_simp; ring
  change (t - (t - hbar))⁻¹ * (∫ s in (t - hbar)..t, legU (t - hbar) t s * fi s)
    = α ^ 2 * ((t - (t - h))⁻¹ * ∫ s in (t - h)..t, legU (t - h) t s * fi s)
      + (1 - α) ^ 2 * ((t - h - (t - hbar))⁻¹ *
          ∫ s in (t - hbar)..(t - h), legU (t - hbar) (t - h) s * fi s)
      + α * (1 - α) * (((t - (t - h))⁻¹ * ∫ s in (t - h)..t, fi s)
          - (t - h - (t - hbar))⁻¹ * ∫ s in (t - hbar)..(t - h), fi s)
  rw [← hadj, hseg1, hseg2, hd_full, hd_1, hd_2]
  set A0 := ∫ s in (t - h)..t, fi s
  set B0 := ∫ s in (t - hbar)..(t - h), fi s
  set A1 := ∫ s in (t - h)..t, legU (t - h) t s * fi s
  set B1 := ∫ s in (t - hbar)..(t - h), legU (t - hbar) (t - h) s * fi s
  simp only [inv_eq_one_div, α]
  field_simp
  ring

/-- **Section 4.1 Line 326 (`r = 2` Cubic Subdivision Identity for `p = 3`):**
`Ω_2(t - h̄, t) = α^3 ω_{1,2} + (1 - α)^3 ω_{2,2} + 3 α^2(1 - α) ω_{1,1} - 3 α(1 - α)^2 ω_{2,1} + α(1 - α)(1 - 2α)(ω_{1,0} - ω_{2,0})`. -/
theorem legendre_subdiv_2 {x : ℝ → n → ℝ} (hx : Continuous x) {t h hbar : ℝ}
    (hhbar : 0 < hbar) (hh0 : 0 < h) (hh1 : h < hbar) :
    let α := h / hbar
    omegaMom2 x (t - hbar) t
      = (α ^ 3) • omegaMom2 x (t - h) t
        + ((1 - α) ^ 3) • omegaMom2 x (t - hbar) (t - h)
        + (3 * α ^ 2 * (1 - α)) • omegaMom1 x (t - h) t
        - (3 * α * (1 - α) ^ 2) • omegaMom1 x (t - hbar) (t - h)
        + (α * (1 - α) * (1 - 2 * α)) •
            (omegaMom0 x (t - h) t - omegaMom0 x (t - hbar) (t - h)) := by
  intro α
  have hb_ne : hbar ≠ 0 := hhbar.ne'
  have hh_ne : h ≠ 0 := hh0.ne'
  have hr_ne : hbar - h ≠ 0 := (sub_pos.2 hh1).ne'
  have hd_full : t - (t - hbar) = hbar := by ring
  have hd_1 : t - (t - h) = h := by ring
  have hd_2 : t - h - (t - hbar) = hbar - h := by ring
  ext i
  set fi : ℝ → ℝ := fun s => x s i
  have hfi : Continuous fi := (continuous_apply i).comp hx
  simp only [omegaMom2, omegaMom1, omegaMom0, vint, legL1, Pi.add_apply, Pi.sub_apply,
    Pi.smul_apply, smul_eq_mul]
  have hcont_full : Continuous fun s => legL2 (legU (t - hbar) t s) * fi s := by
    unfold legL2 legU; fun_prop
  have hadj := intervalIntegral.integral_add_adjacent_intervals
    (hcont_full.intervalIntegrable (μ := volume) (t - hbar) (t - h))
    (hcont_full.intervalIntegrable (μ := volume) (t - h) t)
  have hseg1 : (∫ s in (t - h)..t, legL2 (legU (t - hbar) t s) * fi s)
      = (α ^ 2) * (∫ s in (t - h)..t, legL2 (legU (t - h) t s) * fi s)
        + (3 * α * (1 - α)) * (∫ s in (t - h)..t, legU (t - h) t s * fi s)
        + ((1 - α) * (1 - 2 * α)) * ∫ s in (t - h)..t, fi s := by
    have i2 : IntervalIntegrable (fun s => α ^ 2 * (legL2 (legU (t - h) t s) * fi s)) volume (t - h) t := by
      unfold legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable _ _
    have i1 : IntervalIntegrable (fun s => (3 * α * (1 - α)) * (legU (t - h) t s * fi s)) volume (t - h) t := by
      unfold legU; exact (by fun_prop : Continuous _).intervalIntegrable _ _
    have i0 : IntervalIntegrable (fun s => ((1 - α) * (1 - 2 * α)) * fi s) volume (t - h) t :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_add i2 i1,
      ← intervalIntegral.integral_add (i2.add i1) i0]
    apply intervalIntegral.integral_congr; intro s _
    simp only [α, legL2, legU]; rw [hd_full, hd_1]; field_simp; ring
  have hseg2 : (∫ s in (t - hbar)..(t - h), legL2 (legU (t - hbar) t s) * fi s)
      = ((1 - α) ^ 2) * (∫ s in (t - hbar)..(t - h), legL2 (legU (t - hbar) (t - h) s) * fi s)
        - (3 * α * (1 - α)) * (∫ s in (t - hbar)..(t - h), legU (t - hbar) (t - h) s * fi s)
        - (α * (1 - 2 * α)) * ∫ s in (t - hbar)..(t - h), fi s := by
    have i2 : IntervalIntegrable
        (fun s => (1 - α) ^ 2 * (legL2 (legU (t - hbar) (t - h) s) * fi s)) volume (t - hbar) (t - h) := by
      unfold legL2 legU; exact (by fun_prop : Continuous _).intervalIntegrable _ _
    have i1 : IntervalIntegrable
        (fun s => (3 * α * (1 - α)) * (legU (t - hbar) (t - h) s * fi s)) volume (t - hbar) (t - h) := by
      unfold legU; exact (by fun_prop : Continuous _).intervalIntegrable _ _
    have i0 : IntervalIntegrable (fun s => (α * (1 - 2 * α)) * fi s) volume (t - hbar) (t - h) :=
      (continuous_const.mul hfi).intervalIntegrable _ _
    rw [← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
      ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_sub i2 i1,
      ← intervalIntegral.integral_sub (i2.sub i1) i0]
    apply intervalIntegral.integral_congr; intro s _
    simp only [α, legL2, legU]; rw [hd_full, hd_2]; field_simp; ring
  change (t - (t - hbar))⁻¹ * (∫ s in (t - hbar)..t, legL2 (legU (t - hbar) t s) * fi s)
    = α ^ 3 * ((t - (t - h))⁻¹ * ∫ s in (t - h)..t, legL2 (legU (t - h) t s) * fi s)
      + (1 - α) ^ 3 * ((t - h - (t - hbar))⁻¹ *
          ∫ s in (t - hbar)..(t - h), legL2 (legU (t - hbar) (t - h) s) * fi s)
      + 3 * α ^ 2 * (1 - α) * ((t - (t - h))⁻¹ * ∫ s in (t - h)..t, legU (t - h) t s * fi s)
      - 3 * α * (1 - α) ^ 2 * ((t - h - (t - hbar))⁻¹ *
          ∫ s in (t - hbar)..(t - h), legU (t - hbar) (t - h) s * fi s)
      + α * (1 - α) * (1 - 2 * α) * (((t - (t - h))⁻¹ * ∫ s in (t - h)..t, fi s)
          - (t - h - (t - hbar))⁻¹ * ∫ s in (t - hbar)..(t - h), fi s)
  rw [← hadj, hseg1, hseg2, hd_full, hd_1, hd_2]
  set A0 := ∫ s in (t - h)..t, fi s
  set B0 := ∫ s in (t - hbar)..(t - h), fi s
  set A1 := ∫ s in (t - h)..t, legU (t - h) t s * fi s
  set B1 := ∫ s in (t - hbar)..(t - h), legU (t - hbar) (t - h) s * fi s
  set A2 := ∫ s in (t - h)..t, legL2 (legU (t - h) t s) * fi s
  set B2 := ∫ s in (t - hbar)..(t - h), legL2 (legU (t - hbar) (t - h) s) * fi s
  simp only [inv_eq_one_div, α]
  field_simp
  ring

end LegendreSubdivision

end DataDrivenDelayControl
