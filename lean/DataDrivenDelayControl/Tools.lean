import Mathlib

/-!
# Foundational Real Symmetric Matrix, Schur-Complement, Convexity, and Nonsingularity Tools

Core linear-algebraic and quadratic-form lemmas underlying the Lean 4 verification of
`paper/main.tex`:
* real symmetric positive definiteness (`PosDef`), positive semidefiniteness (`PosSemidef`),
  and quadratic-form negative definiteness (`NegDef`);
* exact 2×2 block quadratic expansion and Schur-complement equivalences (both positive-definite
  and negative-definite forms);
* simplex / convex-combination preservation of quadratic inequalities;
* nonsingularity of `G̃` from `G̃ + G̃ᵀ ≻ 0` (`Theorem 2`, Step 1 and `Corollary 2`).
-/

open Matrix BigOperators

namespace DataDrivenDelayControl

section QuadraticForms

variable {k m n : Type*} [Fintype k] [Fintype m] [Fintype n]

/-- Strict negative definiteness of a real quadratic form `q : α → ℝ`. -/
def NegDef {α : Type*} [Zero α] (q : α → ℝ) : Prop :=
  ∀ x : α, x ≠ 0 → q x < 0

/-- Hermitian part `He(X) := X + Xᵀ`. -/
def symmPart (X : Matrix n n ℝ) : Matrix n n ℝ := X + Xᵀ

theorem symmPart_transpose (X : Matrix n n ℝ) : (symmPart X)ᵀ = symmPart X := by
  simp [symmPart, transpose_add, add_comm]

theorem dot_mulVec_transpose (M : Matrix m n ℝ) (a : m → ℝ) (b : n → ℝ) :
    a ⬝ᵥ M *ᵥ b = b ⬝ᵥ Mᵀ *ᵥ a := by
  rw [dotProduct_mulVec, ← mulVec_transpose, dotProduct_comm]

theorem dot_mulVec_swap {M : Matrix n n ℝ} (hM : Mᵀ = M) (a b : n → ℝ) :
    a ⬝ᵥ M *ᵥ b = b ⬝ᵥ M *ᵥ a := by
  rw [dot_mulVec_transpose, hM]

theorem quad_symmPart (X : Matrix n n ℝ) (v : n → ℝ) :
    v ⬝ᵥ symmPart X *ᵥ v = 2 * (v ⬝ᵥ X *ᵥ v) := by
  simp only [symmPart, add_mulVec, dotProduct_add]
  rw [← dot_mulVec_transpose X v v]
  ring

theorem isHermitian_iff_transpose {M : Matrix n n ℝ} : M.IsHermitian ↔ Mᵀ = M :=
  isHermitian_iff_isSymm

theorem posDef_iff_real {M : Matrix n n ℝ} :
    M.PosDef ↔ Mᵀ = M ∧ ∀ x : n → ℝ, x ≠ 0 → 0 < x ⬝ᵥ M *ᵥ x := by
  simp only [posDef_iff_dotProduct_mulVec, isHermitian_iff_transpose, star_trivial]

theorem posSemidef_iff_real {M : Matrix n n ℝ} :
    M.PosSemidef ↔ Mᵀ = M ∧ ∀ x : n → ℝ, 0 ≤ x ⬝ᵥ M *ᵥ x := by
  simp only [posSemidef_iff_dotProduct_mulVec, isHermitian_iff_transpose, star_trivial]

theorem _root_.Matrix.PosDef.rsymm {M : Matrix n n ℝ} (h : M.PosDef) : Mᵀ = M :=
  (posDef_iff_real.1 h).1

theorem _root_.Matrix.PosDef.rpos {M : Matrix n n ℝ} (h : M.PosDef) {x : n → ℝ} (hx : x ≠ 0) :
    0 < x ⬝ᵥ M *ᵥ x :=
  (posDef_iff_real.1 h).2 x hx

theorem _root_.Matrix.PosSemidef.rsymm {M : Matrix n n ℝ} (h : M.PosSemidef) : Mᵀ = M :=
  (posSemidef_iff_real.1 h).1

theorem _root_.Matrix.PosSemidef.rnonneg {M : Matrix n n ℝ} (h : M.PosSemidef) (x : n → ℝ) :
    0 ≤ x ⬝ᵥ M *ᵥ x :=
  (posSemidef_iff_real.1 h).2 x

theorem _root_.Matrix.PosDef.rnonneg {M : Matrix n n ℝ} (h : M.PosDef) (x : n → ℝ) :
    0 ≤ x ⬝ᵥ M *ᵥ x := by
  rcases eq_or_ne x 0 with rfl | hx
  · simp
  · exact (h.rpos hx).le

theorem _root_.Matrix.PosDef.rdet [DecidableEq n] {M : Matrix n n ℝ} (h : M.PosDef) :
    IsUnit M.det :=
  (isUnit_iff_isUnit_det M).1 (Matrix.PosDef.isUnit h)

/-- `Theorem 2`, Step 1 & `Corollary 2`: if `G̃ + G̃ᵀ ≻ 0`, then `G̃` is invertible (`IsUnit G̃.det`). -/
theorem isUnit_det_of_symmPart_posDef [DecidableEq n] {G : Matrix n n ℝ}
    (hG : (G + Gᵀ).PosDef) : IsUnit G.det := by
  rw [isUnit_iff_ne_zero]
  intro hdet0
  obtain ⟨v, hv_ne, hv0⟩ := Matrix.exists_mulVec_eq_zero_iff.2 hdet0
  have hpos := hG.rpos hv_ne
  have hquad : v ⬝ᵥ (G + Gᵀ) *ᵥ v = 2 * (v ⬝ᵥ G *ᵥ v) := quad_symmPart G v
  rw [hv0, dotProduct_zero, mul_zero] at hquad
  linarith

/-- Congruence preserves `PosDef` for any square matrix `T` with `IsUnit T.det`. -/
theorem posDef_conj_of_isUnit_det [DecidableEq n] {P T : Matrix n n ℝ}
    (hP : P.PosDef) (hT : IsUnit T.det) : (Tᵀ * P * T).PosDef := by
  rw [posDef_iff_real]
  refine ⟨?_, fun x hx => ?_⟩
  · rw [transpose_mul, transpose_mul, transpose_transpose, hP.rsymm, Matrix.mul_assoc]
  · have hTx : T *ᵥ x ≠ 0 := by
      intro h0
      apply hx
      have := congrArg (T⁻¹ *ᵥ ·) h0
      rwa [mulVec_mulVec, nonsing_inv_mul _ hT, one_mulVec, mulVec_zero] at this
    have hq : x ⬝ᵥ (Tᵀ * P * T) *ᵥ x = (T *ᵥ x) ⬝ᵥ P *ᵥ (T *ᵥ x) := by
      rw [← mulVec_mulVec, ← mulVec_mulVec, dot_mulVec_transpose, transpose_transpose,
        dotProduct_comm]
    rw [hq]
    exact hP.rpos hTx

theorem inv_symm [DecidableEq n] {M : Matrix n n ℝ} (hM : Mᵀ = M) : M⁻¹ᵀ = M⁻¹ := by
  rw [transpose_nonsing_inv, hM]

theorem posDef_inv [DecidableEq n] {M : Matrix n n ℝ} (hM : M.PosDef) : M⁻¹.PosDef := by
  have h := posDef_conj_of_isUnit_det hM (isUnit_nonsing_inv_det _ hM.rdet)
  have heq : M⁻¹ᵀ * M * M⁻¹ = M⁻¹ := by
    rw [inv_symm hM.rsymm, Matrix.mul_assoc, mul_nonsing_inv _ hM.rdet, Matrix.mul_one]
  rwa [heq] at h

theorem mulVec_inv_cancel [DecidableEq n] {M : Matrix n n ℝ} (hM : IsUnit M.det) (g : n → ℝ) :
    M *ᵥ (M⁻¹ *ᵥ g) = g := by
  rw [mulVec_mulVec, mul_nonsing_inv _ hM, one_mulVec]

theorem inv_mulVec_cancel [DecidableEq n] {M : Matrix n n ℝ} (hM : IsUnit M.det) (g : n → ℝ) :
    M⁻¹ *ᵥ (M *ᵥ g) = g := by
  rw [mulVec_mulVec, nonsing_inv_mul _ hM, one_mulVec]

theorem quad_conj (D : Matrix m n ℝ) (M : Matrix m m ℝ) (y : n → ℝ) :
    y ⬝ᵥ (Dᵀ * M * D) *ᵥ y = (D *ᵥ y) ⬝ᵥ M *ᵥ (D *ᵥ y) := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dot_mulVec_transpose, transpose_transpose]
  exact dotProduct_comm _ _

theorem quad_mtm (M : Matrix m n ℝ) (x : n → ℝ) :
    x ⬝ᵥ (Mᵀ * M) *ᵥ x = (M *ᵥ x) ⬝ᵥ (M *ᵥ x) := by
  rw [← mulVec_mulVec, dot_mulVec_transpose Mᵀ x (M *ᵥ x), transpose_transpose]

theorem dot_self_nonneg (v : n → ℝ) : 0 ≤ v ⬝ᵥ v :=
  Finset.sum_nonneg fun i _ => mul_self_nonneg (v i)

theorem dot_self_pos {v : n → ℝ} (hv : v ≠ 0) : 0 < v ⬝ᵥ v :=
  lt_of_le_of_ne (dot_self_nonneg v) fun h => hv (dotProduct_self_eq_zero.1 h.symm)

theorem complete_sq_add [DecidableEq n] {D : Matrix n n ℝ} (hD : Dᵀ = D) (hDu : IsUnit D.det)
    (v g : n → ℝ) :
    (v + D⁻¹ *ᵥ g) ⬝ᵥ D *ᵥ (v + D⁻¹ *ᵥ g)
      = v ⬝ᵥ D *ᵥ v + 2 * (v ⬝ᵥ g) + g ⬝ᵥ D⁻¹ *ᵥ g := by
  have h1 := mulVec_inv_cancel hDu g
  have h2 : (D⁻¹ *ᵥ g) ⬝ᵥ D *ᵥ v = v ⬝ᵥ g := by rw [dot_mulVec_swap hD, h1]
  rw [mulVec_add, h1, dotProduct_add, add_dotProduct, add_dotProduct, h2,
    dotProduct_comm g (D⁻¹ *ᵥ g)]
  ring

theorem sum_elim_dotProduct_sum_elim (u x : m → ℝ) (v y : n → ℝ) :
    Sum.elim u v ⬝ᵥ Sum.elim x y = u ⬝ᵥ x + v ⬝ᵥ y := by
  simp [dotProduct, Fintype.sum_sum_type]

theorem fromBlocks_quad (A : Matrix m m ℝ) (B : Matrix n m ℝ) (D : Matrix n n ℝ)
    (u : m → ℝ) (v : n → ℝ) :
    Sum.elim u v ⬝ᵥ (Matrix.fromBlocks A Bᵀ B D) *ᵥ Sum.elim u v
      = u ⬝ᵥ A *ᵥ u + 2 * (v ⬝ᵥ B *ᵥ u) + v ⬝ᵥ D *ᵥ v := by
  rw [fromBlocks_mulVec, Sum.elim_comp_inl, Sum.elim_comp_inr, sum_elim_dotProduct_sum_elim,
    dotProduct_add, dotProduct_add]
  have htr : u ⬝ᵥ Bᵀ *ᵥ v = v ⬝ᵥ B *ᵥ u := by
    rw [dot_mulVec_transpose, transpose_transpose]
  rw [htr]
  ring

theorem schur_quad_identity [DecidableEq n] (A : Matrix m m ℝ) (B : Matrix n m ℝ)
    {D : Matrix n n ℝ} (hD : Dᵀ = D) (hDu : IsUnit D.det) (u : m → ℝ) (v : n → ℝ) :
    Sum.elim u v ⬝ᵥ (Matrix.fromBlocks A Bᵀ B D) *ᵥ Sum.elim u v
      = u ⬝ᵥ (A - Bᵀ * D⁻¹ * B) *ᵥ u
        + (v + D⁻¹ *ᵥ (B *ᵥ u)) ⬝ᵥ D *ᵥ (v + D⁻¹ *ᵥ (B *ᵥ u)) := by
  rw [fromBlocks_quad, complete_sq_add hD hDu v (B *ᵥ u), sub_mulVec, dotProduct_sub,
    quad_conj B D⁻¹ u]
  ring

/-- 2×2 Schur complement for `PosDef`: `[A, Bᵀ; B, D].PosDef ↔ (A - Bᵀ D⁻¹ B).PosDef` when `D.PosDef`. -/
theorem schur_posDef_iff [DecidableEq n] {A : Matrix m m ℝ} (hA : Aᵀ = A) (B : Matrix n m ℝ)
    {D : Matrix n n ℝ} (hD : D.PosDef) :
    (Matrix.fromBlocks A Bᵀ B D).PosDef ↔ (A - Bᵀ * D⁻¹ * B).PosDef := by
  have hS_symm : (A - Bᵀ * D⁻¹ * B)ᵀ = A - Bᵀ * D⁻¹ * B := by
    rw [transpose_sub, hA, transpose_mul, transpose_mul, transpose_transpose, inv_symm hD.rsymm,
      Matrix.mul_assoc]
  have hM_symm : (Matrix.fromBlocks A Bᵀ B D)ᵀ = Matrix.fromBlocks A Bᵀ B D := by
    rw [fromBlocks_transpose, hA, hD.rsymm, transpose_transpose]
  rw [posDef_iff_real, posDef_iff_real]
  constructor
  · rintro ⟨_, hpos⟩
    refine ⟨hS_symm, fun u hu => ?_⟩
    set v := -(D⁻¹ *ᵥ (B *ᵥ u))
    have hne : Sum.elim u v ≠ 0 := by
      intro h0; apply hu; ext i; exact congr_fun h0 (Sum.inl i)
    have h1 := hpos (Sum.elim u v) hne
    rw [schur_quad_identity A B hD.rsymm hD.rdet u v] at h1
    have hv0 : v + D⁻¹ *ᵥ (B *ᵥ u) = 0 := neg_add_cancel _
    rw [hv0] at h1
    simpa using h1
  · rintro ⟨_, hSpos⟩
    refine ⟨hM_symm, fun x hx => ?_⟩
    set u : m → ℝ := x ∘ Sum.inl
    set v : n → ℝ := x ∘ Sum.inr
    have hx_eq : x = Sum.elim u v := by ext i; cases i <;> rfl
    rw [hx_eq, schur_quad_identity A B hD.rsymm hD.rdet u v]
    by_cases hu : u = 0
    · have hv : v ≠ 0 := by
        intro hv0; apply hx; rw [hx_eq, hu, hv0]; ext i; cases i <;> rfl
      rw [hu]; simpa using hD.rpos hv
    · have h1 := hSpos u hu
      have h2 := hD.rnonneg (v + D⁻¹ *ᵥ (B *ᵥ u))
      linarith

/-- Negative-definite Schur complement (`[A, Bᵀ; B, -D] ≺ 0 ↔ A + Bᵀ D⁻¹ B ≺ 0` for `D ≻ 0`),
expressed directly via `(-M).PosDef`. -/
theorem schur_negDef_iff [DecidableEq n] {A : Matrix m m ℝ} (hA : Aᵀ = A) (B : Matrix n m ℝ)
    {D : Matrix n n ℝ} (hD : D.PosDef) :
    (-(Matrix.fromBlocks A Bᵀ B (-D))).PosDef ↔ (-(A + Bᵀ * D⁻¹ * B)).PosDef := by
  have hblk : -(Matrix.fromBlocks A Bᵀ B (-D)) = Matrix.fromBlocks (-A) (-B)ᵀ (-B) D := by
    ext i j; cases i <;> cases j <;> simp
  have hnegA : (-A)ᵀ = -A := by rw [transpose_neg, hA]
  rw [hblk, schur_posDef_iff hnegA (-B) hD]
  have heq : -A - (-B)ᵀ * D⁻¹ * (-B) = -(A + Bᵀ * D⁻¹ * B) := by
    simp only [transpose_neg, Matrix.neg_mul, Matrix.mul_neg]
    abel
  rw [heq]

/-- 2×2 Schur complement for `PosSemidef` when `D.PosDef` and `Aᵀ = A`. -/
theorem schur_posSemidef_iff [DecidableEq n] {A : Matrix m m ℝ} (hA : Aᵀ = A) (B : Matrix n m ℝ)
    {D : Matrix n n ℝ} (hD : D.PosDef) :
    (Matrix.fromBlocks A Bᵀ B D).PosSemidef ↔ (A - Bᵀ * D⁻¹ * B).PosSemidef := by
  have hS_symm : (A - Bᵀ * D⁻¹ * B)ᵀ = A - Bᵀ * D⁻¹ * B := by
    rw [transpose_sub, hA, transpose_mul, transpose_mul, transpose_transpose, inv_symm hD.rsymm,
      Matrix.mul_assoc]
  have hM_symm : (Matrix.fromBlocks A Bᵀ B D)ᵀ = Matrix.fromBlocks A Bᵀ B D := by
    rw [fromBlocks_transpose, hA, hD.rsymm, transpose_transpose]
  rw [posSemidef_iff_real, posSemidef_iff_real]
  constructor
  · rintro ⟨_, hnonneg⟩
    refine ⟨hS_symm, fun u => ?_⟩
    set v := -(D⁻¹ *ᵥ (B *ᵥ u))
    have h1 := hnonneg (Sum.elim u v)
    rw [schur_quad_identity A B hD.rsymm hD.rdet u v] at h1
    have hv0 : v + D⁻¹ *ᵥ (B *ᵥ u) = 0 := neg_add_cancel _
    rw [hv0] at h1
    simpa using h1
  · rintro ⟨_, hSnonneg⟩
    refine ⟨hM_symm, fun x => ?_⟩
    set u : m → ℝ := x ∘ Sum.inl
    set v : n → ℝ := x ∘ Sum.inr
    have hx_eq : x = Sum.elim u v := by ext i; cases i <;> rfl
    rw [hx_eq, schur_quad_identity A B hD.rsymm hD.rdet u v]
    have h1 := hSnonneg u
    have h2 := hD.rnonneg (v + D⁻¹ *ᵥ (B *ᵥ u))
    linarith

/-- Convex combination on `[-μ, μ]`: for any `|d| ≤ μ` (including `μ = 0`), there exist
`θm, θp ≥ 0` with `θm + θp = 1` and `d = θm * (-μ) + θp * μ`. -/
theorem rate_convex_comb {d μ : ℝ} (hd : |d| ≤ μ) :
    ∃ θm θp : ℝ, 0 ≤ θm ∧ 0 ≤ θp ∧ θm + θp = 1 ∧ d = θm * (-μ) + θp * μ := by
  have hμ0 : 0 ≤ μ := le_trans (abs_nonneg d) hd
  rcases eq_or_lt_of_le hμ0 with h0 | hpos
  · have hd0 : d = 0 := abs_nonpos_iff.1 (by linarith)
    refine ⟨0, 1, le_rfl, zero_le_one, by ring, ?_⟩
    subst hd0; linarith
  · have habs := abs_le.1 hd
    refine ⟨(1 - d / μ) / 2, (1 + d / μ) / 2, ?_, ?_, by ring, ?_⟩
    · have : d / μ ≤ 1 := (div_le_one hpos).2 habs.2
      linarith
    · have : -1 ≤ d / μ := (le_div_iff₀ hpos).2 (by linarith)
      linarith
    · field_simp; ring

end QuadraticForms

end DataDrivenDelayControl
