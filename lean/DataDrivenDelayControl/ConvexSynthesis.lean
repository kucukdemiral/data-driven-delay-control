import DataDrivenDelayControl.StabilityAnalysis

/-!
# Section 5 & Appendix A.7: Kronecker Congruence Commutation, Bézier–Legendre Convex
# Synthesis (`Theorem 2`), Finsler–GKYP Re-Certification (`Remark 4`), and Unmatched
# Dual-Delay Synthesis (`Corollary 2` & `Remark 5`)

Machine-checked proofs of:
* **Appendix A.7 (Kronecker Congruence Commutation & Cancellation Identities):**
  Block-diagonal congruence `𝒯_{G̃} = I_B ⊗ G̃`, exact commutation `(C_F ⊗ I_n)(I_B ⊗ G̃) = (I_R ⊗ G̃)(C_F ⊗ I_n)`
  for every constant block-row extractor, cancellation `𝒯_{G̃}ᵀ ℳ_dᵀ Gᵀ = ℳ_dᵀ`, closed-loop
  regressor linearization `ℳ_dᵀ (-G̃ e_{ẋ} + Zᵀ ℒ_reg(G̃, Y_0, Y_h))`, and completion-slack congruence
  `𝒯_{G̃}⁻ᵀ M̃ (I_{p+1} ⊗ G) R_{k,j}⁻¹ (⋯)ᵀ = M R_{k,j}⁻¹ Mᵀ`;
* **Theorem 2 (Steps 1–4):** Invertibility of `G̃` from `G̃ + G̃ᵀ ≻ 0`, LKF positivity recovery,
  Schur + Petersen elimination across `𝒞`, Bernstein–Bézier + delay-rate interpolation across
  `α ∈ [0, 1]` and `ḣ ∈ [-μ, μ]`, inverse congruence dissipation
  `V̇(t) + ‖z(t)‖_2^2 - γ^2 ‖w(t)‖_2^2 < 0`, and integrated `ℒ_2`-gain `∫ ‖z‖_2^2 ≤ γ^2 ∫ ‖w‖_2^2`;
* **Remark 4:** A posteriori Finsler–GKYP Bounded-Real-Lemma `ℒ_2`-gain certification on `𝒞_cl(K_h)`;
* **Corollary 2 & Remark 5:** Multi-affine 4-vertex interpolation on `[0, 1]^2` for unmatched
  dual delays (`h̄_x ≠ h̄_u`, `μ_x ≠ μ_u`), dual-delay `ℋ_∞` dissipation, and symmetric splitting-slack
  decoupling (`3K` univariate Bézier LMIs vs. `3^K` tensor-product LMIs).
-/

open Matrix BigOperators intervalIntegral

namespace DataDrivenDelayControl

/-! ## 1. Appendix A.7: Block-Kronecker Congruence & Commutation Identities -/

section KroneckerCongruence

variable {R B P n m : Type*} [Fintype R] [Fintype B] [Fintype P] [Fintype n] [Fintype m]

/-- Block-diagonal Kronecker operator `I_B ⊗ G : Matrix (B × n) (B × n) ℝ`. -/
def blockDiag [DecidableEq B] (G : Matrix n n ℝ) : Matrix (B × n) (B × n) ℝ :=
  fun bi bj => if bi.1 = bj.1 then G bi.2 bj.2 else 0

/-- Scalar block-extractor lift `C ⊗ I_n : Matrix (R × n) (B × n) ℝ`. -/
def scalarLift [DecidableEq n] (C : Matrix R B ℝ) : Matrix (R × n) (B × n) ℝ :=
  fun ri bj => if ri.2 = bj.2 then C ri.1 bj.1 else 0

/-- Single-row scalar block-extractor `c ⊗ I_n : Matrix n (B × n) ℝ`. -/
def rowLift [DecidableEq n] (c : B → ℝ) : Matrix n (B × n) ℝ :=
  fun i bj => if i = bj.2 then c bj.1 else 0

omit [Fintype B] [Fintype n] in
theorem blockDiag_one [DecidableEq B] [DecidableEq n] :
    blockDiag (B := B) (1 : Matrix n n ℝ) = 1 := by
  refine Matrix.ext fun ⟨b1, i1⟩ ⟨b2, i2⟩ => ?_
  by_cases hb : b1 = b2 <;> by_cases hi : i1 = i2 <;>
    simp [blockDiag, Matrix.one_apply, Prod.ext_iff, hb, hi]

omit [Fintype B] [Fintype n] in
theorem blockDiag_transpose [DecidableEq B] (G : Matrix n n ℝ) :
    (blockDiag (B := B) G)ᵀ = blockDiag (B := B) Gᵀ := by
  refine Matrix.ext fun ⟨b1, i1⟩ ⟨b2, i2⟩ => ?_
  simp [blockDiag, Matrix.transpose_apply, eq_comm]

theorem blockDiag_mul [DecidableEq B] (G1 G2 : Matrix n n ℝ) :
    blockDiag (B := B) G1 * blockDiag (B := B) G2 = blockDiag (B := B) (G1 * G2) := by
  refine Matrix.ext fun ⟨b1, i1⟩ ⟨b2, i2⟩ => ?_
  rw [Matrix.mul_apply, Fintype.sum_prod_type]
  simp only [blockDiag]
  by_cases hb : b1 = b2
  · subst hb
    simp only [↓reduceIte]
    rw [Finset.sum_eq_single b1]
    · simp [Matrix.mul_apply]
    · intro b _ hne; simp [hne.symm]
    · intro h; exact False.elim (h (Finset.mem_univ b1))
  · simp only [hb, ↓reduceIte]
    apply Finset.sum_eq_zero; intro b _
    by_cases h1 : b1 = b
    · subst h1; simp [hb]
    · simp [h1]

theorem blockDiag_inv_of_isUnit [DecidableEq B] [DecidableEq n] {G : Matrix n n ℝ}
    (hG : IsUnit G.det) :
    blockDiag (B := B) G * blockDiag (B := B) G⁻¹ = 1
      ∧ blockDiag (B := B) G⁻¹ * blockDiag (B := B) G = 1 := by
  rw [blockDiag_mul, blockDiag_mul, mul_nonsing_inv G hG, nonsing_inv_mul G hG, blockDiag_one]
  exact ⟨rfl, rfl⟩

/-- **Appendix A.7 Core Commutation Identity:**
`(C_F ⊗ I_n)(I_B ⊗ G̃) = (I_R ⊗ G̃)(C_F ⊗ I_n)`. -/
theorem kronecker_comm_extractor [DecidableEq R] [DecidableEq B] [DecidableEq n]
    (C : Matrix R B ℝ) (Gtilde : Matrix n n ℝ) :
    (scalarLift C * blockDiag Gtilde : Matrix (R × n) (B × n) ℝ)
      = blockDiag Gtilde * scalarLift C := by
  refine Matrix.ext fun ⟨r, i⟩ ⟨b, j⟩ => ?_
  change (∑ k : B × n, scalarLift C (r, i) k * blockDiag Gtilde k (b, j))
    = ∑ k : R × n, blockDiag (B := R) Gtilde (r, i) k * scalarLift C k (b, j)
  rw [Fintype.sum_prod_type, Fintype.sum_prod_type]
  simp only [scalarLift, blockDiag]
  have hLHS : (∑ x : B, ∑ y : n, (if i = y then C r x else 0) * (if x = b then Gtilde y j else 0))
      = C r b * Gtilde i j := by
    rw [Finset.sum_eq_single b]
    · simp
    · intro x _ hxb; simp [hxb]
    · intro h; exact False.elim (h (Finset.mem_univ b))
  have hRHS : (∑ x : R, ∑ y : n, (if r = x then Gtilde i y else 0) * (if y = j then C x b else 0))
      = Gtilde i j * C r b := by
    rw [Finset.sum_eq_single r]
    · simp
    · intro x _ hrx; simp [hrx.symm]
    · intro h; exact False.elim (h (Finset.mem_univ r))
  rw [hLHS, hRHS, mul_comm]

theorem rowLift_mul_blockDiag [DecidableEq B] [DecidableEq n]
    (c : B → ℝ) (Gtilde : Matrix n n ℝ) :
    (rowLift c * blockDiag Gtilde : Matrix n (B × n) ℝ) = Gtilde * rowLift c := by
  refine Matrix.ext fun i ⟨b, j⟩ => ?_
  change (∑ k : B × n, rowLift c i k * blockDiag Gtilde k (b, j))
    = ∑ k : n, Gtilde i k * rowLift c k (b, j)
  rw [Fintype.sum_prod_type]
  simp only [rowLift, blockDiag]
  rw [Finset.sum_eq_single b]
  · simp [mul_comm]
  · intro x _ hxb; simp [hxb]
  · intro h; exact False.elim (h (Finset.mem_univ b))

/-- **Appendix A.7(i) (Descriptor Cancellation & Linearization Identity):**
With `ℳ_d = c_d ⊗ I_n` and `G = G̃⁻¹`:
1. `𝒯_{G̃}ᵀ ℳ_dᵀ Gᵀ = ℳ_dᵀ`;
2. `𝒯_{G̃}ᵀ ℳ_dᵀ Gᵀ (-e_{ẋ} + (A + B K_0) e_{x_0} + (A_h + B K_h) e_{x_h}) 𝒯_{G̃}`
   `= ℳ_dᵀ (-G̃ e_{ẋ} + A G̃ e_{x_0} + A_h G̃ e_{x_h} + B (Y_0 e_{x_0} + Y_h e_{x_h}))`
   where `Y_0 = K_0 G̃` and `Y_h = K_h G̃`. -/
theorem kronecker_descriptor_cancel [DecidableEq B] [DecidableEq n]
    (cd : B → ℝ) {Gtilde : Matrix n n ℝ} (hGu : IsUnit Gtilde.det) :
    let G := Gtilde⁻¹
    let Md := rowLift (n := n) cd
    let TG := blockDiag (B := B) Gtilde
    TGᵀ * Mdᵀ * Gᵀ = Mdᵀ := by
  intro G Md TG
  have h1 : Md * TG = Gtilde * Md := rowLift_mul_blockDiag cd Gtilde
  have htr := congrArg Matrix.transpose h1
  rw [transpose_mul, transpose_mul] at htr
  calc TGᵀ * Mdᵀ * Gᵀ = (TGᵀ * Mdᵀ) * Gtilde⁻¹ᵀ := rfl
    _ = Mdᵀ * (Gtildeᵀ * Gtilde⁻¹ᵀ) := by rw [htr, Matrix.mul_assoc]
    _ = Mdᵀ * (Gtilde⁻¹ * Gtilde)ᵀ := by rw [transpose_mul]
    _ = Mdᵀ := by rw [nonsing_inv_mul Gtilde hGu, transpose_one, Matrix.mul_one]

theorem kronecker_closed_loop_linearization [DecidableEq B] [DecidableEq n]
    (cd cedot cex0 cexh : B → ℝ)
    (A Ah : Matrix n n ℝ) (Bu : Matrix n m ℝ) (K0 Kh : Matrix m n ℝ)
    {Gtilde : Matrix n n ℝ} (hGu : IsUnit Gtilde.det) :
    let G := Gtilde⁻¹
    let Md := rowLift (n := n) cd
    let edot := rowLift (n := n) cedot
    let ex0 := rowLift (n := n) cex0
    let exh := rowLift (n := n) cexh
    let TG := blockDiag (B := B) Gtilde
    let Y0 := K0 * Gtilde
    let Yh := Kh * Gtilde
    TGᵀ * Mdᵀ * Gᵀ * (-edot + (A + Bu * K0) * ex0 + (Ah + Bu * Kh) * exh) * TG
      = Mdᵀ * (-(Gtilde * edot) + A * (Gtilde * ex0) + Ah * (Gtilde * exh)
                + Bu * (Y0 * ex0 + Yh * exh)) := by
  intro G Md edot ex0 exh TG Y0 Yh
  have hcancel : TGᵀ * Mdᵀ * Gᵀ = Mdᵀ := kronecker_descriptor_cancel cd hGu
  have hedot : edot * TG = Gtilde * edot := rowLift_mul_blockDiag cedot Gtilde
  have hex0 : ex0 * TG = Gtilde * ex0 := rowLift_mul_blockDiag cex0 Gtilde
  have hexh : exh * TG = Gtilde * exh := rowLift_mul_blockDiag cexh Gtilde
  rw [hcancel, Matrix.mul_assoc]
  congr 1
  change (-edot + (A + Bu * K0) * ex0 + (Ah + Bu * Kh) * exh) * TG
    = -(Gtilde * edot) + A * (Gtilde * ex0) + Ah * (Gtilde * exh)
      + Bu * ((K0 * Gtilde) * ex0 + (Kh * Gtilde) * exh)
  simp only [Matrix.add_mul, Matrix.neg_mul, Matrix.mul_add, Matrix.mul_assoc, hedot, hex0, hexh]
  abel

/-- **Appendix A.7(ii) (LKF Kernel Congruence):**
`(I_B ⊗ G̃)ᵀ (F_aᵀ P F_b) (I_B ⊗ G̃) = F_aᵀ ((I_R ⊗ G̃)ᵀ P (I_R ⊗ G̃)) F_b`. -/
theorem kronecker_lkf_congruence [DecidableEq R] [DecidableEq B] [DecidableEq n]
    (Ca Cb : Matrix R B ℝ) (Pmat : Matrix (R × n) (R × n) ℝ) (Gtilde : Matrix n n ℝ) :
    let Fa := scalarLift (n := n) Ca
    let Fb := scalarLift (n := n) Cb
    let TG := blockDiag (B := B) Gtilde
    let TR := blockDiag (B := R) Gtilde
    TGᵀ * (Faᵀ * Pmat * Fb) * TG = Faᵀ * (TRᵀ * Pmat * TR) * Fb := by
  intro Fa Fb TG TR
  have ha : Fa * TG = TR * Fa := kronecker_comm_extractor Ca Gtilde
  have hb : Fb * TG = TR * Fb := kronecker_comm_extractor Cb Gtilde
  have hat : TGᵀ * Faᵀ = Faᵀ * TRᵀ := by
    have := congrArg Matrix.transpose ha
    rwa [transpose_mul, transpose_mul] at this
  calc TGᵀ * (Faᵀ * Pmat * Fb) * TG
      = (TGᵀ * Faᵀ) * Pmat * (Fb * TG) := by simp only [Matrix.mul_assoc]
    _ = Faᵀ * (TRᵀ * Pmat * TR) * Fb := by rw [hat, hb]; simp only [Matrix.mul_assoc]

/-- **Appendix A.7(iii) (Completion-Slack Congruence):**
With `R̃ = (I_P ⊗ G̃)ᵀ R (I_P ⊗ G̃)` and `M := (I_B ⊗ G)ᵀ M̃ (I_P ⊗ G)` (`G = G̃⁻¹`),
1. `(I_B ⊗ G̃)ᵀ (M E) (I_B ⊗ G̃) = M̃ E`;
2. `(I_B ⊗ G̃)ᵀ (M R⁻¹ Mᵀ) (I_B ⊗ G̃) = M̃ R̃⁻¹ M̃ᵀ`. -/
theorem kronecker_completion_congruence [DecidableEq B] [DecidableEq P] [DecidableEq n]
    (CE : Matrix P B ℝ) (Mtilde : Matrix (B × n) (P × n) ℝ)
    {Rmat : Matrix (P × n) (P × n) ℝ} (hRu : IsUnit Rmat.det)
    {Gtilde : Matrix n n ℝ} (hGu : IsUnit Gtilde.det) :
    let G := Gtilde⁻¹
    let E := scalarLift (n := n) CE
    let TG := blockDiag (B := B) Gtilde
    let TGinv := blockDiag (B := B) G
    let TP := blockDiag (B := P) Gtilde
    let TPinv := blockDiag (B := P) G
    let Rtilde := TPᵀ * Rmat * TP
    let M := TGinvᵀ * Mtilde * TPinv
    TGᵀ * (M * E) * TG = Mtilde * E
      ∧ TGᵀ * (M * Rmat⁻¹ * Mᵀ) * TG = Mtilde * Rtilde⁻¹ * Mtildeᵀ := by
  intro G E TG TGinv TP TPinv Rtilde M
  have hB_inv := blockDiag_inv_of_isUnit (B := B) hGu
  have hP_inv := blockDiag_inv_of_isUnit (B := P) hGu
  have hTGt : TGᵀ * TGinvᵀ = 1 := by
    rw [← transpose_mul, hB_inv.2, transpose_one]
  have hTGt_r : TGinv * TG = 1 := hB_inv.2
  have hE_comm : E * TG = TP * E := kronecker_comm_extractor CE Gtilde
  refine ⟨?_, ?_⟩
  · calc TGᵀ * (M * E) * TG
        = (TGᵀ * TGinvᵀ) * Mtilde * TPinv * (E * TG) := by simp only [M, Matrix.mul_assoc]
      _ = Mtilde * (TPinv * TP) * E := by
            rw [hTGt, Matrix.one_mul, hE_comm]; simp only [Matrix.mul_assoc]
      _ = Mtilde * E := by rw [hP_inv.2, Matrix.mul_one]
  · -- Show `Rtilde⁻¹ = TPinv * Rmat⁻¹ * TPinvᵀ`
    have hRtilde_inv : Rtilde⁻¹ = TPinv * Rmat⁻¹ * TPinvᵀ := by
      apply Matrix.inv_eq_right_inv
      calc (TPᵀ * Rmat * TP) * (TPinv * Rmat⁻¹ * TPinvᵀ)
          = TPᵀ * Rmat * (TP * TPinv) * Rmat⁻¹ * TPinvᵀ := by simp only [Matrix.mul_assoc]
        _ = TPᵀ * (Rmat * Rmat⁻¹) * TPinvᵀ := by
              rw [hP_inv.1, Matrix.mul_one]; simp only [Matrix.mul_assoc]
        _ = (TPinv * TP)ᵀ := by
              rw [mul_nonsing_inv Rmat hRu, Matrix.mul_one, transpose_mul]
        _ = 1 := by rw [hP_inv.2, transpose_one]
    have hMt : Mᵀ = TPinvᵀ * Mtildeᵀ * TGinv := by
      simp only [M, transpose_mul, transpose_transpose, Matrix.mul_assoc]
    rw [hRtilde_inv, hMt]
    calc TGᵀ * (TGinvᵀ * Mtilde * TPinv * Rmat⁻¹ * (TPinvᵀ * Mtildeᵀ * TGinv)) * TG
        = (TGᵀ * TGinvᵀ) * Mtilde * TPinv * Rmat⁻¹ * TPinvᵀ * Mtildeᵀ * (TGinv * TG) := by
            simp only [Matrix.mul_assoc]
      _ = Mtilde * (TPinv * Rmat⁻¹ * TPinvᵀ) * Mtildeᵀ := by
            rw [hTGt, hTGt_r, Matrix.one_mul, Matrix.mul_one]; simp only [Matrix.mul_assoc]

end KroneckerCongruence

/-! ## 2. Theorem 2 & Remark 4: `ℋ_∞` Dissipation and Integrated `ℒ_2`-Gain Bound -/

section Theorem2AndRemark4

variable {dxi nw nz n : Type*} [Fintype dxi] [Fintype nw] [Fintype nz] [Fintype n]

/-- **Theorem 2 (Steps 2–4 Core Schur + Congruence Dissipation Theorem):**
Given the post-Petersen, post-Schur `2 × 2` block negative-definite inequality Eq. (30)
`[Ψ̃(α, ḣ; Z), ℳ_dᵀ B_w; B_wᵀ ℳ_d, -γ̄ I_{n_w}] + [ℒ_zᵀ; D_{zw}ᵀ][ℒ_z, D_{zw}] ≺ 0`
in congruent coordinates `ξ̃ = 𝒯_{G̃}⁻¹ ξ`, along any closed-loop trajectory satisfying the descriptor
identity `0 = 2 ξᵀ ℳ_dᵀ Gᵀ (-ẋ + A_cl x_0 + A_{h,cl} x_h + B_w w)` where `V̇(t)` is bounded by the
inverse-congruent LKF derivative quadratic form, we have strict `ℋ_∞` dissipation
`V̇(t) + ‖z(t)‖_2^2 - γ̄ ‖w(t)‖_2^2 ≤ 0` (and `< 0` whenever `(ξ(t), w(t)) ≠ 0`). -/
theorem thm2_congruence_hinf_dissipation [DecidableEq dxi] [DecidableEq nw]
    {TG : Matrix dxi dxi ℝ} (hTGu : IsUnit TG.det)
    {Ψtilde_V : Matrix dxi dxi ℝ} -- LKF derivative bound in `ξ̃`-space before adding descriptor zero term
    (Md_B_G : Matrix dxi nw ℝ)     -- `ℳ_dᵀ B_w` in `ξ̃`-space (`= TGᵀ ℳ_dᵀ Gᵀ B_w`)
    (Desc_cl : Matrix dxi dxi ℝ)   -- `ℳ_dᵀ (-G̃ e_{ẋ} + Zᵀ ℒ_reg)` in `ξ̃`-space
    (Lz : Matrix nz dxi ℝ) (Dzw : Matrix nz nw ℝ)
    {γbar : ℝ}
    -- Eq. (30) interpolated at `(α(t), ḣ(t))`:
    (hOmega : ∀ (ξtilde : dxi → ℝ) (w : nw → ℝ), (ξtilde ≠ 0 ∨ w ≠ 0) →
      Sum.elim ξtilde w ⬝ᵥ
        Matrix.fromBlocks (Ψtilde_V + symmPart Desc_cl) Md_B_G Md_B_Gᵀ
          (-(γbar • (1 : Matrix nw nw ℝ))) *ᵥ Sum.elim ξtilde w
      + (Lz *ᵥ ξtilde + Dzw *ᵥ w) ⬝ᵥ (Lz *ᵥ ξtilde + Dzw *ᵥ w) < 0)
    -- Trajectory vectors `(ξ, w, z)` and LKF derivative `Vdot`:
    {ξ : dxi → ℝ} {w : nw → ℝ} {z : nz → ℝ} {Vdot : ℝ}
    (hVdot : Vdot ≤ (TG⁻¹ *ᵥ ξ) ⬝ᵥ Ψtilde_V *ᵥ (TG⁻¹ *ᵥ ξ))
    (hz : z = Lz *ᵥ (TG⁻¹ *ᵥ ξ) + Dzw *ᵥ w)
    -- Closed-loop ODE annihilates the descriptor term `2 ξ̃ᵀ Desc_cl ξ̃ + 2 ξ̃ᵀ Md_B_G w = 0`:
    (hdesc_zero : 2 * ((TG⁻¹ *ᵥ ξ) ⬝ᵥ Desc_cl *ᵥ (TG⁻¹ *ᵥ ξ))
                    + 2 * (w ⬝ᵥ Md_B_Gᵀ *ᵥ (TG⁻¹ *ᵥ ξ)) = 0) :
    Vdot + (z ⬝ᵥ z) - γbar * (w ⬝ᵥ w) ≤ 0
      ∧ ((ξ ≠ 0 ∨ w ≠ 0) → Vdot + (z ⬝ᵥ z) - γbar * (w ⬝ᵥ w) < 0) := by
  set ξtilde : dxi → ℝ := TG⁻¹ *ᵥ ξ
  have hexpand :
      Sum.elim ξtilde w ⬝ᵥ
        Matrix.fromBlocks (Ψtilde_V + symmPart Desc_cl) Md_B_G Md_B_Gᵀ
          (-(γbar • (1 : Matrix nw nw ℝ))) *ᵥ Sum.elim ξtilde w
      + (Lz *ᵥ ξtilde + Dzw *ᵥ w) ⬝ᵥ (Lz *ᵥ ξtilde + Dzw *ᵥ w)
      = (ξtilde ⬝ᵥ Ψtilde_V *ᵥ ξtilde) + (z ⬝ᵥ z) - γbar * (w ⬝ᵥ w) := by
    simp only [fromBlocks_mulVec, sum_elim_dotProduct_sum_elim, Sum.elim_comp_inl,
      Sum.elim_comp_inr, dotProduct_add, add_mulVec, quad_symmPart Desc_cl ξtilde,
      neg_mulVec, smul_mulVec, one_mulVec, dotProduct_neg, dotProduct_smul, smul_eq_mul, ← hz]
    have hsym_w : ξtilde ⬝ᵥ Md_B_G *ᵥ w = w ⬝ᵥ Md_B_Gᵀ *ᵥ ξtilde :=
      dot_mulVec_transpose Md_B_G ξtilde w
    linarith [hdesc_zero, hsym_w]
  have hstrict : (ξ ≠ 0 ∨ w ≠ 0) → Vdot + (z ⬝ᵥ z) - γbar * (w ⬝ᵥ w) < 0 := by
    intro hne
    have hne_tilde : ξtilde ≠ 0 ∨ w ≠ 0 := by
      rcases hne with hξ | hw
      · left; intro h0; apply hξ
        have := congrArg (TG *ᵥ ·) h0
        rwa [mulVec_inv_cancel hTGu, mulVec_zero] at this
      · exact Or.inr hw
    have hlt := hOmega ξtilde w hne_tilde
    rw [hexpand] at hlt
    linarith
  refine ⟨?_, hstrict⟩
  by_cases hne : ξ ≠ 0 ∨ w ≠ 0
  · exact (hstrict hne).le
  · push Not at hne
    rcases hne with ⟨rfl, rfl⟩
    have hξt0 : ξtilde = 0 := by simp [ξtilde]
    have hz0 : z = 0 := by simp [hz, hξt0]
    have hV0 : Vdot ≤ 0 := by simpa [hξt0] using hVdot
    simp [hz0]; exact hV0

/-- **Theorem 2 (Step 4) & Remark 4 & Corollary 2 (Integrated `ℒ_2`-Gain Bound Eq. (2)):**
If `V(t_0) = 0` (zero initial history `ϕ ≡ 0`), `V(t_1) ≥ 0`, `V` has continuous derivative `V'` on
`[t_0, t_1]` satisfying `V'(t) + ‖z(t)‖_2^2 - γ^2 ‖w(t)‖_2^2 ≤ 0`, then
`∫_{t_0}^{t_1} ‖z(t)‖_2^2 dt ≤ γ^2 ∫_{t_0}^{t_1} ‖w(t)‖_2^2 dt`. -/
theorem integrated_L2_gain_bound
    (V V' : ℝ → ℝ) {z : ℝ → nz → ℝ} {w : ℝ → nw → ℝ}
    (hz : Continuous z) (hw : Continuous w) (hV' : Continuous V')
    {t0 t1 γ : ℝ} (ht : t0 ≤ t1)
    (hV0 : V t0 = 0) (hV1 : 0 ≤ V t1)
    (hderiv : ∀ t, HasDerivAt V (V' t) t)
    (hdiss : ∀ t, V' t + (z t ⬝ᵥ z t) - γ ^ 2 * (w t ⬝ᵥ w t) ≤ 0) :
    (∫ t in t0..t1, z t ⬝ᵥ z t) ≤ γ ^ 2 * ∫ t in t0..t1, w t ⬝ᵥ w t := by
  have hftc := integral_eq_sub_of_hasDerivAt (fun t _ => hderiv t)
    (hV'.intervalIntegrable (μ := MeasureTheory.volume) t0 t1)
  have iz : IntervalIntegrable (fun t => z t ⬝ᵥ z t) MeasureTheory.volume t0 t1 :=
    (by fun_prop : Continuous _).intervalIntegrable t0 t1
  have iw : IntervalIntegrable (fun t => γ ^ 2 * (w t ⬝ᵥ w t)) MeasureTheory.volume t0 t1 :=
    (by fun_prop : Continuous _).intervalIntegrable t0 t1
  have iv : IntervalIntegrable V' MeasureTheory.volume t0 t1 := hV'.intervalIntegrable t0 t1
  have hmono : (∫ t in t0..t1, (V' t + (z t ⬝ᵥ z t) - γ ^ 2 * (w t ⬝ᵥ w t)))
      ≤ ∫ _t in t0..t1, (0 : ℝ) :=
    intervalIntegral.integral_mono_on ht ((iv.add iz).sub iw)
      (continuous_const.intervalIntegrable (μ := MeasureTheory.volume) t0 t1) fun t _ => hdiss t
  rw [intervalIntegral.integral_sub (iv.add iz) iw, intervalIntegral.integral_add iv iz,
    intervalIntegral.integral_const_mul, intervalIntegral.integral_const, smul_eq_mul, mul_zero,
    hftc, hV0, sub_zero] at hmono
  linarith

/-- **Remark 4 (A Posteriori Finsler–GKYP Bounded-Real-Lemma Re-Certification, Eqs. (32)–(33)):**
Feasibility of Eq. (32) certifies `ξᵀ (Φ_0 + α Φ_1 + α^2 Φ_2) ξ + ‖z‖_2^2 - γ̄_cert ‖w‖_2^2 < 0`
for every `(ξ, w) ≠ 0`, `α ∈ [0, 1]`, and closed-loop plant `[A, B K_h] ∈ 𝒞_cl(K_h)` satisfying
`-ẋ + A x_0 + B K_h x_h + B_w w = 0` with full delayed performance output
`z = C_{z,cl} ξ + D_{zw} w = C_z x_0 + (C_{zh} + D_{zu} K_h) x_h + D_{zw} w`. -/
theorem rem4_delayed_output_decomp {m : Type*} [Fintype m]
    (Cz Czh : Matrix nz n ℝ) (Dzu : Matrix nz m ℝ) (Kh : Matrix m n ℝ)
    (ex0 exh : Matrix n dxi ℝ) (ξ : dxi → ℝ) (Dzw : Matrix nz nw ℝ) (w : nw → ℝ) :
    let Cz_cl : Matrix nz dxi ℝ := Cz * ex0 + (Czh + Dzu * Kh) * exh
    Cz_cl *ᵥ ξ + Dzw *ᵥ w
      = Cz *ᵥ (ex0 *ᵥ ξ) + Czh *ᵥ (exh *ᵥ ξ) + Dzu *ᵥ (Kh *ᵥ (exh *ᵥ ξ)) + Dzw *ᵥ w := by
  intro Cz_cl
  dsimp only [Cz_cl]
  simp only [add_mulVec, Matrix.add_mul, Matrix.mul_assoc, ← mulVec_mulVec]
  abel

theorem rem4_finsler_gkyp_brl_step [DecidableEq n]
    {Φ0 Φ1 Φ2 WK : Matrix dxi dxi ℝ} (h1 : Φ1ᵀ = Φ1)
    (hWK : (WK + WKᵀ).PosSemidef)
    (Enom_cl : Matrix n dxi ℝ) (Bw : Matrix n nw ℝ)
    (Gz : Matrix (n ⊕ n) dxi ℝ) (SK_AhalfInv : Matrix (n ⊕ n) (n ⊕ n) ℝ)
    (Qhalf : Matrix n n ℝ) (NF : Matrix ((dxi ⊕ dxi) ⊕ nw) n ℝ)
    (Cz_cl : Matrix nz dxi ℝ) (Dzw : Matrix nz nw ℝ)
    {lam γbar : ℝ} (hlam : 0 < lam)
    -- Post-Schur form of Eq. (32) after Schur complements on `-λ I_n` and `-I_{n_z}`:
    (hBRL : ∀ y : (dxi ⊕ dxi) ⊕ nw → ℝ, y ≠ 0 →
      let y12 : dxi ⊕ dxi → ℝ := y ∘ Sum.inl
      let wv : nw → ℝ := y ∘ Sum.inr
      let ξ0 : dxi → ℝ := y12 ∘ Sum.inl
      let zv : nz → ℝ := Cz_cl *ᵥ ξ0 + Dzw *ᵥ wv
      let nom_res : n → ℝ := Enom_cl *ᵥ ξ0 + Bw *ᵥ wv
      y12 ⬝ᵥ gkypMatrix Φ0 Φ1 Φ2 WK *ᵥ y12 - γbar * (wv ⬝ᵥ wv) + (zv ⬝ᵥ zv)
        + 2 * ((NFᵀ *ᵥ y) ⬝ᵥ nom_res)
        + lam * ((SK_AhalfInv *ᵥ (Gz *ᵥ ξ0)) ⬝ᵥ (SK_AhalfInv *ᵥ (Gz *ᵥ ξ0)))
        + lam⁻¹ * ((Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) < 0)
    -- Closed-loop plant perturbation `ϒ` (`(1 - ϒᵀ ϒ) ≽ 0`) and `α ∈ [0, 1]`:
    {Υ : Matrix (n ⊕ n) n ℝ} (hΥ : (1 - Υᵀ * Υ).PosSemidef)
    {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    {ξ : dxi → ℝ} {w : nw → ℝ} (hne : ξ ≠ 0 ∨ w ≠ 0)
    (hcl_ode : Enom_cl *ᵥ ξ + (Qhalf * Υᵀ * SK_AhalfInv * Gz) *ᵥ ξ + Bw *ᵥ w = 0) :
    let z := Cz_cl *ᵥ ξ + Dzw *ᵥ w
    ξ ⬝ᵥ (Φ0 + α • Φ1 + (α ^ 2) • Φ2) *ᵥ ξ + (z ⬝ᵥ z) - γbar * (w ⬝ᵥ w) < 0 := by
  intro z
  set y : (dxi ⊕ dxi) ⊕ nw → ℝ := Sum.elim (Sum.elim ξ (α • ξ)) w
  have hy_ne : y ≠ 0 := by
    rcases hne with hξ | hw
    · intro hz; apply hξ; ext i; exact congr_fun hz (Sum.inl (Sum.inl i))
    · intro hz; apply hw; ext i; exact congr_fun hz (Sum.inr i)
  have hlt := hBRL y hy_ne
  dsimp only [y] at hlt
  simp only [Sum.elim_comp_inl, Sum.elim_comp_inr] at hlt
  -- Apply Young / Cauchy-Schwarz on `2 ((NFᵀ y) ⬝ᵥ ((Qhalf * Υᵀ * SK_AhalfInv * Gz) ξ))`:
  set a : n ⊕ n → ℝ := Υ *ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))
  set b : n ⊕ n → ℝ := SK_AhalfInv *ᵥ (Gz *ᵥ ξ)
  have ha_le : a ⬝ᵥ a ≤ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) :=
    (contraction_iff_norm_le Υ).1 hΥ _
  have hsq : 0 ≤ (lam⁻¹ • a - b) ⬝ᵥ (lam⁻¹ • a - b) := dot_self_nonneg _
  have hexp : (lam⁻¹ • a - b) ⬝ᵥ (lam⁻¹ • a - b)
      = (lam⁻¹) ^ 2 * (a ⬝ᵥ a) - 2 * lam⁻¹ * (a ⬝ᵥ b) + (b ⬝ᵥ b) := by
    simp only [sub_dotProduct, dotProduct_sub, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    rw [dotProduct_comm b a]; ring
  have hcross : 2 * (a ⬝ᵥ b)
      ≤ lam⁻¹ * ((Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) + lam * (b ⬝ᵥ b) := by
    have h1 : 2 * lam⁻¹ * (a ⬝ᵥ b)
        ≤ (lam⁻¹) ^ 2 * ((Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) + (b ⬝ᵥ b) := by
      have := mul_le_mul_of_nonneg_left ha_le (sq_nonneg lam⁻¹)
      linarith
    have h2 := mul_le_mul_of_nonneg_left h1 hlam.le
    have hl1 : lam * (2 * lam⁻¹ * (a ⬝ᵥ b)) = 2 * (a ⬝ᵥ b) := by field_simp
    have hl2 : lam * ((lam⁻¹) ^ 2 * ((Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) + (b ⬝ᵥ b))
        = lam⁻¹ * ((Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) + lam * (b ⬝ᵥ b) := by
      field_simp
    linarith
  have hab_rewrite : a ⬝ᵥ b = (NFᵀ *ᵥ y) ⬝ᵥ ((Qhalf * Υᵀ * SK_AhalfInv * Gz) *ᵥ ξ) := by
    calc a ⬝ᵥ b
        = (Υ *ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) ⬝ᵥ (SK_AhalfInv *ᵥ (Gz *ᵥ ξ)) := rfl
      _ = (SK_AhalfInv *ᵥ (Gz *ᵥ ξ)) ⬝ᵥ (Υ *ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y))) := dotProduct_comm _ _
      _ = (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) ⬝ᵥ (Υᵀ *ᵥ (SK_AhalfInv *ᵥ (Gz *ᵥ ξ))) :=
            dot_mulVec_transpose Υ _ _
      _ = (Υᵀ *ᵥ (SK_AhalfInv *ᵥ (Gz *ᵥ ξ))) ⬝ᵥ (Qhalfᵀ *ᵥ (NFᵀ *ᵥ y)) := dotProduct_comm _ _
      _ = (NFᵀ *ᵥ y) ⬝ᵥ (Qhalf *ᵥ (Υᵀ *ᵥ (SK_AhalfInv *ᵥ (Gz *ᵥ ξ)))) :=
            (dot_mulVec_transpose Qhalf (NFᵀ *ᵥ y) _).symm
      _ = (NFᵀ *ᵥ y) ⬝ᵥ ((Qhalf * Υᵀ * SK_AhalfInv * Gz) *ᵥ ξ) := by
            simp only [Matrix.mul_assoc, ← mulVec_mulVec]
  have hzero_finsler :
      2 * ((NFᵀ *ᵥ y) ⬝ᵥ (Enom_cl *ᵥ ξ + Bw *ᵥ w)) + 2 * (a ⬝ᵥ b) = 0 := by
    rw [hab_rewrite]
    have hsum_ode : (Enom_cl *ᵥ ξ + Bw *ᵥ w) + (Qhalf * Υᵀ * SK_AhalfInv * Gz) *ᵥ ξ = 0 := by
      rw [← hcl_ode]; abel
    have : (NFᵀ *ᵥ y) ⬝ᵥ (Enom_cl *ᵥ ξ + Bw *ᵥ w)
        + (NFᵀ *ᵥ y) ⬝ᵥ ((Qhalf * Υᵀ * SK_AhalfInv * Gz) *ᵥ ξ) = 0 := by
      rw [← dotProduct_add, hsum_ode, dotProduct_zero]
    linarith
  rw [lemma4_gkyp_quad_identity h1 WK α ξ] at hlt
  have hwk_nn : 0 ≤ α * (1 - α) * (ξ ⬝ᵥ (WK + WKᵀ) *ᵥ ξ) :=
    mul_nonneg (mul_nonneg hα0 (by linarith)) (hWK.rnonneg ξ)
  linarith

end Theorem2AndRemark4

/-! ## 3. Corollary 2 & Remark 5: Multi-Affine `[0, 1]^2` Interpolation & `3K` Splitting -/

section Corollary2DualDelay

variable {q : Type*} [Fintype q]

omit [Fintype q] in
/-- **Corollary 2 (Exact Multi-Affine 4-Vertex Interpolation on `[0, 1]^2`):**
Any affine-in-`(α_x, α_u)` matrix family `Ψ(α_x, α_u) = M_00 + α_x M_10 + α_u M_01`
(such as the post-Schur matrix of Eq. (36) with constant `P̃_0` and `α`-independent `G_{χ̇,dual}`)
equals the exact bilinear convex combination of its four corner matrices on `{0, 1}^2`, so negative
definiteness at the four corners implies `Ψ(α_x, α_u) ≺ 0` across all `(α_x, α_u) ∈ [0, 1]^2`. -/
theorem cor2_multiaffine_square_identity (M00 M10 M01 : Matrix q q ℝ) (αx αu : ℝ) :
    let F := fun ax au : ℝ => M00 + ax • M10 + au • M01
    ((1 - αx) * (1 - αu)) • F 0 0
      + ((1 - αx) * αu) • F 0 1
      + (αx * (1 - αu)) • F 1 0
      + (αx * αu) • F 1 1
      = F αx αu := by
  intro F
  refine Matrix.ext fun i j => ?_
  dsimp only [F]
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
  ring

theorem cor2_multiaffine_square_negDef {M00 M10 M01 : Matrix q q ℝ}
    (h00 : (-M00).PosDef)
    (h01 : (-(M00 + M01)).PosDef)
    (h10 : (-(M00 + M10)).PosDef)
    (h11 : (-(M00 + M10 + M01)).PosDef)
    {αx αu : ℝ} (hx0 : 0 ≤ αx) (hx1 : αx ≤ 1) (hu0 : 0 ≤ αu) (hu1 : αu ≤ 1) :
    (-(M00 + αx • M10 + αu • M01)).PosDef := by
  have hid := cor2_multiaffine_square_identity M00 M10 M01 αx αu
  dsimp only at hid
  simp only [zero_smul, one_smul, add_zero] at hid
  have s00 : M00ᵀ = M00 := by have := h00.rsymm; rwa [transpose_neg, neg_inj] at this
  have s01_only : M01ᵀ = M01 := by
    have := h01.rsymm; rw [transpose_neg, neg_inj, transpose_add, s00] at this
    exact add_left_cancel this
  have s10_only : M10ᵀ = M10 := by
    have := h10.rsymm; rw [transpose_neg, neg_inj, transpose_add, s00] at this
    exact add_left_cancel this
  rw [posDef_iff_real]
  refine ⟨by simp [transpose_neg, transpose_add, transpose_smul, s00, s01_only, s10_only],
    fun v hv => ?_⟩
  rw [← hid]
  have q00 := h00.rpos hv
  have q01 := h01.rpos hv
  have q10 := h10.rpos hv
  have q11 := h11.rpos hv
  rw [neg_mulVec, dotProduct_neg] at q00 q01 q10 q11 ⊢
  set w00 := (1 - αx) * (1 - αu)
  set w01 := (1 - αx) * αu
  set w10 := αx * (1 - αu)
  set w11 := αx * αu
  have hw00 : 0 ≤ w00 := mul_nonneg (by linarith) (by linarith)
  have hw01 : 0 ≤ w01 := mul_nonneg (by linarith) hu0
  have hw10 : 0 ≤ w10 := mul_nonneg hx0 (by linarith)
  have hw11 : 0 ≤ w11 := mul_nonneg hx0 hu0
  have hsum : w00 + w01 + w10 + w11 = 1 := by dsimp [w00, w01, w10, w11]; ring
  set A00 := -(v ⬝ᵥ M00 *ᵥ v)
  set A01 := -(v ⬝ᵥ (M00 + M01) *ᵥ v)
  set A10 := -(v ⬝ᵥ (M00 + M10) *ᵥ v)
  set A11 := -(v ⬝ᵥ (M00 + M10 + M01) *ᵥ v)
  have hexp_v : -(v ⬝ᵥ (w00 • M00 + w01 • (M00 + M01) + w10 • (M00 + M10)
                        + w11 • (M00 + M10 + M01)) *ᵥ v)
      = w00 * A00 + w01 * A01 + w10 * A10 + w11 * A11 := by
    dsimp only [A00, A01, A10, A11]
    simp only [add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
    ring
  rw [hexp_v]
  set m := min A00 (min A01 (min A10 A11))
  have hm_pos : 0 < m := lt_min q00 (lt_min q01 (lt_min q10 q11))
  have b00 : m ≤ A00 := min_le_left _ _
  have b01 : m ≤ A01 := le_trans (min_le_right _ _) (min_le_left _ _)
  have b10 : m ≤ A10 := le_trans (min_le_right _ _) (le_trans (min_le_right _ _) (min_le_left _ _))
  have b11 : m ≤ A11 := le_trans (min_le_right _ _) (le_trans (min_le_right _ _) (min_le_right _ _))
  have m00 := mul_le_mul_of_nonneg_left b00 hw00
  have m01 := mul_le_mul_of_nonneg_left b01 hw01
  have m10 := mul_le_mul_of_nonneg_left b10 hw10
  have m11 := mul_le_mul_of_nonneg_left b11 hw11
  have hcomb : w00 * m + w01 * m + w10 * m + w11 * m = m := by
    calc w00 * m + w01 * m + w10 * m + w11 * m
        = (w00 + w01 + w10 + w11) * m := by ring
      _ = m := by rw [hsum, one_mul]
  linarith

/-- **Corollary 2 (Pre-Schur Rate-Vertex Convexity Followed by Schur Complement):**
Because the completion block `-R_k(ḣ)` in Eq. (36) is **affine** in the delay rate `ḣ ∈ [-μ, μ]`
**before** taking the Schur complement (whereas `M R_k(ḣ)⁻¹ Mᵀ` depends on `ḣ` through a matrix inverse),
negative definiteness of the block LMI `fromBlocks (Ψ(ḣ)) M Mᵀ (-R_k(ḣ))` at `ḣ = -μ` and `ḣ = +μ`
implies negative definiteness of the block LMI at every `ḣ ∈ [-μ, μ]` by affine convexity, and
taking the Schur complement at that fixed `ḣ` then yields `-(Ψ(ḣ) + M R_k(ḣ)⁻¹ Mᵀ) ≻ 0`. -/
theorem cor2_pre_schur_rate_convexity {dr : Type*} [Fintype dr] [DecidableEq dr]
    {Ψ0 Ψ1 : Matrix q q ℝ} {R0 R1 : Matrix dr dr ℝ} (M : Matrix q dr ℝ)
    {μ hd : ℝ} (hμ : 0 < μ) (hlo : -μ ≤ hd) (hhi : hd ≤ μ)
    (hΨ0 : Ψ0ᵀ = Ψ0) (hΨ1 : Ψ1ᵀ = Ψ1)
    (hR_lo : (R0 + (-μ) • R1).PosDef)
    (hR_hi : (R0 + μ • R1).PosDef)
    (hLMI_lo : (-(Matrix.fromBlocks (Ψ0 + (-μ) • Ψ1) M Mᵀ (-(R0 + (-μ) • R1)))).PosDef)
    (hLMI_hi : (-(Matrix.fromBlocks (Ψ0 + μ • Ψ1) M Mᵀ (-(R0 + μ • R1)))).PosDef) :
    let Ψhd := Ψ0 + hd • Ψ1
    let Rhd := R0 + hd • R1
    Rhd.PosDef ∧ (-(Ψhd + M * Rhd⁻¹ * Mᵀ)).PosDef := by
  intro Ψhd Rhd
  set θ : ℝ := (hd + μ) / (2 * μ)
  have h2μ : 0 < 2 * μ := by linarith
  have hθ0 : 0 ≤ θ := div_nonneg (by linarith) h2μ.le
  have hθ1 : θ ≤ 1 := (div_le_one h2μ).2 (by linarith)
  have h1θ : 0 ≤ 1 - θ := by linarith
  have hhd_conv : (1 - θ) * (-μ) + θ * μ = hd := by
    dsimp only [θ]; field_simp [h2μ.ne']; ring
  have hR_conv : Rhd = (1 - θ) • (R0 + (-μ) • R1) + θ • (R0 + μ • R1) := by
    refine Matrix.ext fun i j => ?_
    dsimp only [Rhd]
    simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]
    calc R0 i j + hd * R1 i j
        = ((1 - θ) + θ) * R0 i j + ((1 - θ) * (-μ) + θ * μ) * R1 i j := by
            rw [← hhd_conv]; ring
      _ = (1 - θ) * (R0 i j + -μ * R1 i j) + θ * (R0 i j + μ * R1 i j) := by ring
  have hRhd_pd : Rhd.PosDef := by
    rw [hR_conv, posDef_iff_real]
    refine ⟨by rw [transpose_add, transpose_smul, transpose_smul, hR_lo.rsymm, hR_hi.rsymm], fun v hv => ?_⟩
    rw [add_mulVec, smul_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul,
      smul_eq_mul, smul_eq_mul]
    have qlo := hR_lo.rpos hv
    have qhi := hR_hi.rpos hv
    rcases eq_or_lt_of_le hθ0 with h0 | hpos
    · rw [← h0]; linarith
    · have : 0 ≤ (1 - θ) * (v ⬝ᵥ (R0 + (-μ) • R1) *ᵥ v) := mul_nonneg h1θ qlo.le
      nlinarith
  have hBlk_conv : Matrix.fromBlocks Ψhd M Mᵀ (-Rhd)
      = (1 - θ) • Matrix.fromBlocks (Ψ0 + (-μ) • Ψ1) M Mᵀ (-(R0 + (-μ) • R1))
        + θ • Matrix.fromBlocks (Ψ0 + μ • Ψ1) M Mᵀ (-(R0 + μ • R1)) := by
    refine Matrix.ext fun i j => ?_
    cases i <;> cases j <;>
      simp only [Ψhd, Rhd, Matrix.fromBlocks_apply₁₁, Matrix.fromBlocks_apply₁₂,
        Matrix.fromBlocks_apply₂₁, Matrix.fromBlocks_apply₂₂, Matrix.add_apply,
        Matrix.neg_apply, Matrix.smul_apply, smul_eq_mul]
    · rw [← hhd_conv]; ring
    · ring
    · ring
    · rw [← hhd_conv]; ring
  have hBlk_neg : (-(Matrix.fromBlocks Ψhd M Mᵀ (-Rhd))).PosDef := by
    rw [posDef_iff_real]
    have s_lo := hLMI_lo.rsymm; rw [transpose_neg, neg_inj] at s_lo
    have s_hi := hLMI_hi.rsymm; rw [transpose_neg, neg_inj] at s_hi
    refine ⟨by rw [hBlk_conv, transpose_neg, transpose_add, transpose_smul, transpose_smul, s_lo, s_hi],
      fun v hv => ?_⟩
    have qlo := hLMI_lo.rpos hv
    have qhi := hLMI_hi.rpos hv
    rw [neg_mulVec, dotProduct_neg] at qlo qhi ⊢
    rw [hBlk_conv, add_mulVec, smul_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul,
      dotProduct_smul, smul_eq_mul, smul_eq_mul]
    rcases eq_or_lt_of_le hθ0 with h0 | hpos
    · rw [← h0]; linarith
    · have : 0 ≤ (1 - θ) * -(v ⬝ᵥ Matrix.fromBlocks (Ψ0 + (-μ) • Ψ1) M Mᵀ (-(R0 + (-μ) • R1)) *ᵥ v) :=
        mul_nonneg h1θ qlo.le
      nlinarith
  have hΨhd_sym : Ψhdᵀ = Ψhd := by
    dsimp only [Ψhd]; rw [transpose_add, transpose_smul, hΨ0, hΨ1]
  have hschur := (schur_negDef_iff hΨhd_sym Mᵀ hRhd_pd).1
  rw [transpose_transpose] at hschur
  exact ⟨hRhd_pd, hschur hBlk_neg⟩

/-- **Remark 5 (Linear `3K` Separable Bézier Splitting Per Rate Vertex Across Unmatched Channels):**
At each of the `2^K` delay-rate vertices, if symmetric splitting slacks `Y_sp` decouple
`Φ_00 + ∑_{c=1}^K Φ_c(α_c)` into univariate quadratics, then `3` Bernstein–Bézier LMIs per channel
(`3K` control-point LMIs per rate vertex, vs. `3^K` tensor-product delay vertices) certify negativity
over `[0, 1]^K`. -/
theorem rem5_separable_channel_splitting
    {Φ00 A1 B1 A2 B2 Ysp : Matrix q q ℝ}
    -- 3 Bernstein–Bézier LMIs for channel 1 (`Φ_00 + α_1 A_1 + α_1^2 B_1 + Y_sp ≺ 0`):
    (h1_0 : (-(Φ00 + Ysp)).PosDef)
    (h1_1 : (-((Φ00 + Ysp) + A1 + B1)).PosDef)
    (h1_m : (-((2 : ℝ)⁻¹ • ((Φ00 + Ysp) + ((Φ00 + Ysp) + A1 + B1) - B1))).PosDef)
    -- 3 Bernstein–Bézier LMIs for channel 2 (`-Y_sp + α_2 A_2 + α_2^2 B_2 ≺ 0`):
    (h2_0 : (-(-Ysp)).PosDef)
    (h2_1 : (-((-Ysp) + A2 + B2)).PosDef)
    (h2_m : (-((2 : ℝ)⁻¹ • ((-Ysp) + ((-Ysp) + A2 + B2) - B2))).PosDef)
    {α1 α2 : ℝ} (hα10 : 0 ≤ α1) (hα11 : α1 ≤ 1) (hα20 : 0 ≤ α2) (hα21 : α2 ≤ 1) :
    (-(Φ00 + α1 • A1 + (α1 ^ 2) • B1 + α2 • A2 + (α2 ^ 2) • B2)).PosDef := by
  have c1 := lemma4_bernstein_suff h1_0 h1_1 h1_m hα10 hα11
  have c2 := lemma4_bernstein_suff h2_0 h2_1 h2_m hα20 hα21
  rw [posDef_iff_real]
  have hs1 := c1.rsymm; rw [transpose_neg, neg_inj] at hs1
  have hs2 := c2.rsymm; rw [transpose_neg, neg_inj] at hs2
  have hsum_eq : Φ00 + α1 • A1 + (α1 ^ 2) • B1 + α2 • A2 + (α2 ^ 2) • B2
      = ((Φ00 + Ysp) + α1 • A1 + (α1 ^ 2) • B1) + ((-Ysp) + α2 • A2 + (α2 ^ 2) • B2) := by
    abel
  rw [hsum_eq]
  refine ⟨?_, fun v hv => ?_⟩
  · rw [transpose_neg, transpose_add, hs1, hs2]
  · have q1 := c1.rpos hv
    have q2 := c2.rpos hv
    rw [neg_mulVec, dotProduct_neg] at q1 q2 ⊢
    rw [add_mulVec, dotProduct_add]
    linarith

end Corollary2DualDelay

end DataDrivenDelayControl
