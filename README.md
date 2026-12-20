# Polynomial Coverage with $m$ Matrix–Matrix Multiplications: $d_m = m^2 - 2$ ($m = 4,\dots,9$)

Self-contained manuscript, exact integer Krawczyk certificates, independent algebraic/numerical audits, and interactive 3D visualizations for the maximal Zariski-covered polynomial degree

$$d_m = \max\bigl\{ d \in \{0,\dots,2^m\} : \mathbb{C}[x]_{\le d} \subseteq \overline{\mathcal{P}_m}^Z \bigr\},$$

where $\mathcal{P}_m \subseteq \mathbb{C}[x]_{\le 2^m}$ is the set of univariate polynomials computable from $\{1,x\}$ using arbitrary $\mathbb{C}$-linear combinations and at most $m$ multiplications.

## Main Results

1. **Global Upper Bound ($\forall m \ge 4$):** $\dim \overline{\mathcal{P}_m}^Z \le m^2$, hence $d_m \le m^2 - 2$.
2. **Pure Algebraic Proof at $m = 4$ ($d_4 = 14 \neq 12$):** Using the asymptotic $\sqrt{P(x)}$ Laurent invariant at $x=\infty$, we prove $\overline{\mathcal{P}_4}^Z = V(F_{16})$ is an irreducible degree-$9$ hypersurface containing $\mathbb{C}[x]_{\le 14}$ and excluding $\mathbb{C}[x]_{\le 15}$, resolving the discrepancy with Jarlebring–Lorentzon (SIAM J. Appl. Algebra Geom., 2026, §5.1).
3. **Zero-Float Exact Integer Krawczyk Certificates ($m = 4,\dots,9$):** Combining a Torus-Scaling Inverse-Function criterion with dependency-free big-integer complex ball arithmetic certifies full Euclidean coverage $\mathbb{C}[x]_{\le m^2-2} \subseteq \overline{\mathcal{P}_m}^{\mathrm{Eucl}}$:
   $$d_4 = 14,\quad d_5 = 23,\quad d_6 = 34,\quad d_7 = 47,\quad d_8 = 62,\quad d_9 = 79,$$
   along with the strictly real lower bound $d_{\mathbb{R}}(7) \ge 44$.
4. **Hankel Duality & Sparse Tangent Structure:** Splits the Jacobian at $d_m = m^2-2$ into $J_{\mathrm{old}}$ and $J_{\mathrm{last}}$, proving an explicit universal generator $u = q_3 - g(\rho)q_2 \in K_m$ ($\forall m \ge 5$) and the equivalence $\Delta_m := \det(D) \neq 0 \iff K_m \cap x^3\mathbb{C}[x] = \{0\}$.
5. **Open Conjecture ($m \ge 10$):** Whether $d_m = m^2 - 2$ holds for all $m \ge 4$ remains open for $m \ge 10$.

> **Historical Note on MF-14 ($m = 7$):** Open Problem MF-14 in `ajt60gaibb/OpenProblemsInNLA` (conjectured $d_7 = 42$) was resolved on September 17, 2026 by **Marcus Webb** ($d_7 = 47$), with $d_7 \ge 44$ formalized in Lean by **George Stepaniants**. Our $m=7$ certificate was obtained independently and extended to $m \in \{4,5,6,8,9\}$ alongside the algebraic proof for $m=4$ and the Hankel duality framework.

---

## Repository Contents

- **Paper & Interactive 3D Explorer (`paper/`):**
  - `paper/mf14-polynomial-coverage.pdf` — 12-page manuscript with intuition boxes, step-by-step proofs, and 3D/2D figures.
  - `paper/mf14-polynomial-coverage.tex` — LaTeX source.
  - `paper/interactive_3d_explorer.html` — Offline interactive HTML5 3D visualizer (rotatable $X_4 = V(F_{16})$ hypersurface, $m=7$ torus-scaling error cliff, and 3D Hankel matrix $|H_R|$ for $m=5..9$).
  - `paper/figures/fig1..fig4.{pdf,png}` — Publication-grade 3D and 2D figures.
- **Exact Integer Krawczyk Certificates:**
  - `cert_m4_d14.json`, `cert_m5_d23.json`, `cert_m6_d34.json`, `cert_m7_d43.json`, `cert_m7_d44_real.json`, `cert_m7_d47.json`, `cert_m8_d62.json`, `cert_m9_d79.json`
- **Verification & Audit Scripts:**
  - `verify_mf14_certificate.py` — Zero-dependency Python standard-library big-integer complex ball verifier.
  - `verify_m4_algebraic.py` — SymPy + $\mathbb{F}_{65521}$ proof of $X_4 = V(F_{16})$ and $d_4 = 14$.
  - `demo_approx_deg47.py` — Untruncated 7-multiplication approximations of $\exp(x)$ (deg 47), $\sum (k+1)x^k$ (deg 47), and real $\sum \cos(k+1)x^k$ (deg 44).
  - `independent_m4_check.py`, `independent_m5_m6_audit.py`, `independent_m8_audit.py`, `independent_m9_audit.py` — Independent explicit-DAG high-precision audits.
  - `generate_certificates.py` — Certificate generator.

---

## Quick Verification

### 1. Exact Integer Krawczyk Verification (Python Standard Library Only)
```bash
python3 verify_mf14_certificate.py --check-untruncated \
  cert_m4_d14.json cert_m5_d23.json cert_m6_d34.json \
  cert_m7_d43.json cert_m7_d44_real.json cert_m7_d47.json \
  cert_m8_d62.json cert_m9_d79.json
```

### 2. Pure Algebraic Verification for $m = 4$ ($d_4 = 14$)
```bash
pip install -r requirements.txt
python3 verify_m4_algebraic.py
```

### 3. Untruncated Explicit-DAG Audits
```bash
python3 demo_approx_deg47.py
python3 independent_m4_check.py
python3 independent_m5_m6_audit.py
python3 independent_m8_audit.py
python3 independent_m9_audit.py
```

### 4. Interactive 3D Explorer
Open `paper/interactive_3d_explorer.html` directly in any modern web browser (no server or internet connection required).

---

## Citation & License
**Author:** Nima Sahraneshinsamani
Released under the MIT License (`LICENSE`). If you use these certificates or proofs, please also cite Jarlebring & Lorentzon (2026) and Webb (2026) for the underlying framework and resolution of MF-14.

## Scope of the Hankel criterion

The one-sided rank test is sufficient for full Jacobian rank under the stated old-block codimension and full jet-rank assumptions. Coverage also uses the separately certified contact points. The auxiliary intersection-dimension conclusion requires a nonzero projected product; the degenerate case $R_{m+1}=0$ is included in the corrected manuscript. The exact coverage proofs and eight certificate files are independent of this auxiliary conclusion.

## Additional certificates for m = 10, 11, 12

See [README_m10_m12.md](README_m10_m12.md): `cert_m10_d98.json`, `cert_m11_d119.json` and `cert_m12_d142.json`, verified with the same unchanged exact verifier.

## Additional certificate for m = 13 (d_13 = 167) and independent Reverse-Mode AD verifier

See [README_m13_v2.md](README_m13_v2.md): [`cert_m13_d167.json`](cert_m13_d167.json) (dual-verified `PASS` by both the unchanged `v1` verifier and the independent [`v2/verify_reverse_ad.py`](v2/verify_reverse_ad.py) verifier).
