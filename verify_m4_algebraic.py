"""Independent exact algebraic & modular verification of X_4 = V(F_16) and d_4 = 14.

Verifies:
1. Symbolic identity: for P = A*M3^2 + B*M3 + C where M3 has degree 8, B in W,
   C in W*W + W, and W = span{1, x, M1, M2} (deg M1=2, deg M2=4), the formal
   Laurent series of sqrt(P(x)) at x = infinity has zero x^{-1} coefficient,
   meaning F_16(c_7..c_16) === 0 identically.
2. Exact formula of F_16(c_7..c_16), degree 1 in c_7 with leading coeff c_16^8/2,
   and F_16|_{c_16=0} = (715/65536) * c_15^9 (proving irreducibility by Gauss's Lemma).
3. Independent 34-parameter 4-multiplication DAG evaluation over GF(65521):
   exhibits an explicit 16x16 nonzero Jacobian minor (certifying rank >= 16 = dim X_4)
   and verifies F_16(c) == 0 mod 65521 on 50 random 4-multiplication circuits.
"""
import random
import sympy as sp

P_MOD = 65521


def verify_symbolic_f16():
    x, t = sp.symbols("x t")
    # Generic M1 (deg 2), M2 (deg 4)
    m10, m11, m12 = sp.symbols("m10 m11 m12")
    m20, m21, m22, m23, m24 = sp.symbols("m20 m21 m22 m23 m24")
    M1 = m12 * x**2 + m11 * x + m10
    M2 = m24 * x**4 + m23 * x**3 + m22 * x**2 + m21 * x + m20

    # Generic factors in W = span{1, x, M1, M2}
    u0, u1, u2, u3 = sp.symbols("u0 u1 u2 u3")
    v0, v1, v2, v3 = sp.symbols("v0 v1 v2 v3")
    M3 = sp.expand((u0 + u1 * x + u2 * M1 + u3 * M2) * (v0 + v1 * x + v2 * M1 + v3 * M2))

    # Generic 4th mult: (a*M3 + f)*(b*M3 + g) + linear combo
    a, b, lam, mu = sp.symbols("a b lam mu")
    f0, f1, f2, f3 = sp.symbols("f0 f1 f2 f3")
    g0, g1, g2, g3 = sp.symbols("g0 g1 g2 g3")
    h0, h1, h2, h3 = sp.symbols("h0 h1 h2 h3")
    f = f0 + f1 * x + f2 * M1 + f3 * M2
    g = g0 + g1 * x + g2 * M1 + g3 * M2
    h = h0 + h1 * x + h2 * M1 + h3 * M2
    P_expr = sp.expand(lam * (a * M3 + f) * (b * M3 + g) + mu * M3 + h)

    # Check structural theorem: Q = sqrt(A)*M3 + B/(2*sqrt(A)), E = C - B^2/(4*A)
    A = lam * a * b
    B = lam * (a * g + b * f) + mu
    C = lam * f * g + h
    # Check that top two coeffs (x^8, x^7) of E are proportional to (x^8, x^7) of M3!
    # Equivalently, [x^8]E * [x^7]M3 - [x^7]E * [x^8]M3 == 0 identically!
    E_num = sp.Poly(sp.expand(4 * A * C - B**2), x)
    M3_poly = sp.Poly(M3, x)
    det_top2 = sp.expand(
        E_num.coeff_monomial(x**8) * M3_poly.coeff_monomial(x**7)
        - E_num.coeff_monomial(x**7) * M3_poly.coeff_monomial(x**8)
    )
    assert det_top2 == 0, f"Top-2 proportionality failed: {det_top2}"
    print("[PASS] Symbolic structural identity: [x^8, x^7] of E proportional to M3 (det = 0 identically).")

    # Verify exact F_16 formula and Gauss's Lemma irreducibility
    c = [sp.Symbol(f"c{k}") for k in range(17)]
    ser = sp.series(sp.sqrt(1 + sum((c[16 - j] / c[16]) * t**j for j in range(1, 10))), t, 0, 10).removeO()
    F16 = sp.expand(c[16] ** 9 * sp.Poly(ser, t).coeff_monomial(t**9))
    dc7 = sp.expand(sp.diff(F16, c[7]))
    dc7_2 = sp.expand(sp.diff(F16, c[7], 2))
    f16_c16_0 = sp.expand(F16.subs(c[16], 0))
    assert dc7 == c[16] ** 8 / 2
    assert dc7_2 == 0
    assert f16_c16_0 == sp.Rational(715, 65536) * c[15] ** 9
    print("[PASS] Symbolic F_16: linear in c_7 (coeff c_16^8/2), F_16|_{c_16=0} = (715/65536)*c_15^9.")
    return F16, c


def poly_mul_mod(A, B, mod):
    C = [0] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        if a:
            for j, b in enumerate(B):
                C[i + j] = (C[i + j] + a * b) % mod
    return C


def poly_add_mod(A, B, mod):
    n = max(len(A), len(B))
    C = [0] * n
    for i, a in enumerate(A):
        C[i] = (C[i] + a) % mod
    for i, b in enumerate(B):
        C[i] = (C[i] + b) % mod
    return C


def eval_34param_mod(params, mod=P_MOD):
    """Independent 34-parameter 4-multiplication DAG over GF(mod) with Jacobian."""
    assert len(params) == 34
    # M0=1 (len 1), M1_in=x (len 2)
    q = [[1], [0, 1]]
    dq = [[], []]
    idx = 0
    for k in range(2, 6):  # 4 multiplications -> q[2..5]
        m_prev = len(q)
        a = params[idx:idx + m_prev]
        b = params[idx + m_prev:idx + 2 * m_prev]
        a_start = idx
        b_start = idx + m_prev
        idx += 2 * m_prev
        L = [0]
        R = [0]
        for j in range(m_prev):
            L = poly_add_mod(L, [(a[j] * v) % mod for v in q[j]], mod)
            R = poly_add_mod(R, [(b[j] * v) % mod for v in q[j]], mod)
        qk = poly_mul_mod(L, R, mod)
        q.append(qk)

        dqk = [[0] * len(qk) for _ in range(idx)]
        for j in range(m_prev):
            t1 = poly_mul_mod(q[j], R, mod)
            for r, v in enumerate(t1):
                dqk[a_start + j][r] = (dqk[a_start + j][r] + v) % mod
            t2 = poly_mul_mod(L, q[j], mod)
            for r, v in enumerate(t2):
                dqk[b_start + j][r] = (dqk[b_start + j][r] + v) % mod
        for p_idx in range(a_start):
            dL = [0]
            dR = [0]
            for j in range(m_prev):
                if p_idx < len(dq[j]):
                    dL = poly_add_mod(dL, [(a[j] * v) % mod for v in dq[j][p_idx]], mod)
                    dR = poly_add_mod(dR, [(b[j] * v) % mod for v in dq[j][p_idx]], mod)
            t = poly_add_mod(poly_mul_mod(dL, R, mod), poly_mul_mod(L, dR, mod), mod)
            for r, v in enumerate(t):
                dqk[p_idx][r] = (dqk[p_idx][r] + v) % mod
        dq.append(dqk)

    c_start = idx
    c_vals = params[c_start:c_start + 6]
    assert idx + 6 == 34
    p = [0] * 17
    J = [[0] * 34 for _ in range(17)]
    for i in range(6):
        for r, v in enumerate(q[i]):
            p[r] = (p[r] + c_vals[i] * v) % mod
            J[r][c_start + i] = (J[r][c_start + i] + v) % mod
        for p_idx in range(len(dq[i])):
            for r, v in enumerate(dq[i][p_idx]):
                J[r][p_idx] = (J[r][p_idx] + c_vals[i] * v) % mod
    return p, J


def det_mod(mat, mod=P_MOD):
    n = len(mat)
    A = [row[:] for row in mat]
    det = 1
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if A[r][col] % mod != 0:
                piv = r
                break
        if piv == -1:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = (-det) % mod
        pv = A[col][col] % mod
        det = (det * pv) % mod
        inv = pow(pv, mod - 2, mod)
        for r in range(col + 1, n):
            if A[r][col] % mod != 0:
                fac = (A[r][col] * inv) % mod
                for c in range(col, n):
                    A[r][c] = (A[r][c] - fac * A[col][c]) % mod
    return det


def verify_gf_and_50_samples(F16, c_syms):
    F16_num = sp.Poly(sp.expand(65536 * F16), *[c_syms[k] for k in range(7, 17)])
    rng = random.Random(2026)

    # Check F_16(c) == 0 mod 65521 on 50 random 34-param circuits
    for _ in range(50):
        params = [rng.randint(1, P_MOD - 1) for _ in range(34)]
        p, _ = eval_34param_mod(params, P_MOD)
        val = 0
        for monom, coeff in F16_num.terms():
            term = int(coeff) % P_MOD
            for idx_k, exp in enumerate(monom):
                if exp:
                    term = (term * pow(p[7 + idx_k], exp, P_MOD)) % P_MOD
            val = (val + term) % P_MOD
        assert val == 0, f"F16 != 0 on sample: {val}"
    print("[PASS] F_16(c) == 0 mod 65521 on 50/50 random 34-parameter 4-multiplication circuits.")

    # Exhibit explicit 16x16 nonzero minor mod 65521
    params = [rng.randint(1, P_MOD - 1) for _ in range(34)]
    _, J = eval_34param_mod(params, P_MOD)
    # Find 16 pivot columns on rows [0..6, 8..16] (16 rows)
    rows = [r for r in range(17) if r != 7]
    piv_cols = []
    cur = []
    for col in range(34):
        cand = piv_cols + [col]
        # check rank via row echelon on transpose? Simpler: pick first 16 independent cols
        A = [[J[r][c] for c in cand] for r in rows]
        # Gaussian elimination on A (16 x len(cand))
        rk = 0
        for cc in range(len(cand)):
            piv = -1
            for r in range(rk, 16):
                if A[r][cc] % P_MOD != 0:
                    piv = r
                    break
            if piv == -1:
                continue
            A[rk], A[piv] = A[piv], A[rk]
            inv = pow(A[rk][cc], P_MOD - 2, P_MOD)
            for r in range(rk + 1, 16):
                fac = (A[r][cc] * inv) % P_MOD
                for c2 in range(cc, len(cand)):
                    A[r][c2] = (A[r][c2] - fac * A[rk][c2]) % P_MOD
            rk += 1
        if rk == len(cand):
            piv_cols = cand
            if len(piv_cols) == 16:
                break
    sub = [[J[r][c] for c in piv_cols] for r in rows]
    d = det_mod(sub, P_MOD)
    assert d != 0
    print(f"[PASS] Explicit 16x16 Jacobian minor mod {P_MOD}: det = {d} != 0 (cols={piv_cols}).")


if __name__ == "__main__":
    F16, c_syms = verify_symbolic_f16()
    verify_gf_and_50_samples(F16, c_syms)
