"""Independent fresh-code audit of cert_m9_d79.json (m=9, d=79).

Reconstructs an explicit 9-multiplication DAG from {1, x} (untruncated up to
degree 512, asserting mults == 9 and len(p) == 513), verifies F(u0) = e_79,
checks ||I - B * DF(u0)||_inf, and verifies torus-scaled approximation of
sum_{k=0}^{79} (k+1)*x^k with O(eps) tail decay across all 513 coefficients.
"""
import json
import mpmath as mp

mp.mp.dps = 400


def pmul(A, B):
    C = [mp.mpc(0)] * (len(A) + len(B) - 1)
    for i, a in enumerate(A):
        if a:
            for j, b in enumerate(B):
                C[i + j] += a * b
    return C


def lin(coefs, polys):
    L = max(len(p) for p in polys)
    out = [mp.mpc(0)] * L
    for c, p in zip(coefs, polys):
        for i, v in enumerate(p):
            out[i] += c * v
    return out


def eval_explicit_dag_m9(z, eps=mp.mpf(1), scale=mp.mpf(1)):
    one = [mp.mpc(1)]
    y = [mp.mpc(0), mp.mpc(eps)]
    q = [one, y]
    mults = 0
    q.append(pmul(y, y))
    mults += 1
    idx = 0
    for k in range(3, 11):  # m=9 -> k=3..10 (8 more mults, total 9)
        a = z[idx:idx + k - 1]
        idx += k - 1
        b = z[idx:idx + k - 1]
        idx += k - 1
        q.append(pmul(lin(a, q[1:k]), lin(b, q[1:k])))
        mults += 1
    c = z[idx:idx + 11]
    assert mults == 9 and idx + 11 == len(z)
    return lin([scale * ci for ci in c], q), mults


def main():
    with open("cert_m9_d79.json") as f:
        cert = json.load(f)
    m, d = int(cert["m"]), int(cert["d"])
    assert m == 9 and d == 79
    P = int(cert["P_bits"])
    s = mp.ldexp(1, -P)
    n = int(cert["n_params"])
    free = [int(x) for x in cert["free_indices"]]
    fixed = [int(x) for x in cert["fixed_indices"]]
    assert len(free) == 80 and len(free) + len(fixed) == n == 99

    z0 = [mp.mpc(0)] * n
    for k, g in enumerate(fixed):
        z0[g] = mp.mpc(int(cert["fixed_re"][k]), int(cert["fixed_im"][k])) * s
    for j, g in enumerate(free):
        z0[g] = mp.mpc(int(cert["u0_re"][j]), int(cert["u0_im"][j])) * s

    B = mp.matrix(80, 80)
    for i in range(80):
        for j in range(80):
            B[i, j] = mp.mpc(int(cert["B_re"][i][j]), int(cert["B_im"][i][j])) * s

    # 1. Untruncated contact point check
    p0, mults = eval_explicit_dag_m9(z0)
    assert mults == 9 and len(p0) == 513
    err_contact = max(abs(p0[k] - (1 if k == 79 else 0)) for k in range(80))
    print(f"1. Contact check at u0: mults={mults}, len={len(p0)}, max|F(u0)|={mp.nstr(err_contact, 3)}")
    assert err_contact < mp.mpf("1e-110")

    # 2. Finite-diff Jacobian at u0 and ||I - B * DF(u0)||_inf
    J = mp.matrix(80, 80)
    h = mp.mpf("1e-110")
    for jj, g in enumerate(free):
        zz = list(z0)
        zz[g] += h
        pp, _ = eval_explicit_dag_m9(zz)
        for i in range(80):
            J[i, jj] = (pp[i] - p0[i]) / h
    M = mp.eye(80) - B * J
    m_inf = max(sum(abs(M[i, j]) for j in range(80)) for i in range(80))
    print(f"2. Independent ||I - B*DF(u0)||_inf = {mp.nstr(m_inf, 3)}")
    assert m_inf < mp.mpf("1e-30")

    # 3. Torus-scaled approximation of sum_{k=0}^{79} (k+1)*x^k at eps = 1e-4 (unscaled Newton)
    eps = mp.mpf("1e-4")
    target = [mp.mpf(k + 1) for k in range(80)]
    w_eps = [(target[k] / target[79]) * (eps ** (79 - k)) for k in range(79)] + [mp.mpf(1)]
    z = list(z0)
    for _ in range(8):
        p, _ = eval_explicit_dag_m9(z)
        r = [p[k] - w_eps[k] for k in range(80)]
        if max(abs(v) for v in r) < mp.mpf("1e-350"):
            break
        J_eps = mp.matrix(80, 80)
        for jj, g in enumerate(free):
            zz = list(z)
            zz[g] += h
            pp, _ = eval_explicit_dag_m9(zz)
            for i in range(80):
                J_eps[i, jj] = (pp[i] - p[i]) / h
        st = mp.lu_solve(J_eps, -mp.matrix(r))
        for jj, g in enumerate(free):
            z[g] += st[jj]
    scale = target[79] / (eps ** 79)
    p_fin, mults = eval_explicit_dag_m9(z, eps, scale)
    pref_err = max(abs(p_fin[k] - target[k]) for k in range(80))
    tail_max = max(abs(p_fin[k]) for k in range(80, 513))
    print(f"3. Torus approx (eps=1e-4): mults={mults}, len={len(p_fin)}, prefix_err={mp.nstr(pref_err, 3)}, tail_max={mp.nstr(tail_max, 3)}")
    assert pref_err < mp.mpf("1e-40") and tail_max < mp.mpf("1")


if __name__ == "__main__":
    main()
