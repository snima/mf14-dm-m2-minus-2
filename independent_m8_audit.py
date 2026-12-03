"""Independent fresh-code audit of cert_m8_d62.json (m=8, d=62).

Evaluates an explicit 8-multiplication DAG starting from {1, x} (untruncated
up to degree 256, asserting mults == 8 and len(p) == 257), checks the contact
point F(u0) = e_62 and contraction ||I - B * DF(u0)||_inf, and verifies
torus-scaled approximation of sum_{k=0}^{62} (k+1)*x^k with O(eps) tail decay.
"""
import json
import mpmath as mp

mp.mp.dps = 320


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


def eval_explicit_dag_m8(z, eps=mp.mpf(1), scale=mp.mpf(1)):
    one = [mp.mpc(1)]
    y = [mp.mpc(0), mp.mpc(eps)]
    q = [one, y]
    mults = 0
    q.append(pmul(y, y))
    mults += 1
    idx = 0
    for k in range(3, 10):  # m=8 -> k=3..9 (7 more mults, total 8)
        a = z[idx:idx + k - 1]
        idx += k - 1
        b = z[idx:idx + k - 1]
        idx += k - 1
        q.append(pmul(lin(a, q[1:k]), lin(b, q[1:k])))
        mults += 1
    c = z[idx:idx + 10]
    assert mults == 8 and idx + 10 == len(z)
    return lin([scale * ci for ci in c], q), mults


def main():
    with open("cert_m8_d62.json") as f:
        cert = json.load(f)
    m, d = int(cert["m"]), int(cert["d"])
    assert m == 8 and d == 62
    P = int(cert["P_bits"])
    s = mp.ldexp(1, -P)
    n = int(cert["n_params"])
    free = [int(x) for x in cert["free_indices"]]
    fixed = [int(x) for x in cert["fixed_indices"]]
    assert len(free) == 63 and len(free) + len(fixed) == n == 80

    z0 = [mp.mpc(0)] * n
    for k, g in enumerate(fixed):
        z0[g] = mp.mpc(int(cert["fixed_re"][k]), int(cert["fixed_im"][k])) * s
    for j, g in enumerate(free):
        z0[g] = mp.mpc(int(cert["u0_re"][j]), int(cert["u0_im"][j])) * s

    B = mp.matrix(63, 63)
    for i in range(63):
        for j in range(63):
            B[i, j] = mp.mpc(int(cert["B_re"][i][j]), int(cert["B_im"][i][j])) * s

    # 1. Check untruncated contact point p_full at u0
    p0, mults = eval_explicit_dag_m8(z0)
    assert mults == 8 and len(p0) == 257
    err_contact = max(abs(p0[k] - (1 if k == 62 else 0)) for k in range(63))
    print(f"1. Contact check at u0: mults={mults}, len={len(p0)}, max|F(u0)|={mp.nstr(err_contact, 3)}")
    assert err_contact < mp.mpf("1e-90")

    # 2. Check finite-diff Jacobian at u0 and ||I - B*DF(u0)||_inf
    J = mp.matrix(63, 63)
    h = mp.mpf("1e-90")
    for jj, g in enumerate(free):
        zz = list(z0)
        zz[g] += h
        pp, _ = eval_explicit_dag_m8(zz)
        for i in range(63):
            J[i, jj] = (pp[i] - p0[i]) / h
    M = mp.eye(63) - B * J
    m_inf = max(sum(abs(M[i, j]) for j in range(63)) for i in range(63))
    print(f"2. Independent ||I - B*DF(u0)||_inf = {mp.nstr(m_inf, 3)}")
    assert m_inf < mp.mpf("1e-30")

    # 3. Torus-scaled approximation of sum_{k=0}^{62} (k+1)*x^k at eps = 1e-4
    eps = mp.mpf("1e-4")
    target = [mp.mpf(k + 1) for k in range(63)]
    w_eps = [(target[k] / target[62]) * (eps ** (62 - k)) for k in range(62)] + [mp.mpf(1)]
    z = list(z0)
    for _ in range(8):
        p, _ = eval_explicit_dag_m8(z)
        r = [p[k] - w_eps[k] for k in range(63)]
        if max(abs(v) for v in r) < mp.mpf("1e-300"):
            break
        J_eps = mp.matrix(63, 63)
        for jj, g in enumerate(free):
            zz = list(z)
            zz[g] += h
            pp, _ = eval_explicit_dag_m8(zz)
            for i in range(63):
                J_eps[i, jj] = (pp[i] - p[i]) / h
        st = mp.lu_solve(J_eps, -mp.matrix(r))
        for jj, g in enumerate(free):
            z[g] += st[jj]
    scale = target[62] / (eps ** 62)
    p_fin, mults = eval_explicit_dag_m8(z, eps, scale)
    pref_err = max(abs(p_fin[k] - target[k]) for k in range(63))
    tail_max = max(abs(p_fin[k]) for k in range(63, 257))
    print(f"3. Torus approx (eps=1e-4): mults={mults}, len={len(p_fin)}, prefix_err={mp.nstr(pref_err, 3)}, tail_max={mp.nstr(tail_max, 3)}")
    assert pref_err < mp.mpf("1e-40") and tail_max < mp.mpf("1")


if __name__ == "__main__":
    main()
