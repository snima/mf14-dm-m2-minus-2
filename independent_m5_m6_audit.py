"""Independent fresh-code verification for m=5 (d=23) and m=6 (d=34).

Uses an independent explicit DAG evaluator (zero shared evaluation code with
generate_certificates.py or verify_mf14_certificate.py), explicitly counts
multiplications (mults == m), and checks O(eps) tail decay as eps -> 0.
"""
import json
import mpmath as mp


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


def eval_explicit_dag(m, z, eps, scale):
    one = [mp.mpc(1)]
    y = [mp.mpc(0), mp.mpc(eps)]
    q = [one, y]
    mults = 0
    q2 = pmul(y, y)
    mults += 1
    q.append(q2)
    idx = 0
    for k in range(3, m + 2):
        a = z[idx:idx + k - 1]
        idx += k - 1
        b = z[idx:idx + k - 1]
        idx += k - 1
        L = lin(a, q[1:k])
        R = lin(b, q[1:k])
        q.append(pmul(L, R))
        mults += 1
    c = z[idx:idx + m + 2]
    assert mults == m and idx + m + 2 == len(z)
    return lin([scale * ci for ci in c], q), mults


def audit_cert(cert_path, dps):
    mp.mp.dps = dps
    with open(cert_path, "r") as f:
        cert = json.load(f)
    m = int(cert["m"])
    d = int(cert["d"])
    P = int(cert["P_bits"])
    s = mp.ldexp(1, -P)
    n = int(cert["n_params"])
    free = [int(x) for x in cert["free_indices"]]
    fixed = [int(x) for x in cert["fixed_indices"]]

    z0 = [mp.mpc(0)] * n
    for k, g in enumerate(fixed):
        z0[g] = mp.mpc(int(cert["fixed_re"][k]), int(cert["fixed_im"][k])) * s
    for j, g in enumerate(free):
        z0[g] = mp.mpc(int(cert["u0_re"][j]), int(cert["u0_im"][j])) * s

    target = [mp.mpf(k + 1) for k in range(d + 1)]
    print(f"=== Independent Audit: {cert_path} (m={m}, d={d}, dps={dps}) ===")
    for eps in [mp.mpf("1e-3"), mp.mpf("1e-6"), mp.mpf("1e-9")]:
        z = list(z0)
        scale = target[d] / (eps ** d)

        def F(zz):
            p, _ = eval_explicit_dag(m, zz, eps, scale)
            return [p[k] - target[k] for k in range(d + 1)]

        # Analytic-free central/forward finite-diff Newton in mpmath
        h_step = mp.mpf("1e-60")
        for _ in range(12):
            r = F(z)
            if max(abs(v) for v in r) < mp.mpf("1e-40"):
                break
            J = mp.matrix(d + 1, d + 1)
            for jj, g in enumerate(free):
                zz = list(z)
                zz[g] += h_step
                rr = F(zz)
                for i in range(d + 1):
                    J[i, jj] = (rr[i] - r[i]) / h_step
            st = mp.lu_solve(J, -mp.matrix(r))
            for jj, g in enumerate(free):
                z[g] += st[jj]

        p, mults = eval_explicit_dag(m, z, eps, scale)
        assert mults == m and len(p) == 2**m + 1
        prefix_err = max(abs(p[k] - target[k]) for k in range(d + 1))
        tail_max = max(abs(p[k]) for k in range(d + 1, 2**m + 1))
        print(
            f"  eps={mp.nstr(eps, 2)}: mults={mults}, len={len(p)}, "
            f"prefix_err={mp.nstr(prefix_err, 3)}, tail_max={mp.nstr(tail_max, 3)}"
        )
        assert prefix_err < mp.mpf("1e-30")
        assert tail_max < mp.mpf("100") * eps


if __name__ == "__main__":
    audit_cert("cert_m5_d23.json", dps=320)
    audit_cert("cert_m6_d34.json", dps=450)
