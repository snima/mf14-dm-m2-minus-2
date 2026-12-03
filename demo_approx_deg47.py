"""Concrete end-to-end 7-multiplication approximation demo using verified certificates.

Constructs explicit 7-multiplication parameters approximating:
1. Degree-47 Taylor polynomial of exp(x) (over C, via cert_m7_d47.json)
2. Non-decaying degree-47 polynomial sum_{k=0}^{47} (k+1) x^k (over C, via cert_m7_d47.json)
3. Real degree-44 polynomial sum_{k=0}^{44} cos(k+1) x^k (purely over R, via cert_m7_d44_real.json)

Evaluates the UNTRUNCATED degree-128 7-multiplication polynomial at 120-digit precision
starting strictly from {1, x} and explicitly counting every multiplication.
"""
import json
import mpmath as mp
from generate_certificates import eval_univ_mp

mp.mp.dps = 1300


def eval_explicit_7mult_untruncated(eps, z, out_scale, real_only=False):
    """Execute explicit 7-mult DAG starting from q0=1, q1=x with rescaling y = eps * x.

    Performs strictly 7 polynomial multiplications (untruncated up to deg 128)
    and returns (p_coeffs_len_129, mult_count).
    """
    m = 7
    mult_count = 0

    def pmul(A, B):
        nonlocal mult_count
        mult_count += 1
        res = [mp.mpf(0) if real_only else mp.mpc(0)] * (len(A) + len(B) - 1)
        for i, ai in enumerate(A):
            if ai == 0:
                continue
            for j, bj in enumerate(B):
                res[i + j] += ai * bj
        return res

    one = mp.mpf(1) if real_only else mp.mpc(1)
    q0 = [one]
    q1 = [mp.mpf(0) if real_only else mp.mpc(0), one]  # x
    y = [mp.mpf(0) if real_only else mp.mpc(0), eps]   # linear combination eps * x

    # Multiplication #1: q2(y) = y * y = (eps*x)^2
    q2 = pmul(y, y)
    # Track q_tilde = [q0, y, q2, q3(y), ..., q8(y)]
    q = [q0, y, q2]
    idx = 0
    for k in range(3, m + 2):  # Multiplications #2..#7
        a = z[idx:idx + k - 1]
        idx += k - 1
        b = z[idx:idx + k - 1]
        idx += k - 1
        deg_prev = max(len(q[j]) for j in range(1, k))
        L = [mp.mpf(0) if real_only else mp.mpc(0)] * deg_prev
        R = [mp.mpf(0) if real_only else mp.mpc(0)] * deg_prev
        for j_idx, j in enumerate(range(1, k)):
            aj = mp.re(a[j_idx]) if real_only else a[j_idx]
            bj = mp.re(b[j_idx]) if real_only else b[j_idx]
            for r, qjr in enumerate(q[j]):
                L[r] += aj * qjr
                R[r] += bj * qjr
        q.append(pmul(L, R))

    c = z[idx:idx + m + 2]
    assert idx + m + 2 == len(z)
    assert mult_count == 7

    p = [mp.mpf(0) if real_only else mp.mpc(0)] * 129
    for i in range(m + 2):
        ci = out_scale * (mp.re(c[i]) if real_only else c[i])
        for r, qir in enumerate(q[i]):
            p[r] += ci * qir
    # Sanity check unused q1: q0 was used with c0, q[1]=y=eps*q1 is linear in x.
    _ = q1
    return p, mult_count


def run_demo_target(cert_path, label, target_coeffs, eps):
    mp.mp.dps = 1300
    with open(cert_path, "r") as f:
        cert = json.load(f)

    m = int(cert["m"])
    d = int(cert["d"])
    real_only = bool(cert["real_only"])
    P = int(cert["P_bits"])
    n_p = int(cert["n_params"])
    free_indices = [int(x) for x in cert["free_indices"]]
    fixed_indices = [int(x) for x in cert["fixed_indices"]]
    assert len(target_coeffs) == d + 1

    scale_inv = mp.ldexp(1, -P)
    z = [mp.mpc(0)] * n_p
    for k_i, g_idx in enumerate(fixed_indices):
        z[g_idx] = mp.mpc(int(cert["fixed_re"][k_i]), int(cert["fixed_im"][k_i])) * scale_inv
    for j, g_idx in enumerate(free_indices):
        z[g_idx] = mp.mpc(int(cert["u0_re"][j]), int(cert["u0_im"][j])) * scale_inv

    gamma_d = target_coeffs[d]
    w_eps = [(target_coeffs[k] / gamma_d) * (eps ** (d - k)) for k in range(d)] + [mp.mpf(1)]

    # Solve p[0..d](u, v) = w(eps) by Newton starting from u0
    N = d + 1
    for it in range(12):
        p_mp, J_mp = eval_univ_mp(m, d, free_indices, z, need_jac=True)
        F_vec = mp.matrix([p_mp[r] - w_eps[r] for r in range(N)])
        res = max(abs(F_vec[r, 0]) for r in range(N))
        if res < mp.mpf("1e-1240"):
            break
        step = mp.lu_solve(J_mp, -F_vec)
        for j, g_idx in enumerate(free_indices):
            val = z[g_idx] + step[j, 0]
            if real_only:
                val = mp.mpc(mp.re(val), 0)
            z[g_idx] = val

    out_scale = gamma_d / (eps ** d)
    if real_only:
        z_exec = [mp.re(val) for val in z]
        assert all(mp.im(val) == 0 for val in z)
    else:
        z_exec = z

    p_full, mult_count = eval_explicit_7mult_untruncated(eps, z_exec, out_scale, real_only=real_only)
    assert mult_count == 7 and len(p_full) == 129

    err_prefix = max(abs(p_full[k] - target_coeffs[k]) for k in range(d + 1))
    err_tail = max(abs(p_full[k]) for k in range(d + 1, 129))
    print(f"=== {label} ({cert_path}, d={d}, real_only={real_only}, eps={mp.nstr(eps, 3)}) ===")
    print(f"  Explicit mult count: {mult_count}, poly length: {len(p_full)}")
    print(f"  max_{{0<=k<={d}}} |c_k - target_k| = {mp.nstr(err_prefix, 4)}")
    print(f"  max_{{{d+1}<=k<=128}} |c_k|           = {mp.nstr(err_tail, 4)}")
    assert err_prefix < mp.mpf("1e-50")
    assert err_tail < mp.mpf("1e-20")


if __name__ == "__main__":
    eps = mp.mpf("1e-25")
    t_exp47 = [mp.mpf(1) / mp.factorial(k) for k in range(48)]
    run_demo_target("cert_m7_d47.json", "exp(x) degree-47 Taylor polynomial (C)", t_exp47, eps)

    t_lin47 = [mp.mpf(k + 1) for k in range(48)]
    run_demo_target("cert_m7_d47.json", "sum_{k=0}^{47} (k+1) x^k (C)", t_lin47, eps)

    t_cos44 = [mp.cos(mp.mpf(k + 1)) for k in range(45)]
    run_demo_target("cert_m7_d44_real.json", "sum_{k=0}^{44} cos(k+1) x^k (PURELY REAL)", t_cos44, eps)
