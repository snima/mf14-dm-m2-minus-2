"""Generate exact dyadic-integer Krawczyk certificates for MF-14 and m=4,5,6,7.

Finds well-conditioned finite parameters z_* where Phi_m(z_*)(x) = x^d + O(x^{d+1})
and rank D(pi_d o Phi_m)(z_*) = d + 1, fixes (n_p - d - 1) variables to exact 2^{-24}
dyadic rationals, refines the remaining (d+1) square system to 130 decimal digits
using mpmath Newton's method, and exports exact integer certificates at 2^{-320} precision.
"""
import json
import math
import time
import numpy as np
from scipy.linalg import qr
import mpmath as mp

P_BITS = 320
R_SHIFT = 100
FIXED_BITS = 24
MP_DPS = 130


def eval_univ_np(m, z):
    """Evaluate universal m-product scheme Phi_m(z) and its full Jacobian in float64/complex128."""
    n_p = len(z)
    q = [np.array([1.0 + 0j]), np.array([0.0 + 0j, 1.0 + 0j]), np.array([0.0 + 0j, 0.0 + 0j, 1.0 + 0j])]
    dq = [[], [], []]
    idx = 0
    for k in range(3, m + 2):
        a_start = idx
        a = z[idx:idx + k - 1]
        idx += k - 1
        b_start = idx
        b = z[idx:idx + k - 1]
        idx += k - 1

        deg_prev = max(len(q[j]) for j in range(1, k))
        L = np.zeros(deg_prev, dtype=np.complex128)
        R = np.zeros(deg_prev, dtype=np.complex128)
        for j_idx, j in enumerate(range(1, k)):
            L[:len(q[j])] += a[j_idx] * q[j]
            R[:len(q[j])] += b[j_idx] * q[j]
        qk = np.convolve(L, R)
        q.append(qk)

        dqk = [np.zeros(len(qk), dtype=np.complex128) for _ in range(idx)]
        for j_idx, j in enumerate(range(1, k)):
            t1 = np.convolve(q[j], R)
            dqk[a_start + j_idx][:len(t1)] += t1
            t2 = np.convolve(L, q[j])
            dqk[b_start + j_idx][:len(t2)] += t2
        for p_idx in range(a_start):
            dL = np.zeros(deg_prev, dtype=np.complex128)
            dR = np.zeros(deg_prev, dtype=np.complex128)
            for j_idx, j in enumerate(range(1, k)):
                if p_idx < len(dq[j]):
                    dL[:len(dq[j][p_idx])] += a[j_idx] * dq[j][p_idx]
                    dR[:len(dq[j][p_idx])] += b[j_idx] * dq[j][p_idx]
            t = np.convolve(dL, R) + np.convolve(L, dR)
            dqk[p_idx][:len(t)] += t
        dq.append(dqk)

    c_start = idx
    c = z[idx:idx + m + 2]
    assert c_start + m + 2 == n_p
    p = np.zeros(2 ** m + 1, dtype=np.complex128)
    J = np.zeros((2 ** m + 1, n_p), dtype=np.complex128)
    for i in range(m + 2):
        p[:len(q[i])] += c[i] * q[i]
        J[:len(q[i]), c_start + i] += q[i]
        for p_idx in range(len(dq[i])):
            J[:len(dq[i][p_idx]), p_idx] += c[i] * dq[i][p_idx]
    return p, J


def well_scaled_init(m, rng, real_only=False):
    """Initialize step-by-step with L2-normalized intermediate polynomials."""
    z = []
    q = [np.array([1.0 + 0j]), np.array([0.0 + 0j, 1.0 + 0j]), np.array([0.0 + 0j, 0.0 + 0j, 1.0 + 0j])]
    for k in range(3, m + 2):
        if real_only:
            a = rng.normal(size=k - 1).astype(np.complex128)
            b = rng.normal(size=k - 1).astype(np.complex128)
        else:
            a = rng.normal(size=k - 1) + 1j * rng.normal(size=k - 1)
            b = rng.normal(size=k - 1) + 1j * rng.normal(size=k - 1)
        deg_prev = max(len(q[j]) for j in range(1, k))
        L = np.zeros(deg_prev, dtype=np.complex128)
        R = np.zeros(deg_prev, dtype=np.complex128)
        for j_idx, j in enumerate(range(1, k)):
            L[:len(q[j])] += a[j_idx] * q[j]
            R[:len(q[j])] += b[j_idx] * q[j]
        nL = np.linalg.norm(L)
        nR = np.linalg.norm(R)
        a /= nL
        b /= nR
        L /= nL
        R /= nR
        qk = np.convolve(L, R)
        nQ = np.linalg.norm(qk)
        sQ = np.sqrt(nQ)
        a /= sQ
        b /= sQ
        qk /= nQ
        q.append(qk)
        z.extend(a)
        z.extend(b)
    if real_only:
        c = rng.normal(size=m + 2).astype(np.complex128)
    else:
        c = rng.normal(size=m + 2) + 1j * rng.normal(size=m + 2)
    z.extend(c)
    return np.array(z, dtype=np.complex128)


def track_homotopy_from(m, d, z_init, rng, real_only=False):
    """Track predictor-corrector homotopy from z_init to pi_d(Phi_m(z)) = e_d."""
    z = z_init.copy()
    p0, _ = eval_univ_np(m, z)
    y0 = p0[:d + 1].copy()
    nrm0 = np.linalg.norm(y0)
    if not np.isfinite(nrm0) or nrm0 < 1e-10:
        return False, z, 1.0, 1e30

    tgt = np.zeros(d + 1, dtype=np.complex128)
    scale = max(abs(y0[d]), nrm0 * 0.05)
    tgt[d] = scale
    if real_only:
        y_mid = rng.normal(size=d + 1) * (nrm0 / np.sqrt(d + 1)) * 0.15
    else:
        y_mid = (rng.normal(size=d + 1) + 1j * rng.normal(size=d + 1)) * (nrm0 / np.sqrt(d + 1)) * 0.18

    def y_of_t(t):
        return (1.0 - t) * y0 + t * tgt + t * (1.0 - t) * y_mid

    def dy_of_t(t):
        return (tgt - y0) + (1.0 - 2.0 * t) * y_mid

    t = 0.0
    dt = 0.04
    steps = 0
    while t < 1.0 - 1e-12 and steps < 900:
        steps += 1
        t_next = min(1.0, t + dt)
        h = t_next - t
        p, J = eval_univ_np(m, z)
        Jd = J[:d + 1, :]
        if not np.all(np.isfinite(Jd)):
            return False, z, 1.0, 1e30
        try:
            if real_only:
                dz_pred = np.linalg.lstsq(Jd.real, (dy_of_t(t) * h).real, rcond=1e-13)[0].astype(np.complex128)
            else:
                dz_pred = np.linalg.lstsq(Jd, dy_of_t(t) * h, rcond=1e-13)[0]
        except Exception:
            return False, z, 1.0, 1e30

        z_try = z + dz_pred
        yt = y_of_t(t_next)
        tol = 1e-10 * max(np.linalg.norm(yt), 1e-8)
        conv = False
        for _ in range(8):
            if np.max(np.abs(z_try)) > 200.0:
                break
            p_try, J_try = eval_univ_np(m, z_try)
            r = p_try[:d + 1] - yt
            if not np.all(np.isfinite(r)):
                break
            if np.linalg.norm(r) < tol:
                conv = True
                break
            try:
                if real_only:
                    dz = np.linalg.lstsq(J_try[:d + 1, :].real, -r.real, rcond=1e-13)[0].astype(np.complex128)
                else:
                    dz = np.linalg.lstsq(J_try[:d + 1, :], -r, rcond=1e-13)[0]
            except Exception:
                break
            z_try = z_try + dz

        if conv:
            z = z_try
            t = t_next
            dt = min(dt * 1.35, 0.12)
        else:
            dt *= 0.5
            if dt < 1e-7:
                return False, z, 1.0, 1e30

    # Polish at t = 1 and rescale c so that p[d] = 1
    for _ in range(15):
        p, J = eval_univ_np(m, z)
        r = p[:d + 1] - tgt
        if np.linalg.norm(r) < 1e-15 * scale:
            break
        if real_only:
            dz = np.linalg.lstsq(J[:d + 1, :].real, -r.real, rcond=1e-13)[0].astype(np.complex128)
        else:
            dz = np.linalg.lstsq(J[:d + 1, :], -r, rcond=1e-13)[0]
        z = z + dz

    p, J = eval_univ_np(m, z)
    if abs(p[d]) < 1e-12:
        return False, z, 1.0, 1e30
    # Rescale output coefficients c_0..c_{m+1} by 1 / p[d] so p[d] == 1.0
    c_start = len(z) - (m + 2)
    z[c_start:] = z[c_start:] / p[d]
    if real_only:
        z = z.real.astype(np.complex128)
    p, J = eval_univ_np(m, z)
    err = float(np.max(np.abs(p[:d + 1] - np.eye(1, d + 1, d)[0])))
    s = np.linalg.svd(J[:d + 1, :], compute_uv=False)
    cond = float(s[0] / max(s[-1], 1e-30))
    return (err < 1e-11 and cond < 1e8), z, err, cond


def find_well_conditioned_hit(m, d, real_only=False):
    """Find a finite well-conditioned solution for (m, d)."""
    if m == 7 and d == 47:
        rng = np.random.default_rng(12345)
        for tr in range(40):
            z0 = well_scaled_init(7, rng, real_only=False)
            ok46, z46, _, cond46 = track_homotopy_from(7, 46, z0, rng, real_only=False)
            if ok46 and cond46 < 1e8:
                for sub in range(8):
                    ok47, z47, err47, cond47 = track_homotopy_from(7, 47, z46, rng, real_only=False)
                    if ok47 and cond47 < 1e7:
                        print(f"  [m=7,d=47] stepped 46->47 try={tr}.{sub}: err={err47:.2e}, cond={cond47:.2e}")
                        return z47
                    if ok47 and cond47 < 1e8:
                        print(f"  [m=7,d=47] stepped 46->47 try={tr}.{sub}: err={err47:.2e}, cond={cond47:.2e}")
                        return z47
        raise RuntimeError("Failed to find well-conditioned (7, 47) hit")

    seed_base = 4000 + 100 * m + d + (500 if real_only else 0)
    rng = np.random.default_rng(seed_base)
    best = None
    max_tries = 30
    for tr in range(max_tries):
        z0 = well_scaled_init(m, rng, real_only=real_only)
        ok, z, err, cond = track_homotopy_from(m, d, z0, rng, real_only=real_only)
        if ok:
            if best is None or cond < best[0]:
                best = (cond, err, z, tr)
            if cond < 5e4:
                print(f"  [m={m},d={d},real={real_only}] try={tr}: err={err:.2e}, cond={cond:.2e}")
                return z
    if best is not None:
        print(f"  [m={m},d={d},real={real_only}] best try={best[3]}: err={best[1]:.2e}, cond={best[0]:.2e}")
        return best[2]
    raise RuntimeError(f"Failed to find hit for m={m}, d={d}, real={real_only}")


def poly_mul_mp_trunc(A, B, max_deg):
    """Exact polynomial convolution in mpmath truncated at degree max_deg."""
    na = min(len(A), max_deg + 1)
    nb = min(len(B), max_deg + 1)
    nc = min(na + nb - 1, max_deg + 1)
    C = [mp.mpc(0)] * nc
    for i in range(na):
        ai = A[i]
        if ai == 0:
            continue
        limit = min(nb, nc - i)
        for j in range(limit):
            C[i + j] += ai * B[j]
    return C


def eval_univ_mp(m, d, free_indices, z_mp, need_jac=True):
    """Evaluate p[0..d] and Jacobian wrt free_indices in high-precision mpmath."""
    q = [
        [mp.mpc(1)],
        [mp.mpc(0), mp.mpc(1)],
        [mp.mpc(0), mp.mpc(0), mp.mpc(1)],
    ]
    free_set = set(free_indices)
    free_pos = {g: col for col, g in enumerate(free_indices)}
    N = len(free_indices)
    dq = [{}, {}, {}]
    idx = 0

    for k in range(3, m + 2):
        a_start = idx
        a = z_mp[idx:idx + k - 1]
        idx += k - 1
        b_start = idx
        b = z_mp[idx:idx + k - 1]
        idx += k - 1

        deg_prev = min(max(len(q[j]) for j in range(1, k)) - 1, d)
        L = [mp.mpc(0)] * (deg_prev + 1)
        R = [mp.mpc(0)] * (deg_prev + 1)
        for j_idx, j in enumerate(range(1, k)):
            qj = q[j]
            lim = min(len(qj), d + 1)
            aj = a[j_idx]
            bj = b[j_idx]
            for r in range(lim):
                L[r] += aj * qj[r]
                R[r] += bj * qj[r]
        qk = poly_mul_mp_trunc(L, R, d)
        q.append(qk)

        if need_jac:
            dqk = {}
            for p_idx in range(idx):
                if p_idx not in free_set:
                    continue
                if a_start <= p_idx < b_start:
                    j = 1 + (p_idx - a_start)
                    dqk[p_idx] = poly_mul_mp_trunc(q[j], R, d)
                elif b_start <= p_idx < idx:
                    j = 1 + (p_idx - b_start)
                    dqk[p_idx] = poly_mul_mp_trunc(L, q[j], d)
                else:
                    dL = [mp.mpc(0)] * (deg_prev + 1)
                    dR = [mp.mpc(0)] * (deg_prev + 1)
                    for j_idx, j in enumerate(range(1, k)):
                        if p_idx in dq[j]:
                            dj = dq[j][p_idx]
                            lim = min(len(dj), d + 1)
                            aj = a[j_idx]
                            bj = b[j_idx]
                            for r in range(lim):
                                dL[r] += aj * dj[r]
                                dR[r] += bj * dj[r]
                    t1 = poly_mul_mp_trunc(dL, R, d)
                    t2 = poly_mul_mp_trunc(L, dR, d)
                    mlen = min(max(len(t1), len(t2)), d + 1)
                    comb = [mp.mpc(0)] * mlen
                    for r in range(len(t1)):
                        comb[r] += t1[r]
                    for r in range(len(t2)):
                        comb[r] += t2[r]
                    dqk[p_idx] = comb
            dq.append(dqk)

    c_start = idx
    c = z_mp[c_start:c_start + m + 2]
    p = [mp.mpc(0)] * (d + 1)
    for i in range(m + 2):
        qi = q[i]
        ci = c[i]
        for r in range(min(len(qi), d + 1)):
            p[r] += ci * qi[r]

    if not need_jac:
        return p, None

    J = mp.zeros(d + 1, N)
    for i in range(m + 2):
        c_global = c_start + i
        if c_global in free_pos:
            col = free_pos[c_global]
            qi = q[i]
            for r in range(min(len(qi), d + 1)):
                J[r, col] += qi[r]
        ci = c[i]
        for p_idx, deriv_poly in dq[i].items():
            col = free_pos[p_idx]
            for r in range(min(len(deriv_poly), d + 1)):
                J[r, col] += ci * deriv_poly[r]
    return p, J


def round_mp_to_int(x_mp, P):
    """Round an mpmath real/complex number to nearest integer multiple of 2^{-P}."""
    scale = mp.ldexp(1, P)
    re_i = int(mp.nint(mp.re(x_mp) * scale))
    im_i = int(mp.nint(mp.im(x_mp) * scale))
    return re_i, im_i


def refine_and_export(m, d, real_only, out_path):
    """Build exact high-precision certificate for (m, d) and save as JSON."""
    t0 = time.time()
    mp.mp.dps = MP_DPS
    print(f"Generating {out_path} (m={m}, d={d}, real_only={real_only})...")
    z_np = find_well_conditioned_hit(m, d, real_only=real_only)
    n_p = len(z_np)
    N = d + 1

    _, J_np = eval_univ_np(m, z_np)
    Jd_np = J_np[:N, :]
    _, _, piv = qr(Jd_np.real if real_only else Jd_np, pivoting=True)
    free_indices = sorted(int(i) for i in piv[:N])
    fixed_indices = [i for i in range(n_p) if i not in set(free_indices)]

    J_sq = Jd_np[:, free_indices]
    cond_sq = float(np.linalg.cond(J_sq))
    print(f"  QR selected {N} free vars, cond(J_free) = {cond_sq:.2e}")

    # Round fixed variables to exact 2^{-FIXED_BITS} dyadic rationals
    for fbits in [FIXED_BITS, 40]:
        scale_f = 1 << fbits
        z_mp = [mp.mpc(0)] * n_p
        fixed_ints_re = []
        fixed_ints_im = []
        dv = np.zeros(len(fixed_indices), dtype=np.complex128)
        for k_i, g_idx in enumerate(fixed_indices):
            r_int = int(round(float(z_np[g_idx].real) * scale_f))
            i_int = 0 if real_only else int(round(float(z_np[g_idx].imag) * scale_f))
            v_exact = mp.mpc(mp.mpf(r_int) / scale_f, mp.mpf(i_int) / scale_f)
            z_mp[g_idx] = v_exact
            fixed_ints_re.append(r_int << (P_BITS - fbits))
            fixed_ints_im.append(i_int << (P_BITS - fbits))
            dv[k_i] = (r_int / scale_f + 1j * (i_int / scale_f)) - z_np[g_idx]

        # First-order tangent correction for u in float64 to absorb rounding of v
        if len(fixed_indices) > 0:
            du = -np.linalg.solve(J_sq, Jd_np[:, fixed_indices] @ dv)
        else:
            du = np.zeros(N, dtype=np.complex128)
        for j, g_idx in enumerate(free_indices):
            uj = z_np[g_idx] + du[j]
            z_mp[g_idx] = mp.mpc(mp.mpf(repr(float(uj.real))), mp.mpf(0) if real_only else mp.mpf(repr(float(uj.imag))))

        # Run Newton iterations in mpmath at dps=130
        converged = False
        for it in range(20):
            p_mp, J_mp = eval_univ_mp(m, d, free_indices, z_mp, need_jac=True)
            F_vec = mp.matrix([p_mp[r] - (mp.mpc(1) if r == d else mp.mpc(0)) for r in range(N)])
            res_max = max(abs(F_vec[r, 0]) for r in range(N))
            if res_max < mp.mpf("1e-105"):
                converged = True
                print(f"  mpmath Newton converged in {it} iters (fixed_bits={fbits}): max|F| = {mp.nstr(res_max, 3)}")
                break
            step = mp.lu_solve(J_mp, -F_vec)
            # Damping check only if residual is large
            alpha = mp.mpf(1)
            z_try = list(z_mp)
            for j, g_idx in enumerate(free_indices):
                val = z_mp[g_idx] + alpha * step[j, 0]
                if real_only:
                    val = mp.mpc(mp.re(val), 0)
                z_try[g_idx] = val
            p_try, _ = eval_univ_mp(m, d, free_indices, z_try, need_jac=False)
            res_try = max(abs(p_try[r] - (mp.mpc(1) if r == d else mp.mpc(0))) for r in range(N))
            while res_try > res_max * mp.mpf("1.5") and alpha > mp.mpf("1e-4"):
                alpha *= mp.mpf("0.5")
                z_try = list(z_mp)
                for j, g_idx in enumerate(free_indices):
                    val = z_mp[g_idx] + alpha * step[j, 0]
                    if real_only:
                        val = mp.mpc(mp.re(val), 0)
                    z_try[g_idx] = val
                p_try, _ = eval_univ_mp(m, d, free_indices, z_try, need_jac=False)
                res_try = max(abs(p_try[r] - (mp.mpc(1) if r == d else mp.mpc(0))) for r in range(N))
            z_mp = z_try

        if converged:
            break
    else:
        raise RuntimeError(f"mpmath Newton failed to converge for m={m}, d={d}")

    # Compute exact dyadic integer representation at scale 2^{-P_BITS}
    p_mp, J_mp = eval_univ_mp(m, d, free_indices, z_mp, need_jac=True)
    B_mp = J_mp ** -1

    u0_re = []
    u0_im = []
    for g_idx in free_indices:
        re_i, im_i = round_mp_to_int(z_mp[g_idx], P_BITS)
        u0_re.append(str(re_i))
        u0_im.append("0" if real_only else str(im_i))

    B_re = []
    B_im = []
    for r in range(N):
        row_re = []
        row_im = []
        for c in range(N):
            re_i, im_i = round_mp_to_int(B_mp[r, c], P_BITS)
            row_re.append(str(re_i))
            row_im.append("0" if real_only else str(im_i))
        B_re.append(row_re)
        B_im.append(row_im)

    cert = {
        "m": m,
        "d": d,
        "real_only": real_only,
        "P_bits": P_BITS,
        "R_shift": R_SHIFT,
        "n_params": n_p,
        "free_indices": free_indices,
        "fixed_indices": fixed_indices,
        "fixed_re": [str(x) for x in fixed_ints_re],
        "fixed_im": ["0" if real_only else str(x) for x in fixed_ints_im],
        "u0_re": u0_re,
        "u0_im": u0_im,
        "B_re": B_re,
        "B_im": B_im,
    }
    with open(out_path, "w") as f:
        json.dump(cert, f, indent=2)
    print(f"  Saved {out_path} in {time.time() - t0:.2f}s (norm(B)_inf ~ {mp.nstr(mp.norm(B_mp, 'inf'), 4)})")


if __name__ == "__main__":
    targets = [
        (4, 14, False, "cert_m4_d14.json"),
        (5, 23, False, "cert_m5_d23.json"),
        (6, 34, False, "cert_m6_d34.json"),
        (7, 43, False, "cert_m7_d43.json"),
        (7, 44, True, "cert_m7_d44_real.json"),
        (7, 47, False, "cert_m7_d47.json"),
    ]
    for m, d, real_only, path in targets:
        refine_and_export(m, d, real_only, path)
