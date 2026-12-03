"""Zero-dependency exact integer-ball Krawczyk verifier for MF-14 certificates.

Uses ONLY Python standard library modules (argparse, json, math, sys, time).
All verified quantities are represented as exact complex balls (re, im, rad)
with Python arbitrary-precision integers scaled by 2^{-P}, ensuring zero
floating-point trust in the mathematical proof.
"""
import argparse
import json
import math
import sys
import time


class Ball:
    """Complex interval ball: {z in C : |z - (re + i*im)*2^{-P}| <= rad*2^{-P}}."""

    __slots__ = ("re", "im", "rad")

    def __init__(self, re: int, im: int, rad: int = 0):
        self.re = re
        self.im = im
        self.rad = rad

    def abs_ub(self) -> int:
        """Exact integer upper bound on |z| * 2^P."""
        if self.re == 0 and self.im == 0:
            return self.rad
        mag = math.isqrt(self.re * self.re + self.im * self.im) + 1
        return mag + self.rad


def ball_add(a: Ball, b: Ball) -> Ball:
    return Ball(a.re + b.re, a.im + b.im, a.rad + b.rad)


def ball_sub(a: Ball, b: Ball) -> Ball:
    return Ball(a.re - b.re, a.im - b.im, a.rad + b.rad)


def ball_neg(a: Ball) -> Ball:
    return Ball(-a.re, -a.im, a.rad)


def ball_mul(a: Ball, b: Ball, P: int, mask: int) -> Ball:
    """Rigorous complex ball multiplication with shift by P bits."""
    a_re, a_im, a_rad = a.re, a.im, a.rad
    b_re, b_im, b_rad = b.re, b.im, b.rad
    if a_re == 0 and a_im == 0 and a_rad == 0:
        return Ball(0, 0, 0)
    if b_re == 0 and b_im == 0 and b_rad == 0:
        return Ball(0, 0, 0)

    c_re = a_re * b_re - a_im * b_im
    c_im = a_re * b_im + a_im * b_re
    q_re = c_re >> P
    q_im = c_im >> P

    # Center truncation error: 0 <= c - (q << P) < 2^P on each component,
    # so Euclidean distance in units of 2^{-2P} is < sqrt(2) * 2^P < 2 * 2^P.
    # If both remainders are zero, center error is literally 0.
    center_err = 0 if ((c_re & mask) == 0 and (c_im & mask) == 0) else 2

    if a_rad == 0 and b_rad == 0:
        return Ball(q_re, q_im, center_err)

    M_a = 0 if (a_re == 0 and a_im == 0) else (math.isqrt(a_re * a_re + a_im * a_im) + 1)
    M_b = 0 if (b_re == 0 and b_im == 0) else (math.isqrt(b_re * b_re + b_im * b_im) + 1)
    err_2P = M_b * a_rad + M_a * b_rad + a_rad * b_rad
    rad_out = ((err_2P + mask) >> P) + center_err
    return Ball(q_re, q_im, rad_out)


def poly_mul_balls(A, B, max_deg, P: int, mask: int, zero: Ball):
    """Convolve two polynomial lists of Balls; if max_deg is not None, truncate at max_deg."""
    na = len(A) if max_deg is None else min(len(A), max_deg + 1)
    nb = len(B) if max_deg is None else min(len(B), max_deg + 1)
    nc = na + nb - 1
    if max_deg is not None:
        nc = min(nc, max_deg + 1)
    re_acc = [0] * nc
    im_acc = [0] * nc
    rad_acc = [0] * nc
    for i in range(na):
        ai = A[i]
        if ai.re == 0 and ai.im == 0 and ai.rad == 0:
            continue
        lim = min(nb, nc - i)
        for j in range(lim):
            bj = B[j]
            prod = ball_mul(ai, bj, P, mask)
            k = i + j
            re_acc[k] += prod.re
            im_acc[k] += prod.im
            rad_acc[k] += prod.rad
    return [Ball(re_acc[k], im_acc[k], rad_acc[k]) for k in range(nc)]


def eval_univ_balls(m: int, d: int, free_indices, z_balls, P: int, need_jac: bool, truncate: bool = True):
    """Evaluate Phi_m and optionally D(pi_d o Phi_m) wrt free_indices in exact Ball arithmetic."""
    one_int = 1 << P
    mask = one_int - 1
    zero = Ball(0, 0, 0)
    one = Ball(one_int, 0, 0)
    max_deg = d if truncate else None

    q = [[one], [zero, one], [zero, zero, one]]
    free_set = set(free_indices)
    free_pos = {g: col for col, g in enumerate(free_indices)}
    N = len(free_indices)
    dq = [{}, {}, {}]
    idx = 0

    for k in range(3, m + 2):
        a_start = idx
        a = z_balls[idx:idx + k - 1]
        idx += k - 1
        b_start = idx
        b = z_balls[idx:idx + k - 1]
        idx += k - 1

        deg_prev = max(len(q[j]) for j in range(1, k)) - 1
        if max_deg is not None:
            deg_prev = min(deg_prev, max_deg)

        L_re = [0] * (deg_prev + 1)
        L_im = [0] * (deg_prev + 1)
        L_rad = [0] * (deg_prev + 1)
        R_re = [0] * (deg_prev + 1)
        R_im = [0] * (deg_prev + 1)
        R_rad = [0] * (deg_prev + 1)
        for j_idx, j in enumerate(range(1, k)):
            qj = q[j]
            lim = min(len(qj), deg_prev + 1)
            aj = a[j_idx]
            bj = b[j_idx]
            for r in range(lim):
                pa = ball_mul(aj, qj[r], P, mask)
                L_re[r] += pa.re
                L_im[r] += pa.im
                L_rad[r] += pa.rad
                pb = ball_mul(bj, qj[r], P, mask)
                R_re[r] += pb.re
                R_im[r] += pb.im
                R_rad[r] += pb.rad
        L = [Ball(L_re[r], L_im[r], L_rad[r]) for r in range(deg_prev + 1)]
        R = [Ball(R_re[r], R_im[r], R_rad[r]) for r in range(deg_prev + 1)]
        qk = poly_mul_balls(L, R, max_deg, P, mask, zero)
        q.append(qk)

        if need_jac:
            dqk = {}
            for p_idx in range(idx):
                if p_idx not in free_set:
                    continue
                if a_start <= p_idx < b_start:
                    j = 1 + (p_idx - a_start)
                    dqk[p_idx] = poly_mul_balls(q[j], R, max_deg, P, mask, zero)
                elif b_start <= p_idx < idx:
                    j = 1 + (p_idx - b_start)
                    dqk[p_idx] = poly_mul_balls(L, q[j], max_deg, P, mask, zero)
                else:
                    dL_re = [0] * (deg_prev + 1)
                    dL_im = [0] * (deg_prev + 1)
                    dL_rad = [0] * (deg_prev + 1)
                    dR_re = [0] * (deg_prev + 1)
                    dR_im = [0] * (deg_prev + 1)
                    dR_rad = [0] * (deg_prev + 1)
                    for j_idx, j in enumerate(range(1, k)):
                        if p_idx in dq[j]:
                            dj = dq[j][p_idx]
                            lim = min(len(dj), deg_prev + 1)
                            aj = a[j_idx]
                            bj = b[j_idx]
                            for r in range(lim):
                                pa = ball_mul(aj, dj[r], P, mask)
                                dL_re[r] += pa.re
                                dL_im[r] += pa.im
                                dL_rad[r] += pa.rad
                                pb = ball_mul(bj, dj[r], P, mask)
                                dR_re[r] += pb.re
                                dR_im[r] += pb.im
                                dR_rad[r] += pb.rad
                    dL = [Ball(dL_re[r], dL_im[r], dL_rad[r]) for r in range(deg_prev + 1)]
                    dR = [Ball(dR_re[r], dR_im[r], dR_rad[r]) for r in range(deg_prev + 1)]
                    t1 = poly_mul_balls(dL, R, max_deg, P, mask, zero)
                    t2 = poly_mul_balls(L, dR, max_deg, P, mask, zero)
                    mlen = max(len(t1), len(t2))
                    if max_deg is not None:
                        mlen = min(mlen, max_deg + 1)
                    comb = []
                    for r in range(mlen):
                        b1 = t1[r] if r < len(t1) else zero
                        b2 = t2[r] if r < len(t2) else zero
                        comb.append(ball_add(b1, b2))
                    dqk[p_idx] = comb
            dq.append(dqk)

    c_start = idx
    c = z_balls[c_start:c_start + m + 2]
    p_re = [0] * (d + 1)
    p_im = [0] * (d + 1)
    p_rad = [0] * (d + 1)
    for i in range(m + 2):
        qi = q[i]
        ci = c[i]
        for r in range(min(len(qi), d + 1)):
            pc = ball_mul(ci, qi[r], P, mask)
            p_re[r] += pc.re
            p_im[r] += pc.im
            p_rad[r] += pc.rad
    p = [Ball(p_re[r], p_im[r], p_rad[r]) for r in range(d + 1)]

    if not need_jac:
        return p, None

    J_re = [[0] * N for _ in range(d + 1)]
    J_im = [[0] * N for _ in range(d + 1)]
    J_rad = [[0] * N for _ in range(d + 1)]
    for i in range(m + 2):
        c_global = c_start + i
        if c_global in free_pos:
            col = free_pos[c_global]
            qi = q[i]
            for r in range(min(len(qi), d + 1)):
                J_re[r][col] += qi[r].re
                J_im[r][col] += qi[r].im
                J_rad[r][col] += qi[r].rad
        ci = c[i]
        for p_idx, deriv_poly in dq[i].items():
            col = free_pos[p_idx]
            for r in range(min(len(deriv_poly), d + 1)):
                pd = ball_mul(ci, deriv_poly[r], P, mask)
                J_re[r][col] += pd.re
                J_im[r][col] += pd.im
                J_rad[r][col] += pd.rad
    J = [[Ball(J_re[r][c_i], J_im[r][c_i], J_rad[r][c_i]) for c_i in range(N)] for r in range(d + 1)]
    return p, J


def _expected_n_params(m: int) -> int:
    return sum(2 * (k - 1) for k in range(3, m + 2)) + (m + 2)


def verify_certificate(path: str, check_untruncated: bool = False) -> bool:
    """Strictly verify a Krawczyk certificate in pure big-integer Ball arithmetic."""
    t0 = time.time()
    with open(path, "r") as f:
        cert = json.load(f)

    m = int(cert["m"])
    d = int(cert["d"])
    real_only = bool(cert["real_only"])
    P = int(cert["P_bits"])
    R_shift = int(cert["R_shift"])
    n_p = int(cert["n_params"])
    free_indices = [int(x) for x in cert["free_indices"]]
    fixed_indices = [int(x) for x in cert["fixed_indices"]]

    if n_p != _expected_n_params(m):
        raise AssertionError(f"n_params mismatch: {n_p} != {_expected_n_params(m)}")
    if len(free_indices) != d + 1:
        raise AssertionError(f"Expected d+1={d+1} free indices, got {len(free_indices)}")
    if len(free_indices) + len(fixed_indices) != n_p:
        raise AssertionError("Partition size mismatch")
    if set(free_indices) & set(fixed_indices):
        raise AssertionError("free_indices and fixed_indices overlap")
    if set(free_indices) | set(fixed_indices) != set(range(n_p)):
        raise AssertionError("free_indices U fixed_indices != {0..n_p-1}")

    N = d + 1
    one_int = 1 << P
    mask = one_int - 1
    R_int = 1 << (P - R_shift)

    fixed_re = [int(x) for x in cert["fixed_re"]]
    fixed_im = [int(x) for x in cert["fixed_im"]]
    u0_re = [int(x) for x in cert["u0_re"]]
    u0_im = [int(x) for x in cert["u0_im"]]
    B_re = [[int(x) for x in row] for row in cert["B_re"]]
    B_im = [[int(x) for x in row] for row in cert["B_im"]]

    if real_only:
        if any(x != 0 for x in fixed_im) or any(x != 0 for x in u0_im):
            raise AssertionError("real_only=True but nonzero imaginary part in parameters")
        if any(x != 0 for row in B_im for x in row):
            raise AssertionError("real_only=True but nonzero imaginary part in B")

    # 1. Point evaluation F(u0) = p[0..d](u0, v) - e_d (with rad=0 inputs)
    z_point = [None] * n_p
    for k_i, g_idx in enumerate(fixed_indices):
        z_point[g_idx] = Ball(fixed_re[k_i], fixed_im[k_i], 0)
    for j, g_idx in enumerate(free_indices):
        z_point[g_idx] = Ball(u0_re[j], u0_im[j], 0)

    p_balls, _ = eval_univ_balls(m, d, free_indices, z_point, P, need_jac=False, truncate=True)
    F_balls = [
        ball_sub(p_balls[r], Ball(one_int, 0, 0)) if r == d else p_balls[r]
        for r in range(N)
    ]

    # Compute eta = ||B * F(u0)||_inf (exact integer upper bound in units of 2^{-P})
    eta = 0
    for i in range(N):
        acc_re = 0
        acc_im = 0
        acc_rad = 0
        for j in range(N):
            prod = ball_mul(Ball(B_re[i][j], B_im[i][j], 0), F_balls[j], P, mask)
            acc_re += prod.re
            acc_im += prod.im
            acc_rad += prod.rad
        val = Ball(acc_re, acc_im, acc_rad).abs_ub()
        if val > eta:
            eta = val

    # 2. Polydisk evaluation J_balls = DF(Omega) with rad = R_int on all free coordinates
    z_poly = [None] * n_p
    for k_i, g_idx in enumerate(fixed_indices):
        z_poly[g_idx] = Ball(fixed_re[k_i], fixed_im[k_i], 0)
    for j, g_idx in enumerate(free_indices):
        z_poly[g_idx] = Ball(u0_re[j], u0_im[j], R_int)

    _, J_balls = eval_univ_balls(m, d, free_indices, z_poly, P, need_jac=True, truncate=True)

    if check_untruncated:
        p_full, J_full = eval_univ_balls(m, d, free_indices, z_poly, P, need_jac=True, truncate=False)
        for r in range(N):
            for c_i in range(N):
                b1, b2 = J_balls[r][c_i], J_full[r][c_i]
                assert (b1.re, b1.im, b1.rad) == (b2.re, b2.im, b2.rad), (
                    f"Truncation mismatch at J[{r},{c_i}]"
                )
        print(f"  [untruncated check] bit-for-bit match confirmed for J[{N}x{N}] on {path}")

    # 3. Compute M_balls = I - B * J_balls and kappa = max_i sum_j abs_ub(M_ij)
    kappa = 0
    for i in range(N):
        row_sum = 0
        for j in range(N):
            acc_re = 0
            acc_im = 0
            acc_rad = 0
            for k in range(N):
                prod = ball_mul(Ball(B_re[i][k], B_im[i][k], 0), J_balls[k][j], P, mask)
                acc_re += prod.re
                acc_im += prod.im
                acc_rad += prod.rad
            if i == j:
                m_ij = Ball(one_int - acc_re, -acc_im, acc_rad)
            else:
                m_ij = Ball(-acc_re, -acc_im, acc_rad)
            row_sum += m_ij.abs_ub()
        if row_sum > kappa:
            kappa = row_sum

    # 4. Exact integer Krawczyk assertions (NO floating point in inequalities!)
    ok_contraction = kappa < one_int
    lhs = eta * one_int
    rhs = (one_int - kappa) * R_int
    ok_selfmap = lhs < rhs
    passed = ok_contraction and ok_selfmap

    elapsed = time.time() - t0
    kappa_bits = kappa.bit_length() - P if kappa > 0 else -P
    eta_bits = eta.bit_length() - P if eta > 0 else -P
    margin_bits = (rhs // max(lhs, 1)).bit_length() - 1
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {path} (m={m}, d={d}, real_only={real_only}, P={P}, r=2^-{R_shift}): "
        f"kappa<=2^{kappa_bits}, eta<=2^{eta_bits}, "
        f"margin_ratio>=2^{margin_bits}, time={elapsed:.2f}s"
    )
    if not passed:
        raise AssertionError(f"Krawczyk check FAILED for {path}: ok_contraction={ok_contraction}, ok_selfmap={ok_selfmap}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Verify MF-14 Krawczyk certificates in exact integer Ball arithmetic.")
    parser.add_argument("paths", nargs="+", help="JSON certificate paths")
    parser.add_argument("--check-untruncated", action="store_true", help="Assert bit-for-bit equality with untruncated polynomials")
    args = parser.parse_args()
    for idx, path in enumerate(args.paths):
        verify_certificate(path, check_untruncated=(args.check_untruncated and idx == 0))
    print(f"All {len(args.paths)} certificate(s) verified with exact integer arithmetic.")


if __name__ == "__main__":
    main()
