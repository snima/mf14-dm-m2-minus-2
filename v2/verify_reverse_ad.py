"""Independent exact-interval Reverse-Mode AD Krawczyk verifier (v2) for MF-14.

Completely independent from verify_mf14_certificate.py (v1):
  1. Uses exact rectangular complex intervals [rl, rh] + i * [il, ih] in units
     of 2^{-P} (no circular Ball class, zero math.isqrt inside convolutions).
  2. Computes DF(Omega) via commutative-ring Reverse-Mode AD in C[x]/(x^{d+1}):
        A_k = d(p)/d(q_k) = c_k + sum_{j > k} (a_{j,k} R_j + b_{j,k} L_j) * A_j
        d(p)/d(a_{k,j}) = (A_k * R_k) * q_j
        d(p)/d(b_{k,j}) = (A_k * L_k) * q_j
     reducing the polynomial convolution count from O(m^3) to O(m^2).
  3. Uses only Python standard library modules (argparse, json, math, time).
  4. Applies --check-untruncated to ALL certificate paths passed on the CLI.
     (Note: mathematically, reducing mod x^{d+1} is exact for both p mod x^{d+1}
     and DF mod x^{d+1}; --check-untruncated double-checks that explicitly.)

Rounding soundness proof for integer shift by P >= 1 (mask = (1 << P) - 1):
  In Python, for every integer x (positive, zero, or negative):
      x >> P           == floor(x / 2^P)  <= x / 2^P
      (x + mask) >> P  == ceil(x / 2^P)   >= x / 2^P
  Proof of ceil identity: write x = q * 2^P + r with 0 <= r <= 2^P - 1.
    If r == 0: (x + mask) >> P = q + (mask >> P) = q = ceil(x / 2^P).
    If r >= 1: 2^P <= r + mask <= 2^{P+1} - 2, so (x + mask) >> P = q + 1 = ceil(x / 2^P).
"""
import argparse
import json
import math
import time


def _rmul_bounds(al, ah, bl, bh):
    """Exact integer bounds (lo, hi) on [al, ah] * [bl, bh] (before shifting)."""
    if al == ah and bl == bh:
        v = al * bl
        return v, v
    p1 = al * bl
    p2 = al * bh
    p3 = ah * bl
    p4 = ah * bh
    lo = p1 if p1 < p2 else p2
    if p3 < lo:
        lo = p3
    if p4 < lo:
        lo = p4
    hi = p1 if p1 > p2 else p2
    if p3 > hi:
        hi = p3
    if p4 > hi:
        hi = p4
    return lo, hi


def _cabs_ub(rl, rh, il, ih):
    """Exact integer upper bound on max |z| * 2^P over rectangle [rl, rh] + i[il, ih]."""
    ra = -rl if rl < 0 else rl
    if (rh if rh >= 0 else -rh) > ra:
        ra = rh if rh >= 0 else -rh
    ia = -il if il < 0 else il
    if (ih if ih >= 0 else -ih) > ia:
        ia = ih if ih >= 0 else -ih
    if ra == 0 and ia == 0:
        return 0
    s = ra * ra + ia * ia
    r = math.isqrt(s)
    return r if r * r == s else r + 1


def _poly_trim(p):
    """Return copy trimmed to last possibly-nonzero interval."""
    end = len(p)
    while end > 1 and p[end - 1] == (0, 0, 0, 0):
        end -= 1
    return p[:end]


def _poly_lincomb(terms, deg_lim, P, mask):
    """Sum of scalar * poly intervals, each scaled by 2^{-P}, truncated to deg_lim."""
    nc = deg_lim + 1
    rl = [0] * nc
    rh = [0] * nc
    il = [0] * nc
    ih = [0] * nc
    for sc, poly in terms:
        sl, sh, sil, sih = sc
        if sl == 0 and sh == 0 and sil == 0 and sih == 0:
            continue
        lim = len(poly) if len(poly) < nc else nc
        s_pt = (sl == sh and sil == sih)
        for r in range(lim):
            pl, ph, pil, pih = poly[r]
            if pl == 0 and ph == 0 and pil == 0 and pih == 0:
                continue
            if s_pt and pl == ph and pil == pih:
                re_v = sl * pl - sil * pil
                im_v = sl * pil + sil * pl
                rl[r] += re_v >> P
                rh[r] += (re_v + mask) >> P
                il[r] += im_v >> P
                ih[r] += (im_v + mask) >> P
            else:
                ac_l, ac_h = _rmul_bounds(sl, sh, pl, ph)
                bd_l, bd_h = _rmul_bounds(sil, sih, pil, pih)
                ad_l, ad_h = _rmul_bounds(sl, sh, pil, pih)
                bc_l, bc_h = _rmul_bounds(sil, sih, pl, ph)
                rl[r] += (ac_l - bd_h) >> P
                rh[r] += (ac_h - bd_l + mask) >> P
                il[r] += (ad_l + bc_l) >> P
                ih[r] += (ad_h + bc_h + mask) >> P
    return [(rl[r], rh[r], il[r], ih[r]) for r in range(nc)]


def _poly_mul(A, B, max_deg, P, mask):
    """Exact outward-rounded complex polynomial multiplication in rectangular intervals."""
    na = len(A) if max_deg is None else min(len(A), max_deg + 1)
    nb = len(B) if max_deg is None else min(len(B), max_deg + 1)
    nc = na + nb - 1
    if max_deg is not None and nc > max_deg + 1:
        nc = max_deg + 1
    # Accumulate raw unshifted 2^{-2P} sums per coefficient, shift ONLY ONCE at the end!
    # This is both strictly tighter AND much faster than shifting every term!
    rl = [0] * nc
    rh = [0] * nc
    il = [0] * nc
    ih = [0] * nc
    for i in range(na):
        al, ah, ail, aih = A[i]
        if al == 0 and ah == 0 and ail == 0 and aih == 0:
            continue
        a_pt = (al == ah and ail == aih)
        lim = nb if i + nb <= nc else nc - i
        for j in range(lim):
            bl, bh, bil, bih = B[j]
            if bl == 0 and bh == 0 and bil == 0 and bih == 0:
                continue
            k = i + j
            if a_pt and bl == bh and bil == bih:
                re_v = al * bl - ail * bil
                im_v = al * bil + ail * bl
                rl[k] += re_v
                rh[k] += re_v
                il[k] += im_v
                ih[k] += im_v
            else:
                ac_l, ac_h = _rmul_bounds(al, ah, bl, bh)
                bd_l, bd_h = _rmul_bounds(ail, aih, bil, bih)
                ad_l, ad_h = _rmul_bounds(al, ah, bil, bih)
                bc_l, bc_h = _rmul_bounds(ail, aih, bl, bh)
                rl[k] += ac_l - bd_h
                rh[k] += ac_h - bd_l
                il[k] += ad_l + bc_l
                ih[k] += ad_h + bc_h
    return [
        (rl[k] >> P, (rh[k] + mask) >> P, il[k] >> P, (ih[k] + mask) >> P)
        for k in range(nc)
    ]


def _poly_add(A, B, max_deg=None):
    na, nb = len(A), len(B)
    nc = na if na > nb else nb
    if max_deg is not None and nc > max_deg + 1:
        nc = max_deg + 1
    out = [None] * nc
    z = (0, 0, 0, 0)
    for k in range(nc):
        a = A[k] if k < na else z
        b = B[k] if k < nb else z
        out[k] = (a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3])
    return out


def eval_univ_reverse_ad(m, d, free_indices, z_iv, P, need_jac=True, truncate=True):
    """Forward eval of Phi_m + commutative-ring Reverse-Mode AD for DF wrt free_indices."""
    one_int = 1 << P
    mask = one_int - 1
    zero = (0, 0, 0, 0)
    one = (one_int, one_int, 0, 0)
    max_deg = d if truncate else None

    q = [[one], [zero, one], [zero, zero, one]]
    L_list = [None, None, None]
    R_list = [None, None, None]
    a_blocks = [None, None, None]
    b_blocks = [None, None, None]
    a_starts = [None, None, None]
    b_starts = [None, None, None]

    idx = 0
    for k in range(3, m + 2):
        a_starts.append(idx)
        a = z_iv[idx:idx + k - 1]
        idx += k - 1
        b_starts.append(idx)
        b = z_iv[idx:idx + k - 1]
        idx += k - 1
        a_blocks.append(a)
        b_blocks.append(b)

        deg_prev = max(len(q[j]) for j in range(1, k)) - 1
        if max_deg is not None and deg_prev > max_deg:
            deg_prev = max_deg

        Lk = _poly_lincomb([(a[j - 1], q[j]) for j in range(1, k)], deg_prev, P, mask)
        Rk = _poly_lincomb([(b[j - 1], q[j]) for j in range(1, k)], deg_prev, P, mask)
        L_list.append(Lk)
        R_list.append(Rk)
        q.append(_poly_mul(Lk, Rk, max_deg, P, mask))

    c_start = idx
    c = z_iv[c_start:c_start + m + 2]
    p = _poly_lincomb([(c[i], q[i]) for i in range(m + 2)], d, P, mask)
    if not need_jac:
        return p, None

    # Reverse-mode sweep in C[x]/(x^{d+1}) (or untruncated ring if truncate=False)
    # A[k] = d(pi_d o Phi_m) / d(q_k)
    A = [None] * (m + 2)
    AR = [None] * (m + 2)
    AL = [None] * (m + 2)
    for k in range(m + 1, 2, -1):
        # Start with c_k (constant polynomial)
        Ak = [c[k]]
        for j in range(k + 1, m + 2):
            # Contribution from node j via a_{j,k}*R_j + b_{j,k}*L_j times A_j
            # Since AR[j] = A[j]*R_j and AL[j] = A[j]*L_j are already computed:
            ajk = a_blocks[j][k - 1]
            bjk = b_blocks[j][k - 1]
            contrib = _poly_lincomb([(ajk, AR[j]), (bjk, AL[j])], d if max_deg is not None else max(len(AR[j]), len(AL[j])) - 1, P, mask)
            Ak = _poly_add(Ak, contrib, max_deg)
        A[k] = Ak
        AR[k] = _poly_mul(Ak, R_list[k], max_deg, P, mask)
        AL[k] = _poly_mul(Ak, L_list[k], max_deg, P, mask)

    # Assemble Jacobian columns ONLY for free_indices (at most 1 poly_mul per free param!)
    N = len(free_indices)
    J = [[zero] * N for _ in range(d + 1)]
    free_pos = {g: col for col, g in enumerate(free_indices)}

    for k in range(3, m + 2):
        ak_s = a_starts[k]
        bk_s = b_starts[k]
        for j in range(1, k):
            ga = ak_s + (j - 1)
            if ga in free_pos:
                col = free_pos[ga]
                col_poly = _poly_mul(AR[k], q[j], d, P, mask)
                for r in range(min(len(col_poly), d + 1)):
                    J[r][col] = col_poly[r]
            gb = bk_s + (j - 1)
            if gb in free_pos:
                col = free_pos[gb]
                col_poly = _poly_mul(AL[k], q[j], d, P, mask)
                for r in range(min(len(col_poly), d + 1)):
                    J[r][col] = col_poly[r]

    for i in range(m + 2):
        gc = c_start + i
        if gc in free_pos:
            col = free_pos[gc]
            qi = q[i]
            for r in range(min(len(qi), d + 1)):
                J[r][col] = qi[r]

    return p, J


def _expected_n_params(m):
    return sum(2 * (k - 1) for k in range(3, m + 2)) + (m + 2)


def _matvec_abs_ub(B_re, B_im, vec, N, P, mask):
    """Exact integer upper bound on ||B * vec||_inf * 2^P."""
    eta = 0
    for i in range(N):
        br = B_re[i]
        bi = B_im[i]
        rl = rh = il = ih = 0
        for j in range(N):
            vl, vh, vil, vih = vec[j]
            if (br[j] == 0 and bi[j] == 0) or (vl == 0 and vh == 0 and vil == 0 and vih == 0):
                continue
            b_r = br[j]
            b_i = bi[j]
            if vl == vh and vil == vih:
                re_v = b_r * vl - b_i * vil
                im_v = b_r * vil + b_i * vl
                rl += re_v
                rh += re_v
                il += im_v
                ih += im_v
            else:
                ac_l, ac_h = _rmul_bounds(b_r, b_r, vl, vh)
                bd_l, bd_h = _rmul_bounds(b_i, b_i, vil, vih)
                ad_l, ad_h = _rmul_bounds(b_r, b_r, vil, vih)
                bc_l, bc_h = _rmul_bounds(b_i, b_i, vl, vh)
                rl += ac_l - bd_h
                rh += ac_h - bd_l
                il += ad_l + bc_l
                ih += ad_h + bc_h
        val = _cabs_ub(rl >> P, (rh + mask) >> P, il >> P, (ih + mask) >> P)
        if val > eta:
            eta = val
    return eta


def _krawczyk_kappa(B_re, B_im, J, N, one_int, P, mask):
    """Exact integer upper bound on ||I - B * J||_inf * 2^P."""
    kappa = 0
    for i in range(N):
        br = B_re[i]
        bi = B_im[i]
        row_sum = 0
        for j in range(N):
            rl = rh = il = ih = 0
            for k in range(N):
                b_r = br[k]
                b_i = bi[k]
                if b_r == 0 and b_i == 0:
                    continue
                vl, vh, vil, vih = J[k][j]
                if vl == 0 and vh == 0 and vil == 0 and vih == 0:
                    continue
                ac_l, ac_h = _rmul_bounds(b_r, b_r, vl, vh)
                bd_l, bd_h = _rmul_bounds(b_i, b_i, vil, vih)
                ad_l, ad_h = _rmul_bounds(b_r, b_r, vil, vih)
                bc_l, bc_h = _rmul_bounds(b_i, b_i, vl, vh)
                rl += ac_l - bd_h
                rh += ac_h - bd_l
                il += ad_l + bc_l
                ih += ad_h + bc_h
            # Shift once!
            s_rl = rl >> P
            s_rh = (rh + mask) >> P
            s_il = il >> P
            s_ih = (ih + mask) >> P
            if i == j:
                m_rl = one_int - s_rh
                m_rh = one_int - s_rl
            else:
                m_rl = -s_rh
                m_rh = -s_rl
            m_il = -s_ih
            m_ih = -s_il
            row_sum += _cabs_ub(m_rl, m_rh, m_il, m_ih)
        if row_sum > kappa:
            kappa = row_sum
    return kappa


def verify_certificate(path, check_untruncated=False):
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

    assert n_p == _expected_n_params(m), f"n_params mismatch: {n_p}"
    assert len(free_indices) == d + 1, "free_indices length mismatch"
    assert len(free_indices) + len(fixed_indices) == n_p, "partition size mismatch"
    assert not (set(free_indices) & set(fixed_indices)), "partition overlap"
    assert set(free_indices) | set(fixed_indices) == set(range(n_p)), "partition incomplete"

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
        assert all(x == 0 for x in fixed_im) and all(x == 0 for x in u0_im), "real_only violated"
        assert all(x == 0 for row in B_im for x in row), "real_only violated in B"

    # 1. Exact point evaluation F(u0) = pi_d(Phi_m(u0, v*)) - e_d
    z_pt = [None] * n_p
    for k_i, g_idx in enumerate(fixed_indices):
        z_pt[g_idx] = (fixed_re[k_i], fixed_re[k_i], fixed_im[k_i], fixed_im[k_i])
    for j, g_idx in enumerate(free_indices):
        z_pt[g_idx] = (u0_re[j], u0_re[j], u0_im[j], u0_im[j])

    p_iv, _ = eval_univ_reverse_ad(m, d, free_indices, z_pt, P, need_jac=False, truncate=True)
    F_iv = [
        (p_iv[r][0] - one_int, p_iv[r][1] - one_int, p_iv[r][2], p_iv[r][3]) if r == d else p_iv[r]
        for r in range(N)
    ]
    eta = _matvec_abs_ub(B_re, B_im, F_iv, N, P, mask)

    # 2. Polydisk evaluation DF(Omega) via Reverse-Mode AD
    z_poly = [None] * n_p
    for k_i, g_idx in enumerate(fixed_indices):
        z_poly[g_idx] = (fixed_re[k_i], fixed_re[k_i], fixed_im[k_i], fixed_im[k_i])
    for j, g_idx in enumerate(free_indices):
        # Strictly enclosing disk |z - u0| <= r inside rectangle [re-r, re+r] + i[im-r, im+r]
        if real_only:
            z_poly[g_idx] = (u0_re[j] - R_int, u0_re[j] + R_int, 0, 0)
        else:
            z_poly[g_idx] = (u0_re[j] - R_int, u0_re[j] + R_int, u0_im[j] - R_int, u0_im[j] + R_int)

    _, J_iv = eval_univ_reverse_ad(m, d, free_indices, z_poly, P, need_jac=True, truncate=True)

    if check_untruncated:
        _, J_full = eval_univ_reverse_ad(m, d, free_indices, z_poly, P, need_jac=True, truncate=False)
        for r in range(N):
            for c_i in range(N):
                assert J_iv[r][c_i] == J_full[r][c_i], f"Untruncated mismatch at J[{r},{c_i}]"
        print(f"  [untruncated check] bit-for-bit match confirmed for J[{N}x{N}] on {path}")

    # 3. Krawczyk contraction kappa = ||I - B * J||_inf (exact rectangular interval arithmetic)
    kappa = _krawczyk_kappa(B_re, B_im, J_iv, N, one_int, P, mask)

    # 4. Exact integer Krawczyk assertions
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
        f"[{status}] [rev-AD rect] {path} (m={m}, d={d}, real_only={real_only}, P={P}, r=2^-{R_shift}): "
        f"kappa<=2^{kappa_bits}, eta<=2^{eta_bits}, "
        f"margin_ratio>=2^{margin_bits}, time={elapsed:.2f}s"
    )
    if not passed:
        raise AssertionError(
            f"Reverse-AD Krawczyk FAILED for {path}: ok_contraction={ok_contraction}, ok_selfmap={ok_selfmap}"
        )
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Independent Reverse-Mode AD rectangular-interval Krawczyk verifier (v2)."
    )
    parser.add_argument("paths", nargs="+", help="JSON certificate paths")
    parser.add_argument(
        "--check-untruncated",
        action="store_true",
        help="Check bit-for-bit match with untruncated evaluation for ALL passed certificates",
    )
    args = parser.parse_args()
    for path in args.paths:
        verify_certificate(path, check_untruncated=args.check_untruncated)
    print(f"All {len(args.paths)} certificate(s) verified independently with Reverse-Mode AD.")


if __name__ == "__main__":
    main()
