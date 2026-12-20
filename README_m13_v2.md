# Update: $m = 13$ ($d_{13} = 167$) and Independent Reverse-Mode AD Verifier

**Author:** Nima Sahraneshinsamani  
**Date:** December 20, 2026

This update adds `cert_m13_d167.json` and an independent exact-arithmetic verifier without modifying any earlier (`m = 4..12`) certificates or `verify_mf14_certificate.py` (`bd788b69c7766ddaa954202df0dfc692e3c9660acd742de8b4cbf9fc5a15f0a3`):

1. **Exact certificate for $m = 13$ ($d_{13} = 167$):** [`cert_m13_d167.json`](cert_m13_d167.json)  
   - **SHA-256:** `16dad41d72f6283eeff211a6ad7ad6fd4f1d96e10e11c1bd699c1bc8d6093e1c`
   - **Verified `PASS` by the unchanged v1 verifier** (`verify_mf14_certificate.py --check-untruncated`):
     - `[untruncated check] bit-for-bit match confirmed for J[168x168]`
     - `kappa <= 2^-32`, `eta <= 2^-266`, `margin_ratio >= 2^166` (`33068.62s`)
   - **Independently verified `PASS` by the new v2 verifier** (`v2/verify_reverse_ad.py`):
     - `kappa <= 2^-2`, `eta <= 2^-260`, `margin_ratio >= 2^160` (`21.59s`, **1,531.7× faster**)
   - Together with the proved upper bound $d_m \le m^2 - 2$, this establishes $d_m = m^2 - 2$ for all $m \in \{4, 5, \dots, 13\}$ ($14, 23, 34, 47, 62, 79, 98, 119, 142, 167$). The matching lower bound remains open for $m \ge 14$.

2. **Independent stdlib-only Reverse-Mode AD exact verifier:** [`v2/verify_reverse_ad.py`](v2/verify_reverse_ad.py)  
   - **SHA-256:** `6016816fd958c2661678772aeab8db63335e2a409eef8f086ad86ced3cf558f6`
   - Uses rectangular complex intervals `[rl, rh] + i[il, ih]` (zero `math.isqrt` inside polynomial convolutions, independent of `Ball`) and commutative-ring reverse-mode AD in $\mathbb{C}[x]/(x^{d+1})$ ($O(m^2 d^2)$ instead of $O(m^3 d^2)$).
   - Applies `--check-untruncated` to all certificate paths passed on the CLI.

| Certificate | $m$ | $d$ | v1 (`verify_mf14_certificate.py`) | v2 (`v2/verify_reverse_ad.py`) | Speedup |
|---|---:|---:|---:|---:|---:|
| `cert_m10_d98.json` | 10 | 98 | `199.68s` (`margin >= 2^177`) | `4.09s` (`margin >= 2^174`) | **48.8×** |
| `cert_m11_d119.json` | 11 | 119 | `906.30s` (`margin >= 2^179`) | `8.23s` (`margin >= 2^176`) | **110.1×** |
| `cert_m12_d142.json` | 12 | 142 | `4229.13s` (`margin >= 2^169`) | `12.84s` (`margin >= 2^165`) | **329.4×** |
| `cert_m13_d167.json` | 13 | 167 | `33068.62s` (`margin >= 2^166`) | `21.59s` (`margin >= 2^160`) | **1,531.7×** |

## Quick Reproduction
```bash
# Fast independent exact verification (all m = 4..13, < 60s total):
python3 v2/verify_reverse_ad.py \
  cert_m4_d14.json cert_m5_d23.json cert_m6_d34.json \
  cert_m7_d43.json cert_m7_d44_real.json cert_m7_d47.json \
  cert_m8_d62.json cert_m9_d79.json \
  cert_m10_d98.json cert_m11_d119.json cert_m12_d142.json cert_m13_d167.json
```
