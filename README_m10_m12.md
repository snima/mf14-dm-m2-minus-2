# MF-14: certificates for m = 10, 11, 12

A short write-up with figures is in [`note/mf14-m10-m12-certificates.pdf`](note/mf14-m10-m12-certificates.pdf) (LaTeX source in the same folder).

**Author:** Nima Sahraneshinsamani.

Three new certificates for the complex full-coefficient closure of m-product outputs:

| m | d = m² − 2 | certificate | SHA-256 | verifier (exact integer Krawczyk, `--check-untruncated`) |
|---|---|---|---|---|
| 10 | 98 | `cert_m10_d98.json` | `fb45ddf2b51815cb7abb0ec2d0f0a944830cc1c807abb9bfc0df5a69001b609c` | PASS: kappa ≤ 2^-46, eta ≤ 2^-277, margin ratio ≥ 2^177 (350 s) |
| 11 | 119 | `cert_m11_d119.json` | `6538183fe0881dcf05037c0cc144d6c688152a2abce8600a408a0fd4c9c78333` | PASS: kappa ≤ 2^-46, eta ≤ 2^-279, margin ratio ≥ 2^179 (1344 s) |
| 12 | 142 | `cert_m12_d142.json` | `d4e0e6b1012714b35f6f7a0f562046040181b167d9499158b148599a49df8fa5` | PASS: kappa ≤ 2^-36, eta ≤ 2^-269, margin ratio ≥ 2^169 (3614 s) |

Together with the upper bound d_m ≤ m² − 2 (irreducibility plus the dimension bound m², already in this repository's
manuscript), the three certificates give d_10 = 98, d_11 = 119 and d_12 = 142.

## Reproduce

```bash
pip install -r requirements.txt
python3 verify_mf14_certificate.py --check-untruncated cert_m10_d98.json    # about 6 minutes
python3 verify_mf14_certificate.py --check-untruncated cert_m11_d119.json   # about 22 minutes
python3 verify_mf14_certificate.py --check-untruncated cert_m12_d142.json   # about 1 hour
```

`verify_mf14_certificate.py` and `generate_certificates.py` are unchanged from the earlier releases in this repository
(SHA-256 `bd788b69…0f0a3` and `8073cd7a…06110c`). The verifier logs are in `seeding/verify_m*.log`.

## How the points were found (inductive seeding)

The random search of `generate_certificates.py` fails from m = 10 on. Instead:

1. Take the certified point for m − 1 (for m = 10, the m = 9 certificate).
2. Append an m-th product with random factor weights and zero output weight, so the map is unchanged.
3. Raise d one step at a time with the generator's own homotopy (`seeding/step_up.py`, `seeding/cont.py`) up to d = m² − 2.
4. Export with the unchanged `refine_and_export` (mpmath Newton at 130 digits, then dyadic rounding): `seeding/export_cert.py`.

Intermediate floating-point points are not part of the evidence; only the exported certificates and the exact verifier are.

## Scope

These are computer-assisted certificates, within the same torus-scaling inverse-function framework as the earlier
certificates, for these three values of m. They do not prove the statement for all m ≥ 10.
