"""Inductive seeding m -> m+1 (same idea as step_m10.py): take a solved point z_m (pickle) with
Phi_m(z_m) = x^{d0} + O(x^{d0+1}), append a new product with random factor weights and zero output
weight (so Phi_{m+1} = Phi_m exactly), then raise d one step at a time with the generator's homotopy.
Usage: step_up.py SRC.pkl m d0 d1 seed scale.   Exploration only; certificates come from the
unchanged generator/verifier."""
import sys, pickle, numpy as np
import generate_certificates as g
src, m, d0, d1, seed, scale = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
zm = pickle.load(open(src, "rb")); n = len(zm)
nprod = n - (m + 2)
rng = np.random.default_rng(seed)
new = (rng.normal(size=2 * (m + 1)) + 1j * rng.normal(size=2 * (m + 1))) * scale
z = np.concatenate([zm[:nprod], new, zm[nprod:], [0j]])
p, J = g.eval_univ_np(m + 1, z)
print("embedded check:", np.max(np.abs(p[:d0 + 1] - np.eye(1, d0 + 1, d0)[0])), flush=True)
for d in range(d0 + 1, d1 + 1):
    ok = False
    for attempt in range(12):
        ok_, z2, err, cond = g.track_homotopy_from(m + 1, d, z, rng)
        if ok_ or (err < 1e-10 and cond < 1e10):
            ok = True; z = z2; break
    print(f"d={d}: ok={ok} err={err:.2e} cond={cond:.2e}", flush=True)
    if not ok: break
    pickle.dump(z, open(f"z_m{m+1}_d{d}_s{seed}.pkl", "wb"))
