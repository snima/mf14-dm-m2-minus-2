"""Continue the degree homotopy at fixed m from a stepped point.  Usage: cont.py SRC.pkl m d0 d1 seed"""
import sys, pickle, numpy as np
import generate_certificates as g
src, m, d0, d1, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
z = pickle.load(open(src, "rb")); rng = np.random.default_rng(seed)
for d in range(d0 + 1, d1 + 1):
    ok = False
    for attempt in range(30):
        ok_, z2, err, cond = g.track_homotopy_from(m, d, z, rng)
        print(f"  d={d} attempt {attempt}: ok={ok_} err={err:.2e} cond={cond:.2e}", flush=True)
        if ok_ or (err < 1e-10 and cond < 1e10):
            ok = True; z = z2; break
    print(f"d={d}: ok={ok}", flush=True)
    if not ok: break
    pickle.dump(z, open(f"z_m{m}_d{d}_c{seed}.pkl", "wb"))
