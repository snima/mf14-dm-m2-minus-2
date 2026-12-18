"""Export a certificate for a given m from a stepped point z (pickle) using the UNCHANGED generator's
refine_and_export: we only replace its search routine find_well_conditioned_hit by the loaded z."""
import sys, pickle, numpy as np
import generate_certificates as g
pkl, d, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
z = pickle.load(open(pkl, "rb"))
g.find_well_conditioned_hit = lambda m, dd, real_only=False: np.asarray(z, dtype=np.complex128)
g.refine_and_export(int(sys.argv[4]) if len(sys.argv) > 4 else 10, d, False, out)
