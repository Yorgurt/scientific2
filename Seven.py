import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import time
from scipy.sparse.linalg import spsolve_triangular

import script
import threefourfive
import sixquestion

def strip_index_sets(N, p, ell):
    assert N % p == 0                            # To make strips we must divide the matrix fully
    m = N // p                                   # width of strip
    rows = np.arange(N + 1)                      # every strip contains all rows
    sets = []
    for s in range(p):
        first = s * m                            # interface column -> strip on its right
        last = (s + 1) * m - 1 if s < p - 1 else N    # the last strip also owns the column i = N
        lo = max(first - ell, 0)                 # extend by ell columns
        hi = min(last + ell, N)                  # extend by ell columns
        cols = np.arange(lo, hi + 1)
        idx = (cols[None, :] + (N + 1) * rows[:, None]).ravel()    # node (i,j) has label i + (N+1)*j
        sets.append(np.sort(idx))
    return sets


#Additive Schwarz
def make_as_prec(A, N, p, ell):
    t0 = time.perf_counter()                     # setup time start
    A = A.tocsr()
    sets = strip_index_sets(N, p, ell)           # index sets
    lus = []
    for idx in sets:
        Ai = A[idx][:, idx].tocsc()              # A_i = R_i A R_i^T
        lus.append(spla.splu(Ai))                # sparse LU of A_i, reused in every PCG iteration
    setup_time = time.perf_counter() - t0        # setup time end

    def apply(r):
        z = np.zeros_like(r)
        for idx, lu in zip(sets, lus):
            ri = r[idx]                          # r_i = R_i r
            zi = lu.solve(ri)                    # A_i z_i = r_i
            z[idx] += zi                         # z = z + R_i^T z_i
        return z
    return apply, sets, setup_time

if __name__ == "__main__":
    #AS PCG against the sparse direct solve
    N, p, ell = 64, 4, 2
    A, f, X, Y = script.mesh_maker(N)
    u_direct = spla.spsolve(A.tocsc(), f)

    M, sets, setup_time = make_as_prec(A, N, p, ell)
    u_as, hist, k, t, true_res = sixquestion.pcg(A, f, M)

    cover = np.zeros(A.shape[0], dtype=int)
    for idx in sets:
        cover[idx] += 1

    print(f"N={N}, p={p}, ell={ell}:  PCG iterations = {k},  true rel. residual = {true_res:.2e}")
    print(f"setup time = {setup_time:.3f} s,  PCG time = {t:.3f} s")
    print(f"max |u_AS-PCG - u_direct| = {np.max(np.abs(u_as - u_direct)):.2e}")
    print(f"max |u_direct - u_exact|  = {np.max(np.abs(u_direct - script.u_exact(X, Y))):.2e}")
    print(f"local sizes = {[len(s) for s in sets]},  coverage min/max = {cover.min()}/{cover.max()}")
    assert cover.min() >= 1, "some unknowns are not covered by any strip"

    #Question 8  (Clauded so double check !!!!!!!) Printings
    N = 512                                   # mesh, n = 16641
    h = 1.0 / N
    A, f, X, Y = script.mesh_maker(N)

    ps   = [p for p in (2, 4, 8, 16, 32) if N % p == 0]    # p must divide N
    ells = [0, 1, 2, 4]
    rows = []

    for p in ps:
        for ell in ells:
            if ell > N // p:                  # overlap wider than a whole strip: not meaningful, skip
                continue
            M, sets, setup_time = make_as_prec(A, N, p, ell)    # index sets + local matrices + LU factors
            _, hist, k, t, tr = sixquestion.pcg(A, f, M)                     # iteration time only (setup excluded)
            rows.append((p, ell, ell * h, k, setup_time, t, max(len(s) for s in sets)))

    print(f"N={N}, n={(N+1)**2}")
    print(f"{'p':>4} {'ell':>4} {'delta':>9} {'iters':>6} {'setup [s]':>10} {'PCG [s]':>9} {'max |A_i|':>10}")
    for p, ell, delta, k, ts, tp, sz in rows:
        print(f"{p:4d} {ell:4d} {delta:9.5f} {k:6d} {ts:10.3f} {tp:9.3f} {sz:10d}")


fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for p in ps:
    sel = [r for r in rows if r[0] == p]
    axs[0].plot([r[1] for r in sel], [r[3] for r in sel], "o-", label=f"p={p}")
    axs[1].plot([r[1] for r in sel], [r[5] for r in sel], "o-", label=f"p={p}")
axs[0].set_ylabel("PCG iterations")
axs[1].set_ylabel("PCG time [s]")
for ax in axs:
    ax.set_xlabel(r"overlap layers $\ell$")
    ax.grid(alpha=0.3)
    ax.legend()
plt.suptitle(f"Additive Schwarz PCG, N={N}")
plt.tight_layout()
plt.savefig("as_overlap.png", dpi=150)
plt.show()
