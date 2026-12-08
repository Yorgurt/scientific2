import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import time
from scipy.sparse.linalg import spsolve_triangular

import script
import threefourfive



#SSOR Precondition
def SSOR_Precondition(A, omega=1.5):
    #To make M we recycle some code from 345 to get D E F and since we can afford it with this problem its applied directly. Could also use triangular solves
    A = A.tocsr()
    d = A.diagonal()                                 # Extract 1D diagonal array once to be fast

    D = sp.diags(A.diagonal()).tocsr()               # Diagonal
    E = (-sp.tril(A, k=-1)).tocsr()                  # negative lower part
    F = (-sp.triu(A, k=1)).tocsr()                   # negative upper part

    LF = (D - omega * E).tocsr()                      # D - wE      Leftside of Forward sweep
    LB = (D - omega * F).tocsr()                      # D - wF       Leftside of the Backward Sweep

    # 1/(w(2-w)) * LF@D_inv@LB First do the left matrix multiplication by scaling and then do the actual product to find M
    LF_scaled = LF.multiply(1.0 / d)
    M = (LF_scaled @ LB) / (omega * (2 - omega))

    return M

def SSOR_Precondition_efficient(A, omega=1.5):
    #To make M we recycle some code from 345 to get D E F and since we can afford it with this problem its applied directly. Could also use triangular solves
    A = A.tocsr()
    d = A.diagonal()  # Extract 1D diagonal array once to be fast

    D = sp.diags(A.diagonal()).tocsr()  # Diagonal
    E = (-sp.tril(A, k=-1)).tocsr()  # negative lower part
    F = (-sp.triu(A, k=1)).tocsr()  # negative upper part

    LF = (D - omega * E).tocsr()  # D - wE      Leftside of Forward sweep
    LB = (D - omega * F).tocsr()  # D - wF       Leftside of the Backward Sweep

    c = omega * (2 - omega)                          #1/(w(2-w)) inverse

    def apply(r):
        y = spsolve_triangular(LF, r, lower=True)     # (D - wE) y = r
        y = d * y                                      # y <- D y
        z = spsolve_triangular(LB, y, lower=False)    # (D - wF) z = y
        return c * z
    return apply

#CG both preconditioned and not conditioned in one function
def pcg(A, f, M=None, tol=1e-10, maxit=100000):
    A = A.tocsr()

    norm_f = np.linalg.norm(f)                    # norm of f
    u = np.zeros_like(f)                          # zero initial guess
    r = f.copy()                                  # residual at start is equal to f
    z = r.copy() if M is None else M(r)           # preconditioned residual
    p = z.copy()                                  # first search direction
    hist = [np.linalg.norm(r) / norm_f]           # unpreconditioned relative residual

    rz = r @ z                                    #nominator of alpha

    k = 0
    t0 = time.perf_counter()                      # start timer once we start making steps
    while hist[-1] > tol and k < maxit:           # Start the loop discussed in the p&p exercises
        Ap = A @ p                                # Intermediate step for alpha
        alpha = rz / (p @ Ap)                     # step length alpha
        u += alpha * p                            # u update
        r -= alpha * Ap                           # residual update
        z = r.copy() if M is None else M(r)
        rz_new = r @ z                            # nominator of beta
        beta = (rz_new / rz) * p                  # beta (Dunno what it is)
        p = z + beta                              # new search direction
        rz = rz_new                               # update
        k += 1                                    # update
        hist.append(np.linalg.norm(r) / norm_f)
    t = time.perf_counter() - t0                  # stop the timer
    true_res = np.linalg.norm(f - A @ u) / norm_f # check that the updated r is still the true residual
    return u, np.array(hist), k, t, true_res

if __name__ == "__main__":
    #Check vs direct solve
    A, f, X, Y = script.mesh_maker(16)
    u_direct = spla.spsolve(A.tocsc(), f)
    print("CG       vs direct:", np.max(np.abs(pcg(A, f)[0] - u_direct)))
    print("SSOR-PCG vs direct:", np.max(np.abs(pcg(A, f, SSOR_Precondition_efficient(A, 1.5))[0] - u_direct)))

    #check against SSOR
    Ns = [8,16,32,64, 128] #Change here to reproduce results seen in the paper
    hist_cg, hist_pcg, rows = {}, {}, []

    for N in Ns:
        A, f, X, Y = script.mesh_maker(N)
        n = (N + 1)**2
        _, h0, k0, t0_ = threefourfive.ssor(A, f, omega=1.5) # SSOR from before
        _, h1, k1, t1, r1 = pcg(A, f)                        # plain CG
        M = SSOR_Precondition_efficient(A, 1.5)              # preconditioner setup
        _, h2, k2, t2, r2 = pcg(A, f, M)                     # SSOR preconditioned CG
        hist_cg[N], hist_pcg[N] = h1, h2
        rows += [(N, n, "SSOR", k0, t0_), (N, n, "CG", k1, t1), (N, n, "SSOR-PCG", k2, t2)]

    print(f"\n{'N':>5} {'n':>7} {'method':>9} {'iters':>7} {'CPU time [s]':>13} {'time/iter [s]':>14}")
    for N, n, name, k, t in rows:
        print(f"{N:5d} {n:7d} {name:>9} {k:7d} {t:13.3f} {t / k:14.2e}")

    #fitted growth exponents
    print()
    for name in ["SSOR", "CG", "SSOR-PCG"]:
        sel = [(n, k, t) for N, n, nm, k, t in rows if nm == name]
        ns_, ks_, ts_ = (np.array(v, dtype=float) for v in zip(*sel))
        a = np.polyfit(np.log(ns_), np.log(ks_), 1)[0]
        b = np.polyfit(np.log(ns_), np.log(ts_), 1)[0]
        print(f"{name:>9}: iterations ~ n^{a:.2f},   total time ~ n^{b:.2f}")


    for title, H, fname in [("CG", hist_cg, "cg_history.png"),
                            (r"SSOR-preconditioned CG, $\omega=1.5$", hist_pcg, "ssorpcg_history.png")]:
        plt.figure(figsize=(6, 4))
        for N in Ns:
            plt.semilogy(H[N], label=f"N={N} (n={(N+1)**2})")
        plt.xlabel("iteration k")
        plt.ylabel(r"Relative Residual")
        plt.title(title)
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(fname, dpi=150)
        plt.show()

        #O(n) double check
        '''
        print("t/k")
        Ns = [16, 32, 64, 128, 256, 512]
        n_arr   = np.zeros(len(Ns))
        k_ssor    = np.zeros(len(Ns)); t_ssor  = np.zeros(len(Ns))
        k_pcg   = np.zeros(len(Ns)); t_pcg = np.zeros(len(Ns))

        for i, N in enumerate(Ns):
            A, f, x, y = script.mesh_maker(N)
            A = A.tocsr()
            M = SSOR_Precondition_efficient(A, omega=1.5)
            n_arr[i] = A.shape[0]

            _, _, k_ssor[i],  t_ssor[i] = threefourfive.ssor(A,f)   # SSOR
            _, _, k_pcg[i], t_pcg[i], _ = pcg(A, f, M=M)      # SSOR-PCG

        tk_ssor = t_ssor / k_ssor
        tk_pcg =  t_pcg / k_pcg

        for name, tk in [("SSOR", tk_ssor), ("SSOR-PCG", tk_pcg)]:
            b, a = np.polyfit(n_arr, tk, 1)
            print(f"{name:9s} t/k ≈ {a:.2e} + {b:.2e}·n")

        #Plotting
        fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        nl = np.logspace(np.log10(n_arr.min()), np.log10(n_arr.max()), 100)

        for a_, tk, title in [(ax[0], tk_ssor, 'CG'),
                              (ax[1], tk_pcg, 'SSOR-PCG')]:
            a_.loglog(n_arr, tk, 'o-', label='measured t/k')
            a_.loglog(nl, tk[-1]*nl/n_arr[-1], 'r:', label=r'$O(n)$ reference')
            a_.set_xlabel('n'); a_.set_ylabel('t/k [s]')
            a_.set_title(title)
            a_.grid(alpha=0.3, which='both'); a_.legend(fontsize=8)

        plt.tight_layout()
        plt.savefig('time_per_iteration.png', dpi=200)
        plt.show()
        '''