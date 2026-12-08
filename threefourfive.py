#Questions 3 4 and 5 are combined in the codeblock below
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import time
from scipy.sparse.linalg import spsolve_triangular

import script

#SSOR sweep
def ssor(A, f, omega=1.5, tol=1e-10, maxit=200000):

    norm_f = np.linalg.norm(f)                    #Calculate the 2 norm of f to use later for residuals
    A = A.tocsr()                                 #Im paranoid so everything gets put to csr.

    D = sp.diags(A.diagonal()).tocsr()            #Diagonal
    E = (-sp.tril(A, k=-1)).tocsr()                  # negative lower part
    F = (-sp.triu(A, k=1)).tocsr()                   # negative upper part

    LF = (D - omega * E).tocsr()                  # D - wE      Leftside of Forward sweep
    RF = ((1 - omega) * D + omega * F).tocsr()    # (1-w)D + wF Rightside of Forward sweep
    LB = (D - omega * F).tocsr()                  # D - wF      Leftside of the Backward Sweep
    RB = ((1 - omega) * D + omega * E).tocsr()    # (1-w)D + wE Rightside of the Backward Sweep
    u = np.zeros_like(f)                          #U initialized as 0

    hist = [np.linalg.norm(f - A @ u) / norm_f]   # k = 0 entry, equal to 1
    k = 0
    t0 = time.process_time()                      #Start counting time as everything above is initialisation
    while hist[-1] > tol and k < maxit:           #While estimate not good enough and max iter not reached we run the sweeps
        # forward sweep:  (D - wE) u_half = [(1-w)D + wF] u + w f
        u = spsolve_triangular(LF, RF @ u + omega * f, lower=True)
        # backward sweep: (D - wF) u_new  = [(1-w)D + wE] u_half + w f
        u = spsolve_triangular(LB, RB @ u + omega * f, lower=False)
        k += 1
        hist.append(np.linalg.norm(f - A @ u) / norm_f)    # Residual as specified in the question
    t = time.process_time() - t0                  #Stop the clock
    return u, np.array(hist), k, t

if __name__ == "__main__":
    #Running SSOR
    Ns = [8, 16, 32, 64, 128, 256] #64 takes a bit of time on laptop. On pc less than a second. Depending on machine don't run the last few
    histories = {}
    results = {}
    times = []
    for N in Ns:#This just runs SSOR for all the N values
        A, f, X, Y = script.mesh_maker(N)
        u, hist, k, t = ssor(A, f, omega=1.5)
        histories[N] = hist
        print(f"N={N}  n={(N+1)**2}  iterations={k}  final rel. residual={hist[-1]:.2e}")

        #Question 4
        ratios = hist[-5:] / hist[-6:-1]           # ratios of last five iterations
        rho = np.mean(ratios)                      # estimate of the asymptotic factor
        results[N] = (k, ratios, rho)
        #question 5
        times.append((N, (N + 1)**2, k, t))        #Save N, number of unknowns, iterations and CPU time

    #Plot all the values asked in the question.
    plt.figure(figsize=(6, 4))
    for N, hist in histories.items():
        plt.semilogy(hist, label=f"N={N} (n={(N+1)**2})")
    plt.xlabel("iteration k")
    plt.ylabel(r"residual")
    plt.title(r"SSOR, $\omega=1.5$")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("ssor_history.png", dpi=150)
    plt.show()


    #Printing for 4
    print(f"{'N':>4} {'n':>6} {'iters':>6}   last five reduction factors                       rho     1-rho")
    for N in Ns:
        k, ratios, rho = results[N]
        print(f"{N:4d} {(N+1)**2:6d} {k:6d}   " + "  ".join(f"{r:.6f}" for r in ratios)
              + f"   {rho:.6f}  {1 - rho:.2e}")

    hs = [1.0 / N for N in Ns]
    rhos = [results[N][2] for N in Ns]

    plt.figure(figsize=(6, 4))
    plt.plot(hs, rhos, "o-")
    plt.xlabel("mesh size  h = 1/N")
    plt.ylabel(r"$\rho$")
    plt.title(r"SSOR, $\omega=1.5$: $\rho$ vs $h$")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("ssor_rho_vs_h.png", dpi=150)
    plt.show()
    #Printing for 5
    print(f"{'N':>5} {'n':>7} {'iters':>7} {'CPU time [s]':>13} {'time/k [s]':>14}")
    for N, n, k, t in times:
        print(f"{N:5d} {n:7d} {k:7d} {t:13.3f} {t / k:14.2e}")