#Scientific Computing Code
#1 -Yorgos Perrakis

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt
import time
from scipy.sparse.linalg import spsolve_triangular

#Question 1. Implement the construction of A^h and f^h using a sparse matrix format.
def u_exact(x, y):
    #Given in q1 of p&p (pretty much copypaste)
    return np.sin(x * y)

def f_source(x, y):
    #Source function Solution q1 p&p (pretty much copypaste)
    return (x**2 + y**2) * np.sin(x * y)

def b_boundary(x, y):
    # Boundary (Solution q1 p&p) Implemented Quite naively. If we get issues this might be culprit. !!Added line to catc not on boundary
    if np.any((x != 0.0) & (x != 1.0) & (y != 0.0) & (y != 1.0)):#Confirm we are on the boundary
        raise ValueError("b_boundary said stop cause you're not on a boundary")
    b = np.zeros_like(x) #set b to 0
    b = np.where(x == 1.0, np.sin(y), b)    # x = 1 gives sin(y)
    b = np.where(y == 1.0, np.sin(x), b)    # y = 1 gives sin(x)
    return b

#Now we have defined our values from Q1
#Next We define a mesh
def mesh_maker(N):
    h = 1.0 / N          #Unit square and length/(number of subintervals) = 1/N
    m = N + 1            # points per direction (q2 of p&p)
    n = m**2             # total unknowns (q2 of p&p)

    # 1D operator -u''(x_i) = (1/h^2)*(2u(x_i) -u''(x_i+1) - u''(x_i-1)) + (h^2/12)u''''(x_i) + etc(even terms)
    #From here define matrix a (It's in my notebook) Here we have 3 nonzero entries per row.
    T = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m)) / h**2 #Scipy function to build T as tridiagonal matrix. Then we divide by h^2
    I = sp.identity(m) #Identity Matrix
    A_Kron = (sp.kron(I, T) + sp.kron(T, I)).tocsr() #Define the matrix to be the 2D Laplacian using symmetry to compute y.(same logic as x applied other direction

    #Here we actually make the grid
    xs = np.linspace(0.0, 1.0, m)                   # x_i = all Xi in the math. Called xs for clarity cus we use it for both directions.
    i = np.arange(n) % m                            # x-index of node k
    j = np.arange(n) // m                           # y-index of node k
    X = xs[i]                                       # X[k] = x_i
    Y = xs[j]                                       # Y[k] = y_j
    bnd = (i == 0) | (i == N) | (j == 0) | (j == N) #Boundary nodes
    f = f_source(X, Y)                              # source function at every node
    g = np.zeros(n)                                 # points not on boundary are zero, 0 at interior nodes. Needed cus we added the check earlier.
    g[bnd] = b_boundary(X[bnd], Y[bnd])             # boundary nodes only so we don't trigger the earlier check.

    #Check these later
    f = f - A_Kron @ g                              # f_k -= sum over boundary j of a_kj * g_j
    f[bnd] = g[bnd]                                 # boundary rows: u_k = b_k
    Dint = sp.diags((~bnd).astype(float))           # 1 on interior nodes, 0 on boundary
    Dbnd = sp.diags(bnd.astype(float))              # 1 on boundary nodes, 0 on interior
    A = (Dint @ A_Kron @ Dint + Dbnd).tocsr()

    return A, f, X, Y
if __name__ == "__main__":
    #Question 2

    qs = range(2, 11)              #h = 2^-q max N is 2^q -> 2^11(any more and computation time is too big and this converges)
    hs, errors, orders = [], [], []

    for q in qs:
        N = 2**q                                     #As covered before
        A, f, X, Y = mesh_maker(N)                   #Function from question 1
        u = spla.spsolve(A.tocsc(), f)               #sparse direct solver
        error = np.max(np.abs(u - u_exact(X, Y)))    # infinity-norm as specified in the question
        h = 1.0 / N                                  #h = 2^-q

        if errors:                                   #We need the previous value so if no value we skip if we have a previous value we compute the order
            order = np.log(errors[-1] / error) / np.log(hs[-1] / h) #order is log(e1/e2) / log(h1/h2)
            orders.append(order)
            print(f"q={q}  h={h:.5f}  error={error:.3e}  order={order:.3f}")
        else:                                        #Skip the calculation
            print(f"q={q}  h={h:.5f}  error={error:.3e}  order= NA")

        hs.append(h)
        errors.append(error)                          #Add the values

    hs, errors = np.array(hs), np.array(errors)       #!!!!!!Save as arrays cause it was throwing errors!!!!

    #Fit a line through all our mesh points and return the slope.
    slope = np.polyfit(np.log(hs), np.log(errors), 1)[0]
    print("fitted slope:", round(slope, 3))

    plt.figure(figsize=(5, 4))
    plt.loglog(hs, errors, color="blue", label=r"Error")
    plt.loglog(hs, errors[0] * (hs / hs[0])**2, color="red", label=r"Reference")
    plt.xlabel("h")
    plt.ylabel("max-norm error")
    plt.title(f"Observed order {slope:.2f}")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("discretization_error.png", dpi=150)
    plt.show()






