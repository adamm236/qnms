# the plan is to find the quasi normal modes by maching the logarithmic expression
# and the phase function numerically therefore we need the logarithmic expression and the phase function
# the phase function contain r0 ,rb, omega and v v is calculateable r0 and omega are the ones we need to find 
# so we 1 initial guess which is omega and using it we can calcualte r0 and we use omega and r0 in the wave function to find roots as initial guesses
# the logarithmic expression simply can be calculated through from A1 A2 and known constants meaning we need no guesses its simple.
import math
from scipy.integrate import solve_ivp, quad
from scipy.optimize import root
import numpy as np
import sympy as sp
r = sp.symbols('r')
k = 2
n = -1
rb = 2*k
l = 3
L = l*(l+1)
def fl(r):
    return (2*r**2 / ( 9*rb**2))*(1+ 0.5*(rb/r)**(3/2))**2
def gl(r):
    return rb/(2*r)

def Vl(r):
    dfg = (1/(9*rb))*(1 - 0.5*(rb/r)**(3/2) - 0.5*(rb/r)**3)
    return fl(r) *(L/r**2 + -(1/r) * (dfg)/(2*fl(r)) + 2*(gl(r)-1)/r**2) 
def Vr(r):
    return (1-k/r)*(L/r**2 - 3*k/r**3)

def calculate_A(w):
    A1l = w**2 - Vl(rb)
    A1r = w**2 - Vr(rb)

    A2l = (4*L + 1)/(16*rb**3)
    A2r = (L - 3)/(4*rb**3)

    return A1l, A1r, A2l, A2r
def theta_log(n, A1l, A1r, A2l, A2r):
    D = A1r*A2l - A1l*A2r

    sl = np.sqrt(A1l + 0j)
    sr = np.sqrt(A1r + 0j)

    numerator = 4*A1l*A1r*(sr + sl) - 1j*D
    denominator = D + 4j*A1l*A1r*(sr - sl)

    return n*np.pi + np.log(numerator/denominator)/(2j)
def theta2_exact(w,r0):

    integrand = sp.sqrt((w**2 - Vl(r))/(fl(r)*gl(r)))
    result = sp.Integral(integrand,(r,r0,rb)).evalf(20)
    return complex(result)

def functions(x):
    w = x[0] +x[1]*1j
    result = calculate_A(w)
    thetalog =  theta_log(n,result[0],result[1],result[2],result[3])
    print("omega : {0}".format(w))
    r0 = sp.nsolve(w**2 - Vl(r),r,2.5 + 1j)
    difference = theta2_exact(w,r0) - thetalog
    return [difference.real,difference.imag]
sol = root(functions,[0.4552, -0.1981])

print(sol.x[0] + 1j*sol.x[1])
print(sol.success)
print(sol.fun)