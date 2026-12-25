import numpy as np
from scipy.optimize import root
#This file contains the definition for the exterioir and interior functions
# gl(r),gr(r),fl(r),fr(r), vl(r),vr(r), q(r)

# constants

k=2
rb = 2*k
s = 2
# general definitions
# returns the potential based on the metric functioins and the angular q#
def potential(r,ell,s,f,g,dfg):
    L = ell *(ell+1)
    return f*(L + s*(s-1)*(g-1))/r**2 + (1-s)*dfg/(2*r)
# returns the jacobian of the tortoise coordinate transformation
def drstar_dr(r,f,g):
    return 1/(np.sqrt(f(r)*g(r)))
#returns the WKB function for any potential
def Q(r,ell,w,v):
    return w**2 - v(r,ell)

#Interioir of the UCO
# the UCO temportal metric fucntioin f(r)
def uco_f(r):
    return (2/9) *(r/rb)**2 * (1 + 0.5*(rb/r)**(1.5))**2
# the radial metric function g(r)
def uco_g(r):
    return rb/(2*r)
# the derivative of the f *g which will be used in the potential
def uco_dfg(r):
    return 1/(9*rb) * (1 - 0.5*(rb/r)**1.5 - 0.5 *(rb/r)**3)
# the UCO potential 
def uco_potential(r,ell):
    return potential(r,ell,s,uco_f(r),uco_g(r),uco_dfg(r))

#Exterior of the UCO, Schwarzchild metric
# the Schwarzchild temportal metric functioin
def sch_f(r):
    return 1- k/r
#the Schwarzchild radial metric function
def sch_g(r):
    return sch_f(r)
# the deriviaitve of f * g for the Schwarzchild metric
def sch_dfg(r):
    return 2*k/r**2 * (1-k/r)
# the Schwarzchild potential 
def sch_potential(r,ell):
    return potential(r,ell,s,sch_f(r),sch_g(r),sch_dfg(r))
def fine_r0(x,l):
    w = x[0] + x[1]*1j
    def equation(z):
        r = z[0]+z[1]*1j
        function = w**2 - uco_potential(r,l)
        return [function.real,function.imag]
    sol = root(equation,x0=[3,0])
    return sol





