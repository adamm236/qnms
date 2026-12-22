from scipy.integrate import solve_ivp
import numpy as np
import math
from scipy.optimize import root
import matplotlib.pyplot as plt
k = 2
rb = 2*k
ri = 0.001

# Metric functions
def fl(r):
    return (2*r**2/(9*rb**2))*(1 + 0.5*(rb/r)**1.5)**2

def gl(r):
    return rb/(2*r)



def Vr(r, l):
    L = l*(l+1)
    return (1-k/r)*(L/r**2 - 3*k/r**3)
# Potentials
def Vl(r, l):
    L = l*(l+1)

    dfg = (1/(9*rb))*(1 - 0.5*(rb/r)**1.5
                        - 0.5*(rb/r)**3)

    return fl(r)*(L/r**2
                  - dfg/(2*r*fl(r))
                  + 2*(gl(r)-1)/r**2)

def Vr(r, l):
    L = l*(l+1)
    return (1-k/r)*(L/r**2 - 3*k/r**3)


def interior(w,l):
    
    def equations(r,u):
        R , P = u
        dr = P/np.sqrt(fl(r)*gl(r))
        dp = (Vl(r,l)-w**2)*R/np.sqrt(fl(r)*gl(r))
        return [dr,dp]
    y0 = np.array([ri**3,3*ri**2*np.sqrt(fl(ri)*gl(ri))],dtype="complex")
    return solve_ivp(equations,(ri,rb),y0,method="DOP853",
        rtol=1e-10, atol=1e-12)

def exterior(w,l):
    def equations(y,u):
        r = rb +y *1j
        h = 1-k/r
        R,P = u
        dR = 1j*P/h
        dP = 1j*(Vr(r,l) - w**2)*R/h
        return [dR,dP]
    y0 = np.array([1+0j, 1j*w],dtype="complex")
    sol = solve_ivp(equations,(80,0),y0,method="DOP853", rtol=1e-10, atol=1e-12)
    return sol



# root returns the frequency as 2 parts array thats why we use x instead of w 

def wronskian(x,l):
    w = x[0]+x[1]*1j
    sol1=interior(w,l)
    R1, P1 = sol1.y[:,-1]
    sol2 =exterior(w,l)
    R2, P2= sol2.y[:,-1]
    eq = R1/P1-R2/P2
    return[eq.real,eq.imag]
# root solves buoth part as a coupled differential equaiton rather than one because it cant do both at th esmae time 
omegas = [
    (2, 0.3669453464982231 - 0.001088117492471451j),
    (3, 0.5614522644835996 - 0.0018310847003296645j),
    (4, 0.7477161459158329 - 0.0021517291579136438j),
    (5, 0.9305166255711251 - 0.0023135494920725908j),
]
for l,w in omegas:
    sol = root(
        wronskian,
        [w.real, w.imag],
        args=(l,),
        tol=1e-10
    )
    omega = sol.x[0] + 1j*sol.x[1]
    print("l =", l)
    print("Omega:", omega)
    plt.scatter(omega.real,omega.imag,color="red",s=80)
    plt.scatter(w.real,w.imag,marker="x",color="red")
    

plt.grid(True)
plt.show()
