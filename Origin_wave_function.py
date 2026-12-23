import definitions as p
import numpy as np
from scipy.integrate import quad, solve_ivp
# Assuming that the wave function behaves as C*r^alpha
# therefore |R(r)|  =Cr^alpha, and therefore to find alpha sicne we dont know C
# we find 2 solutions and divide them R1 = C*r1^alpha R2 = C*r2^alpha
# dividing the two we get |R1|/|R2| = (r1/r2)^alpha
# taking the natural log we get alpha = log(|R1|/|R2|) / log(r1/r2)

# in the following we evaluate the wave function at two point close to the origin
# in order to find theta
l =2
w = 0.4086426878018886 - 0.20321248946999035j
def integrand(r,l,w):
    return np.sqrt(p.Q(r,l,w,p.uco_potential)) * p.drstar_dr(r,p.uco_f,p.uco_g)


theta1, erorr1= quad(integrand,0.00001,p.rb, args=(l,w),complex_func=True)
amplitude1 = (p.Q(0.00001,l,w,p.uco_potential))**-0.25
result1 = amplitude1 * np.exp(-1j*theta1)


theta2, erorr2= quad(integrand,0.0001,p.rb, args=(l,w),complex_func=True)
amplitude2 = (p.Q(0.0001,l,w,p.uco_potential))**-0.25
result2 = amplitude2 * np.exp(-1j*theta2)
alpha = np.log(abs(result1/result2))/np.log(0.00001/0.0001)
y0 = [1+0j, 0j]
def equations(r,y):
    R, P= y
    dR = P*p.drstar_dr(r,p.uco_f,p.uco_g)
    dP = (p.uco_potential(r,l) - w**2)*p.drstar_dr(r,p.uco_f,p.uco_g)*R
    return [dR,dP]

sol = solve_ivp(
    equations, (1e-7, 0.001), y0,
    t_eval=[1e-5, 1e-4],
    rtol=1e-9,
    atol=1e-11
)

R1, R2 = sol.y[0]

alpha = np.log(abs(R2/R1))/np.log(10)
print(alpha)