import definitions as p
import numpy as np
from scipy.integrate import quad, solve_ivp
#   In the following we investigate the power-law behavour of the WKB approximation
# and the numerical solutionnear the origin. Additionally we find the relative
# error between the two solutions.

# Assuming that both solutions behave as Cr^alpha
# we evaluate both solutions at two radii near the origin R1 = R(r1) and
# R2 = R(r2) and then take the ratio R1/R2 to eliminate the unknown constant.
# To calculate alpha we use the following formula alpha = log(|R1|/|R2|) / log(r1/r2)
# In order to calculate the relative error we compare the normalized complex wavefunctions 
# by taking r1 to be our reference radius and we use the following formula
# rel_errpr  = abs((WKB_RATIO - NUMERICAL_RATIO))/ABS(NUMERICAL_RATIO)* 100%
# where each ratio is defined as R2/R1 = R(r2)/R(r1) for the coresponding wavefucntion.
# Results and conclusions
# We find that the power law behaviour of the wkb approximation is C1r^2.73
# while the numerical solution is C2r^3. This is consistent with our analytical predictions.
# Additionally we find that the relative error is 46% at r = 1e-4 and reference radius r = 1e-5.
# The relative error increases as the ratio r2/r1 increases near the origin.
# The increase in error is due to the difference in power-law exponents.
l =2
w = 0.4086426878018886 - 0.20321248946999035j
r1 = 1e-5
r2 = 1e-4
r0 =0.0000001
def integrand(r,l,w):
    return np.sqrt(p.Q(r,l,w,p.uco_potential)) * p.drstar_dr(r,p.uco_f,p.uco_g)


theta1, erorr1= quad(integrand,r1,p.rb, args=(l,w),complex_func=True)
amplitude1 = (p.Q(r1,l,w,p.uco_potential))**-0.25
result1 = amplitude1 * np.exp(-1j*theta1)


theta2, erorr2= quad(integrand,r2,p.rb, args=(l,w),complex_func=True)
amplitude2 = (p.Q(r2,l,w,p.uco_potential))**-0.25
result2 = amplitude2 * np.exp(-1j*theta2)
alpha_wkb = np.log(abs(result1/result2))/np.log(0.00001/0.0001)
y0 = [1+0j, 0j]
def equations(r,y):
    R, P= y
    dR = P*p.drstar_dr(r,p.uco_f,p.uco_g)
    dP = (p.uco_potential(r,l) - w**2)*p.drstar_dr(r,p.uco_f,p.uco_g)*R
    return [dR,dP]

sol = solve_ivp(
    equations, (r0, 0.001), y0,
    t_eval=[r1, r2],
    rtol=1e-9,
    atol=1e-11
)


R1, R2 = sol.y[0]
difference_wkb = result2/result1
difference_numerical =  R2/R1

rel_error = (np.abs(difference_wkb-difference_numerical))/np.abs(difference_numerical) * 100
alpha_numerical =  np.log(np.abs(R1/R2))/np.log(1e-5/1e-4) 
print("The exact wave function behaves as C1r to the {}".format(alpha_numerical))
print(" The WKB function behaves as C2r to the: {}".format(alpha_wkb))
print("The Complex wave function difference is: {}".format(rel_error))

