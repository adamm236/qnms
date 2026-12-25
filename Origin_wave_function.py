import definitions as p
import numpy as np
from scipy.integrate import quad, solve_ivp

#   In the following we investigate the power-law behaviour of the WKB approximation
# and the numerical solution near the origin. Additionally we find the relative
# error between the two solutions, and the relative error between the logarithmic 
# derivatives.

# Assuming that both solutions behave as Cr^alpha
# we evaluate both solutions at two radii near the origin R1 = R(r1) and
# R2 = R(r2) and then take the ratio R1/R2 to eliminate the unknown constant.
# To calculate alpha we use the following formula alpha = log(|R1|/|R2|) / log(r1/r2)
# In order to calculate the relative error we compare the normalized complex wavefunctions 
# by taking r1 to be our reference radius and we use the following formula
# rel_error = abs((WKB_RATIO - NUMERICAL_RATIO))/ABS(NUMERICAL_RATIO)* 100%
# where each ratio is defined as R2/R1 = R(r2)/R(r1) for the corresponding wavefunction.
# To calculate the error in the lograthmic error we use the same equation above, and the ratios are defined
# as P(r0)/R(r) where P(r) is the derivative of the wave function and R is the wave function at r.

# Results and conclusions
# We find that the power law behaviour of the WKB approximation is C1r^2.73
# while the numerical solution is C2r^3. This is consistent with our analytical predictions.
# Additionally we find that the relative error is 46% at r = 1e-4 and reference radius r = 1e-5.
# The relative error increases as the ratio r2/r1 increases near the origin.
# The increase in error is due to the difference in power-law exponents.
# 

l =5
w = 1.0347919143380662 - 0.26324669848317167j
r1 = 3
r2 = p.rb
r0 =0.00000000001


def wkb(r,l,w):
    
    def integrand(r,l,w):
        return np.sqrt(p.Q(r,l,w,p.uco_potential)) * p.drstar_dr(r,p.uco_f,p.uco_g)
    jac = p.drstar_dr(r, p.uco_f, p.uco_g)
    dr = 1e-8
    theta, error= quad(integrand,r,p.rb, args=(l,w),complex_func=True)

    amplitude = (p.Q(r,l,w,p.uco_potential))**-0.25
    damplitude = (p.Q(r,l,w,p.uco_potential))**-(1.25)
    R = amplitude * np.exp(-1j*theta)
    dv =  (p.uco_potential(r+dr,l )-p.uco_potential(r,l))/dr
    P = 0.25*(damplitude)*dv*np.exp(-1j*theta)/jac+1j*np.sqrt(p.Q(r,l,w,p.uco_potential))*R
    return R, P, P/R





result1 = wkb(r1,l,w)
result2 = wkb(r2,l,w)
alpha_wkb = np.log(abs(result1[0]/result2[0]))/np.log(r1/r2)




y0 = [1+0j, 0j]
def equations(r,y,w,l):
    R, P = y
    dR = P*p.drstar_dr(r,p.uco_f,p.uco_g)
    dP = (p.uco_potential(r,l) - w**2)*p.drstar_dr(r,p.uco_f,p.uco_g)*R
    return [dR,dP]
def solv_R(interval,y_initial,teval,w,l):
    return solve_ivp(
        equations, (interval[0], interval[1]), y_initial,
        t_eval=teval,
        rtol=1e-9,
        atol=1e-11,args=(w,l,)
    )


R1, R2 = solv_R([r0,p.rb],y0,[r1,r2],w,l).y[0]
P1, P2 = solv_R([r0,p.rb],y0,[r1,r2],w,l).y[1]
log_d1,log_d2  = P1/R1 ,P2/R2

difference_wkb = result2[0]/result1[0]
difference_numerical =  R2/R1



log_deriviative_error1 =np.abs(result1[2]- log_d1)/np.abs(log_d1)* 100 
log_deriviative_error2 =np.abs(result2[2]- log_d2)/np.abs(log_d2)* 100 
rel_error = np.abs(difference_wkb-difference_numerical)/np.abs(difference_numerical) * 100
alpha_numerical =  np.log(np.abs(R1/R2))/np.log(r1/r2) 
rt = p.fine_r0([w.real,w.imag],l)
print(rt.x)
#print("The difference in the logarithmic derivative is at r = {} =  {}".format(r1 , log_deriviative_error1))
#print("The difference in the logarithmic derivative is at r = {}= {}".format(r2 , log_deriviative_error1))
#print("The exact wave function behaves as C1r to the {}".format(alpha_numerical))
#print(" The WKB function behaves as C2r to the: {}".format(alpha_wkb))
#print("The Normalized Complex wave function difference is: {}".format(rel_error))