import Origin_wave_function as wf
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
#TODO edit the code so that is correctly calcualtes the error
# between the wave function and the wkb in region 1 and region2
radiuses = np.geomspace(100*wf.r0,wf.r2,1000)
result_wkb = []
for r in radiuses:
    result_wkb.append(wf.wkb(r,wf.l,wf.w)[0])

sol = wf.solv_R([wf.r0, wf.r2],wf.y0,radiuses,wf.w,wf.l)
R_normal = sol.y[0]/sol.y[0][-1]
wkb_normal = [x/result_wkb[-1] for x in result_wkb]
error = [np.abs(y-x)/np.abs(x) *100 for x ,y in zip(R_normal,wkb_normal)]
fig, ax = plt.subplots(1, 3, figsize=(18, 5))

fig.suptitle(
    r"UCO Interior Wavefunction Comparison ($\ell=2$)",
    fontsize=16,
    fontweight="bold"
)

# Relative error
ax[0].loglog(radiuses, error, color="crimson", linewidth=2)

ax[0].set_title("Relative Error of the WKB Approximation", fontsize=12)
ax[0].set_xlabel(r"Radial coordinate $r$", fontsize=12)
ax[0].set_ylabel("Relative error (%)", fontsize=12)
ax[0].grid(True, which="both", alpha=0.25)

# Normalized wavefunctions
ax[1].plot(radiuses, np.abs(R_normal),
           label="Numerical solution", color="royalblue", linewidth=2)

ax[1].plot(radiuses, np.abs(wkb_normal),
           label="WKB approximation", color="darkorange",
           linewidth=2, linestyle="--")

ax[1].set_title("Normalized Interior Wavefunctions", fontsize=12)
ax[1].set_xlabel(r"Radial coordinate $r$", fontsize=12)
ax[1].set_ylabel(r"$|R(r)/R(r_b)|$", fontsize=12)
ax[1].legend(fontsize=10)
ax[1].grid(True, alpha=0.25)
# Log-log wavefunction comparison
ax[2].loglog(radiuses, np.abs(R_normal),
             label="Numerical solution", color="royalblue", linewidth=2)

ax[2].loglog(radiuses, np.abs(wkb_normal),
             label="WKB approximation", color="darkorange",
             linewidth=2, linestyle="--")

ax[2].set_title("Log-Log Wavefunction Comparison", fontsize=12)
ax[2].set_xlabel(r"Radial coordinate $r$", fontsize=12)
ax[2].set_ylabel(r"$|R(r)/R(r_b)|$", fontsize=12)
ax[2].legend(fontsize=10)
ax[2].grid(True, which="both", alpha=0.25)
plt.tight_layout()
plt.savefig("WKB_wavefunction_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

