# Toy estimate: wedge half-width (symmetric approx., c3=4 r3) of posterior BP with messages amplified by s,
# boundary (1-s kappa)^2 = 4 s^2 beta g, evaluated at the spin-glass edge s = kappa^(-1/2). Section "Beyond posterior BP".
import numpy as np
from scipy.optimize import brentq
a=4.27
def coeffs(r3):
    c2=(4*r3-1)/3; c3=4*r3; k=6*a*c2**2
    bt=c3**2+2*c2**3*(c2-1)+2*c2**2*(c2**2-1)+4*k*c2**4*(c2**2-1)/(1-k*c2**2)
    return c2,c3,k,3*a*bt
def delta(r3,s):
    c2,c3,k,b=coeffs(r3)
    f=lambda c1:(1-s*k)**2-4*s*s*b*3*a*c1*np.arctanh(c1)
    c1=brentq(f,1e-9,0.5); return 1.5*c1
print(" r3    kappa   s_SG   delta_post  delta_amp  ratio")
for r3 in [0.11,0.12,0.15,0.2,0.245]:
    c2,c3,k,b=coeffs(r3); s=k**-0.5
    d0=delta(r3,1); d1=delta(r3,s)
    print(f"{r3:.3f} {k:.4f} {s:6.3f} {d0:.4f} {d1:.4f} {d0/d1:.2f}")
