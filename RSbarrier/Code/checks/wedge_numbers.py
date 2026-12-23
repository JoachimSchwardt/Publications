import numpy as np
from scipy.optimize import brentq
al=4.27
r3s=0.25*(1-np.sqrt(3/(2*al)))
if __name__=='__main__': print('KS r3* =',r3s,' (r1,r2)=',0.5+r3s,0.5-2*r3s)
def cs(r3,de): return 2*de/3,(4*r3-1)/3,4*r3-2*de
def Vann_d(q,r3,de):
    r=np.array([0.5+r3-de,0.5-2*r3+de,r3]); c1,c2,c3=cs(r3,de)
    S=np.array([[-1,-1,1],[1,-1,-1],[3,3,1]])
    y=c1*S[:,0]*q+c2*S[:,1]*q**2+c3*S[:,2]*q**3
    yp=c1*S[:,0]+2*c2*S[:,1]*q+3*c3*S[:,2]*q**2
    ypp=2*c2*S[:,1]+6*c3*S[:,2]*q
    V1=-np.arctanh(q)+al*np.sum(r*yp/(1+y))
    V2=-1/(1-q*q)+al*np.sum(r*(ypp/(1+y)-yp**2/(1+y)**2))
    return V1,V2
def liquid_exists(r3,de):
    # liquid = local max of V_ann at small q: V1 changes sign + -> - before q=0.6
    qs=np.linspace(-0.25+1.234e-5,0.6,8001); V1=np.array([Vann_d(q,r3,de)[0] for q in qs])
    up=np.where((V1[:-1]<0)&(V1[1:]>0))[0]   # saddle = minimum of V
    return len(up)>0
def spinodal(r3,sign=1):
    lo,hi=0.0,0.2
    if not liquid_exists(r3,0.0): return np.nan
    for _ in range(30):
        mid=0.5*(lo+hi)
        if liquid_exists(r3,sign*mid): lo=mid
        else: hi=mid
    return sign*lo
if __name__=='__main__':
    print(' r3    kappa   dw_cubic  dw_apexDE  dw_ann(+)  dw_ann(-)   Delta_post(cubic) Delta4(exact d)')
    for r3 in [0.105,0.11,0.12,0.14,0.16,0.18,0.2,0.22,0.24]:
        c1,c2,c3=cs(r3,0); k=6*al*c2**2
        dw=(1-k)/(4*al*c3); dwa=(1-k)/(4*al*np.sqrt(c3**2-2*c2**2*(1+c2)))
        a=1-k; b=al*c3**2; d=-1/12-k/4*(1+2*c2)-k**2*(1+c2)**2/(4*(1-k))
        D3=a**3/(54*b**2)
        disc=9*b*b+16*a*d
        if disc>0:
            q4=(-3*b+np.sqrt(disc))/(8*d) if d!=0 else a/(3*b); D4=-(-a/2*q4**2+b*q4**3+d*q4**4)
        else: D4=np.nan
        print(f"{r3:.3f} {k:.4f} {dw:.5f} {dwa:.5f} {spinodal(r3,1):.5f} {spinodal(r3,-1):.5f} {D3:.6f} {D4:.6f}  d={d:.4f}")
