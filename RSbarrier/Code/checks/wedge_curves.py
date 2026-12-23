import numpy as np, sys
from scipy.optimize import brentq
sys.path.insert(0,'.')
from wedge_numbers import liquid_exists
al=4.27; r3s=0.25*(1-np.sqrt(3/(2*al)))
def btilde(c2,c3,k): return c3**2+2*c2**3*(c2-1)+2*c2**2*(c2**2-1)+4*k*c2**4*(c2**2-1)/(1-k*c2**2)
def F_cubic(de,r3):  # liquid exists iff >=0
    c1,c2,c3=2*de/3,(4*r3-1)/3,4*r3-2*de; k=6*al*c2**2
    return (1-k)-6*al*abs(c1)*c3
def F_de(de,r3):
    c1,c2,c3=2*de/3,(4*r3-1)/3,4*r3-2*de; k=6*al*c2**2
    return (1-k)**2-4*3*al*btilde(c2,c3,k)*3*al*c1*np.arctanh(c1)
def bnd(F,r3,s):
    xs=np.linspace(1e-7,0.2,4001); v=np.array([F(s*x,r3) for x in xs])
    i=np.where((v[:-1]>0)&(v[1:]<=0))[0][0]
    return s*brentq(lambda x:F(s*x,r3),xs[i],xs[i+1])
def ann(r3,s):
    lo,hi=0.0,0.2
    for _ in range(26):
        mid=0.5*(lo+hi)
        if liquid_exists(r3,s*mid): lo=mid
        else: hi=mid
    return s*lo
r3g=np.concatenate([np.linspace(r3s+1e-4,0.13,14),np.linspace(0.135,0.25,24)])
rows=[]
for r3 in r3g:
    row=[r3]
    for s in (1,-1):
        row+= [bnd(F_cubic,r3,s), bnd(F_de,r3,s), ann(r3,s)]
    rows.append(row)
rows=np.array(rows)
hdr='r3 cubic_p de_p ann_p cubic_m de_m ann_m'
np.savetxt('/home/user/Documents/Promotion/Publications/RSbarrier/data/wedge_r3delta.dat',rows,header=hdr,comments='',fmt='%.6f')
# (r1,r2) version: r1=1/2+r3-delta, r2=1/2-2r3+delta
out=[]
for row in rows:
    r3=row[0]; o=[r3]
    for dlt in row[1:]: o+=[0.5+r3-dlt,0.5-2*r3+dlt]
    out.append(o)
np.savetxt('/home/user/Documents/Promotion/Publications/RSbarrier/data/wedge_r1r2.dat',np.array(out),header='r3 '+' '.join(f'{n}_r1 {n}_r2' for n in hdr.split()[1:]),comments='',fmt='%.6f')
for row in rows[::3]: print(' '.join(f'{x:.5f}' for x in row))
