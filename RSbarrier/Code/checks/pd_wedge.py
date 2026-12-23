import numpy as np, sys
def run(alpha,r3,de,P=100000,sweeps=800,seed=0):
    rng=np.random.default_rng(seed)
    r=np.array([0.5+r3-de,0.5-2*r3+de,r3]); c1=2*de/3; c2=(4*r3-1)/3; c3=4*r3-2*de
    h=rng.normal(0,0.01,P); traj=[]
    for sw in range(sweeps):
        d=rng.poisson(3*alpha,P); tot=d.sum(); owner=np.repeat(np.arange(P),d)
        t=rng.choice([1,2,3],size=tot,p=r); own=rng.random(tot)<t/3
        si=np.where(own,1,-1); rem=t-own; jp=rng.random(tot)<rem/2
        sj=np.where(jp,1,-1); sk=np.where(rem-jp>0,1,-1)
        tj=np.tanh(sj*h[rng.integers(0,P,tot)]); tk=np.tanh(sk*h[rng.integers(0,P,tot)])
        X=(c1+c2*(tj+tk)+c3*tj*tk)/(1+c1*(tj+tk)+c2*tj*tk)
        u=si*np.arctanh(np.clip(X,-1+1e-15,1-1e-15))
        h=np.clip(np.bincount(owner,weights=u,minlength=P),-30,30)
        if sw%50==49: traj.append(np.tanh(h).mean())
    return traj
alpha=4.27; r3=0.11
for de in [float(x) for x in sys.argv[1:]]:
    tr=run(alpha,r3,de)
    print(f"delta={de}: q every 50 sweeps:", " ".join(f"{x:.4f}" for x in tr), flush=True)
