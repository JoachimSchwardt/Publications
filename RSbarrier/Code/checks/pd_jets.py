import numpy as np, sys
rng=np.random.default_rng(1)
def mul(a,b):
    c=np.zeros(np.broadcast(a,b).shape)
    for n in range(4):
        for i in range(n+1): c[...,n]+=a[...,i]*b[...,n-i]
    return c
def recip(b):
    r=np.zeros_like(b); r[...,0]=1/b[...,0]
    for n in range(1,4):
        s=sum(b[...,i]*r[...,n-i] for i in range(1,n+1)); r[...,n]=-s*r[...,0]
    return r
def compose(a,f0,f1,f2,f3):
    d1,d2,d3=a[...,1],a[...,2],a[...,3]
    out=np.zeros_like(a); out[...,0]=f0; out[...,1]=f1*d1
    out[...,2]=f1*d2+f2*d1**2/2; out[...,3]=f1*d3+f2*d1*d2+f3*d1**3/6; return out
def jtanh(a):
    t=np.tanh(a[...,0]); return compose(a,t,1-t*t,-2*t*(1-t*t),-2*(1-t*t)*(1-3*t*t))
def jatanh(a):
    x=a[...,0]; w=1-x*x; return compose(a,np.arctanh(x),1/w,2*x/w**2,(2+6*x*x)/w**3)
def run(alpha,r3,delta,P=60000,sweeps=70,avg=30):
    r=np.array([0.5+r3-delta,0.5-2*r3+delta,r3]); c1=2*delta/3; c2=(4*r3-1)/3; c3=4*r3-2*delta
    h=np.zeros((P,4)); h[:,0]=rng.normal(0,0.01,P)
    src=np.zeros(4); src[1]=1.0
    acc=[]
    for sw in range(sweeps):
        d=rng.poisson(3*alpha,P); tot=d.sum()
        owner=np.repeat(np.arange(P),d)
        t=rng.choice([1,2,3],size=tot,p=r)
        # own sign + with prob t/3; others: remaining pluses
        u_own=rng.random(tot)<t/3
        si=np.where(u_own,1,-1); rem=t-u_own  # pluses left for j,k
        # j gets + with prob rem/2
        sj_plus=rng.random(tot)<rem/2; sj=np.where(sj_plus,1,-1); sk=np.where(rem-sj_plus>0,1,-1)
        hj=h[rng.integers(0,P,tot)]; hk=h[rng.integers(0,P,tot)]
        tj=jtanh(sj[:,None]*hj); tk=jtanh(sk[:,None]*hk)
        num=c1+c2*(tj+tk)+c3*mul(tj,tk); num[:,0]+=0; 
        den=c1*(tj+tk)+c2*mul(tj,tk); den[:,0]+=1
        # add constants properly: num has c1 in all components -> fix
        num=c2*(tj+tk)+c3*mul(tj,tk); num[:,0]+=c1
        X=mul(num,recip(den)); u=jatanh(X)*si[:,None]
        hn=np.stack([np.bincount(owner,weights=u[:,n],minlength=P) for n in range(4)],1); hn+=src
        h=hn
        if sw>=sweeps-avg:
            m=jtanh(h); acc.append([m[:,0].mean(),m[:,1].mean(),2*m[:,2].mean(),6*m[:,3].mean()])
    acc=np.array(acc); return acc.mean(0),acc.std(0)/np.sqrt(len(acc))
if __name__=="__main__":
    alpha=4.27
    for (r3,de) in [(0.2,0.0),(0.15,0.0),(0.2,0.03)]:
        mean,err=run(alpha,r3,de)
        c1=2*de/3; c2=(4*r3-1)/3; c3=4*r3-2*de; k=6*alpha*c2**2
        print(f"r3={r3} delta={de}: chi1..4 = {mean} +- {err}")
        print(f"   predictions (c1=0 exact): chi2={1/(1-k):.5f} chi3={6*alpha*c3**2/(1-k)**3:.4f}; q_para lead={3*alpha*c1**2/(1-k):.5f}")
