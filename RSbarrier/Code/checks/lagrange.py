import sympy as sp
h,q=sp.symbols('h q')
c=sp.symbols('chi1:7')
# Phi(h)-Phi(0) series, chi1 = q_para
Phi=sum(c[n-1]*h**n/sp.factorial(n) for n in range(1,7))
# V^{(n)} at q_para via derivative of -1/Phi''(h) wrt q with dh/dq=1/Phi''
P2=sp.diff(Phi,h,2)
Vn={2:-1/P2}
for n in range(3,7):
    Vn[n]=sp.simplify(sp.diff(Vn[n-1],h)/P2)
for n in range(2,7):
    print(n, sp.factor(sp.simplify(Vn[n].subs(h,0))))
# check by direct inversion: q(h)=Phi'(h); V(q)=Phi-h q at saddle
dq=sp.symbols('dq')
# invert dq = Phi'(h)-chi1
a=sp.symbols('a1:6')
hs=sum(a[k]*dq**(k+1) for k in range(5))
eq=sp.expand(sp.series((sp.diff(Phi,h)-c[0]).subs(h,hs)-dq,dq,0,6).removeO())
sol=sp.solve([eq.coeff(dq,k) for k in range(1,6)],a,dict=True)[0]
hs=hs.subs(sol)
V=sp.series((Phi-h*(c[0]+dq)).subs(h,hs),dq,0,6).removeO()
for n in range(2,6):
    print('direct',n,sp.factor(sp.simplify(V.coeff(dq,n)*sp.factorial(n)-Vn[n].subs(h,0))))
