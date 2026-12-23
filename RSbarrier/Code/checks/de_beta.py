import sympy as sp
c1,c2,c3,yj,yk,e=sp.symbols('c1 c2 c3 y_j y_k epsilon')
tj,tk=sp.tanh(yj),sp.tanh(yk)
X=(c1+c2*(tj+tk)+c3*tj*tk)/(1+c1*(tj+tk)+c2*tj*tk)
u=sp.atanh(X)
# Taylor expand in y to 3rd order
ue=sp.expand(sp.series(u.subs({yj:e*yj,yk:e*yk}),e,0,4).removeO().subs(e,1))
poly=sp.Poly(ue,yj,yk)
coef={m:sp.simplify(poly.coeff_monomial(yj**m[0]*yk**m[1])) for m in [(0,0),(1,0),(1,1),(2,0),(2,1),(3,0)]}
for m,v in coef.items(): print(m, sp.factor(v))
# DE at c1=0: mean and variance eqs with Nishimori moments, at kappa=1
al,mu,k3=sp.symbols('alpha mu kappa3',positive=True)
cc={c1:0}
u10,u11,u21,u30=[coef[m].subs(cc) for m in [(1,0),(1,1),(2,1),(3,0)]]
kap=6*al*c2**2
M1=mu; M2=mu  # +O(mu^2) where it multiplies O(mu)
M3=k3+3*mu**2; M4=k3+3*mu**2   # kappa4=kappa3 at this order
# kappa3 fixed point: k3 = 3 al c2^4 (2 k3 + 12 mu^2)
k3sol=sp.solve(sp.Eq(k3,3*al*c2**4*(2*k3+12*mu**2)),k3)[0]
print('kappa3 =',sp.factor(k3sol))
mean2=3*al*(c3**2*mu**2*u11/c3 + 2*u21*c2*M2*M1 + 2*u30*c2*M3)  # O(mu^2) part of E h'
beta=sp.factor(sp.simplify((mean2/mu**2).subs(k3,k3sol)))
print('beta(kappa) =',beta)
al1=sp.solve(sp.Eq(kap,1),al)[0]
print('beta at kappa=1:',sp.factor(sp.simplify(beta.subs(al,al1))), ' ; 3 alpha*[c3^2-2c2^2(1+c2)] at kappa=1:',sp.factor((3*al*(c3**2-2*c2**2*(1+c2))).subs(al,al1)))
# variance equation consistency: v' = 3 al E[u^2] to O(mu^2) ; need v'-v = (kappa-1)(mu+k3/3) + R mu^2 ; consistency requires R = beta at kappa=1
Eu2 = c2**2*(2*(mu+k3/3+mu**2)+2*c2*mu**2) + c3**2*mu**2 + 2*c2*(2*u30*(M4)+2*u21*mu**2)
R=sp.simplify(((3*al*Eu2 - kap*(mu+k3/3))/mu**2).subs(k3,k3sol))
print('R at kappa=1 :',sp.factor(sp.simplify(R.subs(al,al1))))
