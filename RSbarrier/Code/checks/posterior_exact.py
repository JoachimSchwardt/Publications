import sympy as sp
al,c2,c3,k=sp.symbols('alpha c2 c3 kappa',real=True)
kap=6*al*c2**2
mu1=1/(1-kap)
mu2=(1+kap*c2)/(1-kap)**3
mu3=(3*mu2*mu1*(1+kap*c2**2)-2*mu1**3)/(1-kap*c2**2)
chi2=mu1
chi3=6*al*c3**2/(1-kap)**3
hppp=3*al/(1-kap)*(4*c2**2*(c2**2-1)*mu3+12*c2**3*(c2-1)*mu2*mu1+6*c3**2*chi3*mu1)
chi4=hppp-2*mu3
d=sp.simplify((chi4/chi2**4-3*chi3**2/chi2**5)/24)
dann=-sp.Rational(1,12)-sp.Rational(3,2)*al*c2**2*(1+2*c2)   # posterior, c1=0 (from annealed.py, c1=0)
print('d_ann(c1=0)=',sp.expand(dann))
diff=sp.simplify(d-dann)
print('d_quenched - d_ann =',sp.factor(diff))
# singular part near kappa->1 : multiply by (1-kap)
al_of=sp.solve(sp.Eq(kap,k),al)[0]
ds=sp.factor(sp.simplify((d*(1-kap)).subs(al,al_of)))
print('(1-kappa)*d at kappa->1:',sp.factor(sp.limit(ds,k,1)))
# numbers at point A and near KS
for (aa,r3) in [(4.27,0.2),(4.27,0.15),(4.27,0.12),(4.27,0.105)]:
    vals={al:aa,c2:(4*r3-1)/3.,c3:4*r3}
    print(r3,'kappa=',float(kap.subs(vals)),'d=',float(d.subs(vals)),'d_ann=',float(dann.subs(vals)),'chi4=',float(chi4.subs(vals)))
# S = N Var_F(N Var q) from chi4 = J4 - 3S, J4 from annealed
J4=24*dann*chi2**4+3*chi3**2/chi2
S=sp.factor(sp.simplify((J4-chi4)/3))
print('S=',S)
print('S*(1-kap)^5 at kappa->1:',sp.factor(sp.limit(sp.simplify((S*(1-kap)**5).subs(al,al_of)),k,1)))
