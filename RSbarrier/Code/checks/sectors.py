import sympy as sp
al,c2=sp.symbols('alpha c2',real=True); k=sp.symbols('kappa',positive=True)
# work with kappa and c2 independent (alpha = kappa/(6 c2^2))
alpha=k/(6*c2**2)
mu1=1/(1-k); mu2=(1+k*c2)/(1-k)**3
mu3=(3*mu2*mu1*(1+k*c2**2)-2*mu1**3)/(1-k*c2**2)
chi4c2=3*alpha/(1-k)*(4*c2**2*(c2**2-1)*mu3+12*c2**3*(c2-1)*mu2*mu1)-2*mu3
iiii=-2
iiij=-8*k/(1-k)
iijj=-6*k/(1-k)
iijk=-12*(k**2/(1-k)**3+2*k**2/(1-k)**2+c2*k/(1-k)**3)
Av=1/(1-k)
SH=3*((Av**2-1)**2*k/(1-k)+2*(Av**2*k*c2)*(Av**2-1)/(1-k)+(Av**2*k*c2)**2/(1-k))+((Av-1)**4+4*(Av-1)**3)
ijkl=-2*SH
tot=sp.simplify(iiii+iiij+iijj+iijk+ijkl)
print('sum of sectors - exact chi4(c2 part) =',sp.simplify(tot-chi4c2))
print('ijkl by subtraction:',sp.factor(sp.simplify(chi4c2-(iiii+iiij+iijj+iijk))))
print('ijkl from shapes  :',sp.factor(sp.simplify(ijkl)))
