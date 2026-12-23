import sympy as sp
q,al,r3,de=sp.symbols('q alpha r3 delta')
p1,p2,p3=sp.symbols('phi1 phi2 phi3')
c1,c2,c3=sp.symbols('c1 c2 c3')
# r in terms of c: c1=(-r1+r2+3r3)/3, c2=(-r1-r2+3r3)/3, c3=r1-r2+r3, r1+r2+r3=1
r1,r2,r3s=sp.symbols('r1 r2 r3s')
sol=sp.solve([sp.Eq(c1,(-r1+r2+3*r3s)/3),sp.Eq(c2,(-r1-r2+3*r3s)/3),sp.Eq(c3,r1-r2+r3s)],[r1,r2,r3s],dict=True)[0]
print('r(c)=',sol, ' sum=',sp.simplify(sum(sol.values())))
S={1:(-1,-1,1),2:(1,-1,-1),3:(3,3,1)}  # (S1,S2,S3) per type
H=-(1+q)/2*sp.log((1+q)/2)-(1-q)/2*sp.log((1-q)/2)
Vann=H-sp.log(2)+al*sum([ [sol[r1],sol[r2],sol[r3s]][t-1]*sp.log(1+p1*S[t][0]*q+p2*S[t][1]*q**2+p3*S[t][2]*q**3) for t in (1,2,3)])
ser=sp.expand(sp.series(Vann,q,0,5).removeO())
g1=sp.factor(ser.coeff(q,1)); A=sp.factor(-2*ser.coeff(q,2)); B=sp.factor(ser.coeff(q,3)); D=sp.expand(ser.coeff(q,4))
print('g1=',g1); print('A=',sp.expand(A)); print('B=',sp.expand(B)); print('D=',sp.collect(D,al))
# claimed forms
A_cl=1-6*al*c2*p2+3*al*p1**2*(1+2*c2)
B_cl=al*(c3*(p3-3*p1*p2+2*p1**3)+c1*p1*(7*p1**2-6*p2))
D_cl=-sp.Rational(1,12)-sp.Rational(3,2)*al*p2**2*(1+2*c2)-3*al*c2*p1*p3+3*al*p1**2*p2*(2+7*c2)-sp.Rational(3,4)*al*p1**4*(7+20*c2)
print('check A',sp.simplify(A-A_cl),' B',sp.simplify(B-B_cl),' D',sp.simplify(D-D_cl))
# posterior
post={p1:c1,p2:c2,p3:c3}
print('posterior B',sp.expand(B_cl.subs(post)),' D',sp.expand(D_cl.subs(post)))
