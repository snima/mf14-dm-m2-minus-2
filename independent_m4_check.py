"""Independent check (fresh code, no shared evaluator) for m=4: approximate a degree-14 target
by polynomials computed with EXACTLY 4 multiplications from {1,x}; show the error -> 0 as eps -> 0."""
import json, mpmath as mp
mp.mp.dps = 220
cert = json.load(open('cert_m4_d14.json'))
P = cert['P_bits']; s = mp.mpf(2)**(-P)
n = cert['n_params']; free = cert['free_indices']; fixed = cert['fixed_indices']
z0 = [mp.mpc(0)]*n
for k,g in enumerate(fixed): z0[g] = mp.mpc(int(cert['fixed_re'][k]), int(cert['fixed_im'][k]))*s
for j,g in enumerate(free): z0[g] = mp.mpc(int(cert['u0_re'][j]), int(cert['u0_im'][j]))*s

def pmul(A,B):
    C=[mp.mpc(0)]*(len(A)+len(B)-1)
    for i,a in enumerate(A):
        for j,b in enumerate(B): C[i+j]+=a*b
    return C
def lin(coefs, polys):
    L=max(len(p) for p in polys); out=[mp.mpc(0)]*L
    for c,p in zip(coefs,polys):
        for i,v in enumerate(p): out[i]+=c*v
    return out
def dag(z, eps, scale):
    # explicit DAG: start from 1 and x; free linear combos; exactly 4 multiplications
    one=[mp.mpc(1)]; y=[mp.mpc(0), mp.mpc(eps)]       # eps*x is a linear combination of x
    q=[one,y]; mults=0
    q2=pmul(y,y); mults+=1; q.append(q2)
    idx=0
    for k in range(3,6):                              # q3,q4,q5 -> 3 more multiplications
        a=z[idx:idx+k-1]; idx+=k-1; b=z[idx:idx+k-1]; idx+=k-1
        L=lin(a,q[1:k]); R=lin(b,q[1:k]); q.append(pmul(L,R)); mults+=1
    c=z[idx:idx+6]; assert mults==4 and idx+6==n
    return lin([scale*ci for ci in c], q), mults
d=14
target=[mp.mpf(k+1) for k in range(d+1)]
for eps in [mp.mpf('1e-3'),mp.mpf('1e-6'),mp.mpf('1e-9'),mp.mpf('1e-12')]:
    z=list(z0); scale=target[d]/eps**d
    w=[target[k]/target[d]*eps**(d-k) for k in range(d)]+[mp.mpf(1)]
    def F(zz):
        p,_=dag(zz,eps,scale); 
        # normalised coefficients: p_k*eps^(d-k)/... -> compare p_k to target_k directly
        return [p[k]-target[k] for k in range(d+1)]
    for it in range(30):                              # Newton with finite-difference Jacobian on free vars
        r=F(z); 
        if max(abs(v) for v in r)<mp.mpf('1e-40')*max(1,abs(target[d])): break
        J=mp.matrix(d+1,d+1)
        for jj,g in enumerate(free):
            zz=list(z); h=mp.mpf('1e-30')*(1+abs(z[g])); zz[g]+=h
            rr=F(zz)
            for i in range(d+1): J[i,jj]=(rr[i]-r[i])/h
        st=mp.lu_solve(J,-mp.matrix(r))
        for jj,g in enumerate(free): z[g]+=st[jj]
    p,m_=dag(z,eps,scale)
    print(f"eps={mp.nstr(eps,2)} mults={m_} prefix_err={mp.nstr(max(abs(p[k]-target[k]) for k in range(d+1)),3)} tail_max={mp.nstr(max(abs(p[k]) for k in range(d+1,17)),3)} (len={len(p)})")
