from model import *
def parts(b): 
    P=b[oP:oT].reshape(nC,nC); return b[:nL],b[oC:oC+nC],b[oLC:oLC+nL*nC].reshape(nL,nC),P+P.T
def gen(b): return b[oT:oT+nT*13].reshape(nT,13),b[-2:],b[oN:oN+13]
def cstat(c,G):
    T,q,_=G; k=ST[:,c].sum(1); u=quad(co[c].sum()); return T[np.arange(nT),k].sum()+q[0]*u[0]+q[1]*u[1]
def climb(l,c,L,C,LC,P,G,ban=(),minsp=2,maxsp=5,rng=random):
    """best single-swap ascent; c = list of card indices"""
    v=C+LC[l]; c=list(c); bad=np.zeros(nC,bool); bad[list(ban)]=True
    while 1:
        sP=P[:,c].sum(1); ns=ISP[c].sum(); best=(1e-9,None)
        T,qd,nv=G; ov=HM[l][:,c].sum(1); k0=ST[:,c].sum(1); t0=co[c].sum(); g0=cstat(c,G)
        for i,x in enumerate(c):
            kk=k0[:,None]-ST[:,[x]]+ST; u=quad(t0-co[x]+co); extra=T[np.arange(nT)[:,None],kk].sum(0)+qd[0]*u[0]+qd[1]*u[1]-g0+nv[12-np.minimum(12,(ov[:,None]-HM[l][:,[x]]+HM[l]).max(0))]-nv[12-ov.max()]
            g=v+sP-P[:,x]-(v[x]+sP[x])+extra; g=np.where(bad,-9,g); g[c]=-9
            n2=ns-ISP[x]+ISP; g=np.where((n2<minsp)|(n2>maxsp),-9,g)
            j=int(g.argmax())
            if g[j]>best[0]: best=(g[j],(i,j))
        if best[1] is None: break
        c[best[1][0]]=best[1][1]
    return sorted(c), L[l]+v[c].sum()+P[np.ix_(c,c)].sum()/2+cstat(c,G)+G[2][nov(l,c)]
ISP=np.array([CD[c]['type']=='spell' for c in CARDS],int)
def field():
    P=players(); c=collections.Counter()
    for p in P:
        if p['ev'] in('Q3','Main'):
            for d in p['k']:
                if d in PS: c[d]+=2 if p['ev']=='Main' else 1
    t=sum(c.values()); w={d:.75*n/t for d,n in c.items()}; T=sum(r[2]**.5 for r in W)
    for l,cs,n in W: w[(l,cs)]=w.get((l,cs),0)+.25*n**.5/T
    return list(w),np.array(list(w.values()))
PS=set(POOL)
def posterior(X,y,rng,k,var=VAR):
    """perturb-and-MAP style draws: Poisson-reweighted data (bootstrap)"""
    out=[]
    for _ in range(k):
        r=np.repeat(np.arange(len(y)),rng.poisson(1,len(y))); out.append(fit(X[r],y[r],var))
    return out
