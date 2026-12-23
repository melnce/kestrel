from common import *
import scipy.sparse as sp, scipy.sparse.linalg as sl, itertools, glob, sys
CI={c:i for i,c in enumerate(CARDS)}; LI={l:i for i,l in enumerate(LEGS)}
nC,nL=len(CARDS),len(LEGS); oC=nL; oLC=oC+nC; oP=oLC+nL*nC; oT=oP+nC*nC
co=np.array([CD[c]['cost'] for c in CARDS]); SPX=np.array([CD[c]['type']=='spell' for c in CARDS])
al=[str(CD[c].get('alignment')) for c in CARDS]
# count statistics whose value table (0..12 cards) is learned: curve, spells, alignment
ST=np.array([co<=1,co<=2,co<=3,co<=4,co>=6,co>=7,SPX,[a=='good' for a in al],[a=='evil' for a in al]],int); nT=len(ST); oN=oT+nT*13; NF=oN+13+2
HM=[np.array([[c in d[1] for c in CARDS] for d in POOL if d[0]==l],np.int16) for l in LEGS]
def nov(l,c): return 12-int(HM[l][:,c].sum(1).max())  # cards away from the nearest human list
def quad(t): u=(t-44)/8; return u,u*u
def idx(d):
    c=sorted(CI[x] for x in d[1]); l=LI[d[0]]
    return [l]+[oC+x for x in c]+[oLC+l*nC+x for x in c]+[oP+a*nC+b for a,b in itertools.combinations(c,2)]
def F(decks):
    I=[];V=[]
    for d in decks:
        c=[CI[x] for x in d[1]]; q=ST[:,c].sum(1); u=quad(co[c].sum()); i=idx(d)
        I.append(i+[oT+13*k+int(v) for k,v in enumerate(q)]+[oN+nov(LI[d[0]],c)]+[NF-2,NF-1]); V.append(np.r_[np.ones(len(i)+nT+1),u])
    n=len(I[0])
    return sp.csr_matrix((np.concatenate(V),np.concatenate(I).astype(np.int64),np.arange(0,n*len(I)+1,n)),shape=(len(I),NF))
def load(fs='12345678'):
    A,B,y=[],[],[]
    for k in fs:
        if not os.path.exists(f'r{k}.txt'): continue
        r={}
        for l in open(f'r{k}.txt'):
            p=l.split()
            if len(p)==3: r[p[0]]=float(p[1])
        for l in open(f's{k}.txt'):
            i,_,a,b=l.split()
            if i in r: A.append(pd(a));B.append(pd(b));y.append(r[i])
    return A,B,np.array(y)
VAR=(.1,.015,.002,.0005,.02,.1)  # prior variances leg, card, leg*card, pair, count tables, total cost
def fit(X,y,var=VAR):
    s=np.sqrt(np.r_[np.full(nL,var[0]),np.full(nC,var[1]),np.full(nL*nC,var[2]),np.full(nC*nC,var[3]),np.full(nT*13,var[4]),np.full(13,.1),np.full(2,var[5])])
    Z=(X@sp.diags(s)).tocsr(); used=np.unique(Z.indices); Z=Z[:,used]; ZT=Z.T.tocsr(); b=np.zeros(len(used))
    for _ in range(8):
        q=1/(1+np.exp(-Z@b)); g=ZT@(y-q)-b; w=np.maximum(q*(1-q),1e-4)
        H=sl.LinearOperator((len(used),)*2,matvec=lambda v:ZT@(w*(Z@v))+v,dtype=float)
        d,_i=sl.cg(H,g,rtol=1e-4,maxiter=300); b+=d
        if abs(d).max()<1e-4: break
    out=np.zeros(NF); out[used]=b*s[used]; return out
def ll(X,y,b): z=X@b; return np.mean(np.logaddexp(0,z)-y*z)
