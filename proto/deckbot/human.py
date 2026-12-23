# Human game results explained by: bot deck score + card/legendary residuals + player skill
from model import *
def hfit(S,extra,P,tr,vL=.03,vC=.01,vS=.1):
    """S: bot score per player (mean of 2 decks), extra: unregularised-ish cols; returns fn parts"""
    pl={n:i for i,n in enumerate(sorted({p['player'].lower() for p in P}))}; n=len(P)
    cols=[]
    M=np.zeros((n,nL+nC)); 
    for i,p in enumerate(P):
        for d in p['k']:
            M[i,LI[d[0]]]+=.5
            for x in d[1]:
                if x in CI: M[i,nL+CI[x]]+=.5
    K=np.zeros((n,len(pl)))
    for i,p in enumerate(P): K[i,pl[p['player'].lower()]]=1
    ev=np.array([[p['ev']==e for e in ('Q1','Q2','Q3','Main')] for p in P],float)
    base=np.c_[ev,S[:,None] if S is not None else np.zeros((n,0)),extra]
    X=np.c_[base,M,K]; lam=np.r_[np.full(base.shape[1],1e-2),np.full(nL,1/vL),np.full(nC,1/vC),np.full(len(pl),1/vS)]
    w=np.array([p['gw'] for p in P],float); N=w+np.array([p['gl'] for p in P],float)
    b=np.zeros(X.shape[1]); Xt=X[tr]
    for _ in range(6):
        q=1/(1+np.exp(-Xt@b)); H=Xt.T@(Xt*(N[tr]*q*(1-q))[:,None])+np.diag(lam); b+=np.linalg.solve(H,Xt.T@(w[tr]-N[tr]*q)-lam*b)
    z=X@b; nll=N*np.logaddexp(0,z)-w*z
    return b,nll,N,np.linalg.inv(H),base.shape[1]
def cv(S,extra,P,folds=8,**k):
    names=sorted({p['player'].lower() for p in P}); r=random.Random(0); f={n:r.randrange(folds) for n in names}
    g=np.array([f[p['player'].lower()] for p in P]); t=0;m=0
    for i in range(folds):
        b,nll,N,_,_=hfit(S,extra,P,g!=i,**k); t+=nll[g==i].sum(); m+=N[g==i].sum()
    return t/m
