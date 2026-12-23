from human import *
def hcorr(b,verbose=0):
    """beta, additive correction vector (in human logits) as an NF vector: legendary, card, spell count"""
    P=[p for p in players() if all(d[0] in LI and all(x in CI for x in d[1]) for d in p['k']) and p['gw']+p['gl']>0]
    s=np.array([F(p['k'][0:1])@b for p in P])[:,0],np.array([F(p['k'][1:2])@b for p in P])[:,0]; S=(s[0]+s[1])/2; m=S.mean(); S=S-m
    cl=lambda k:min(4,max(1,k))
    sp_=np.array([[sum(cl(nsp(d))==j for d in p['k'])/2 for j in (1,2,3,4)] for p in P],float)*.45  # scaling => prior sd ~.15 via lam below
    # append spell columns to the ridge block by treating them as 'extra' with explicit shrink
    n=len(P); w=np.array([p['gw'] for p in P],float); N=w+np.array([p['gl'] for p in P],float)
    M=np.zeros((n,nL+nC)); pl={}; K=[]
    for i,p in enumerate(P):
        K.append(pl.setdefault(p['player'].lower(),len(pl)))
        for d in p['k']:
            M[i,LI[d[0]]]+=.5
            for x in d[1]: M[i,nL+CI[x]]+=.5
    Z=np.zeros((n,len(pl))); Z[np.arange(n),K]=1
    ev=np.array([[p['ev']==e for e in ('Q1','Q2','Q3','Main')] for p in P],float)
    X=np.c_[ev,S,sp_/.45,M,Z]; lam=np.r_[np.full(5,1e-2),np.full(4,1/.03),np.full(nL,1/.02),np.full(nC,1/.003),np.full(len(pl),10)]
    q_=np.zeros(X.shape[1])
    for _ in range(6):
        q=1/(1+np.exp(-X@q_)); H=X.T@(X*(N*q*(1-q))[:,None])+np.diag(lam); q_+=np.linalg.solve(H,X.T@(w-N*q)-lam*q_)
    out=np.zeros(NF); out[:nL]=q_[9:9+nL]; out[oC:oC+nC]=q_[9+nL:9+nL+nC]
    k=list(range(nT)); row=6; assert (ST[row]==SPX.astype(int)).all()
    out[oT+13*row:oT+13*row+13]=[q_[5+cl(j)-1] for j in range(13)]
    if verbose: print('beta',q_[4].round(3),'spells',q_[5:9].round(3))
    return max(.2,q_[4]),m,out
