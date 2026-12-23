# final ranking: posterior mean (bot) and with the human correction; best deck per Legendary, best disjoint pair
from search import *; from hcorr import hcorr
def setup(ks='12345678'):
    A,B,y=load(ks); X=(F(A)-F(B)).tocsr(); b=fit(X,y); beta,m,h=hcorr(b); fd,fw=field(); fw=fw/fw.sum()
    return X,y,b,beta,h,fd,fw
def optimise(l,bb,starts,ban=(),rng=random.Random(5)):
    L,C,LC,P=parts(bb); G=gen(bb); best=[]
    for s in starts:
        c=[x for x in s if x not in ban]
        free=[x for x in range(nC) if x not in ban and x not in c]
        while len(c)<12: c.append(max(free,key=lambda x:C[x]+LC[l,x]+P[x,c].sum())); free.remove(c[-1])
        q,v=climb(l,c,L,C,LC,P,G,ban=ban); best.append((v,tuple(int(i) for i in q)))
    return sorted(set(best),reverse=True)
def starts(l,bb,k=25):
    ds_=[d for d in POOL if d[0]==LEGS[l]]; s=F(ds_)@bb; return [[CI[x] for x in ds_[i][1]] for i in np.argsort(-s)[:k]]
def D(l,c): return (LEGS[l],tuple(CARDS[i] for i in c))
def pairs(bb,legs,rounds=3):
    out={}
    for l1,l2 in itertools.combinations(legs,2):
        for a in optimise(l1,bb,starts(l1,bb,6))[:3]+optimise(l1,bb,starts(l1,bb,6))[-1:]:
            c1=a[1]
            for _ in range(rounds):
                v2,c2=optimise(l2,bb,starts(l2,bb,12),ban=c1)[0]; v1,c1=optimise(l1,bb,starts(l1,bb,12),ban=c2)[0]
            # order (l1 fixed first) matters: also try 1-1 exchanges by scoring moves of shared demand
            out[(l1,l2,c1,c2)]=(v1+v2)/2
    return sorted(((v,k) for k,v in out.items()),reverse=True)
if __name__=='__main__':
    X,y,b,beta,h,fd,fw=setup(); bb=b+h/beta; sg=lambda z:1/(1+np.exp(-z)); f0=F(fd)@b@fw; f1=F(fd)@bb@fw
    wr=lambda d:(sg((F([d])@b)[0]-F(fd)@b)@fw, sg(beta*((F([d])@bb)[0]-F(fd)@bb))@fw)
    print('games',len(y),'beta',round(beta,2)); R=[]
    for l in range(nL):
        v,c=optimise(l,bb,starts(l,bb))[0]; d=D(l,c); hs=D(l,starts(l,bb,1)[0]); R.append((v,d,hs))
    for v,d,hs in sorted(R,reverse=True): print('%-24s bot %.3f human %.3f | best real list bot %.3f human %.3f | sp %d nov %d %s'%(d[0],*wr(d),*wr(hs),nsp(d),nov(LI[d[0]],[CI[x] for x in d[1]]),' '.join(d[1])))
