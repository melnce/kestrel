# adaptive round: each posterior draw proposes its best deck per Legendary; they play the field
from search import *
from hcorr import hcorr
r=int(sys.argv[1]); n=int(sys.argv[2]); out=sys.argv[3]; pyr=random.Random(100+r); npr=np.random.default_rng(100+r)
A,B,y=load(); X=(F(A)-F(B)).tocsr(); fd,fw=field(); props=[]
beta,_,hc=hcorr(fit(X,y),1)
for di,b in enumerate(posterior(X,y,npr,6)):
    if di%2: b=b+hc/beta
    L,C,LC,P=parts(b); G=gen(b); base=F(fd)@b@fw
    c=[]
    for l in range(nL):
        st=[[CI[x] for x in d[1]] for d in POOL if d[0]==LEGS[l]]
        for s in pyr.sample(st,min(6,len(st))): 
            q,v=climb(l,s,L,C,LC,P,G); c.append((v-base,l,tuple(int(z) for z in q)))
    sc=F(POOL)@b-base
    c+=[(sc[i],LI[POOL[i][0]],tuple(sorted(CI[x] for x in POOL[i][1]))) for i in np.argsort(-sc)[:4]]
    c=sorted(set(c),reverse=True); props+=[(LEGS[l],tuple(CARDS[i] for i in q)) for _,l,q in c[:14]]
    print([(round(v,2),LEGS[l]) for v,l,_ in c[:4]])
props=list(dict.fromkeys(props)); print(len(props),'proposals')
with open(out,'w') as f:
    for i in range(n):
        d=props[i%len(props)]
        if pyr.random()<.25:   # keep exploring round the proposals
            c=list(d[1])
            for j in pyr.sample(range(12),pyr.randint(1,3)):
                x=pyr.choice(CARDS)
                if x not in c: c[j]=x
            d=(d[0],tuple(sorted(c)))
        o=fd[npr.choice(len(fd),p=fw/fw.sum())]; a=(ds(d),ds(o)); a=a if i%2 else a[::-1]
        print(f'b{r}_{i}',pyr.getrandbits(48),*a,file=f)
