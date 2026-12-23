# finalists: same opponents, seeds and seats for every candidate (paired)
from pick import *
def cands():
    X,y,b,beta,h,fd,fw=setup('123456'); out={}
    bb=b+h/beta; bl=b+.5*h/beta
    for l in range(nL):
        o=optimise(l,bl,starts(l,bl)); s=F([D(l,c) for _,c in o])@bl
        k={'legion-of-the-dead':4,'three-not-so-little-pigs':4,'van-helsing':2,'robin-hood':2}.get(LEGS[l],1 if LEGS[l] in('king-arthur','wicked-stepmother','dracula','queen-of-hearts') else 0)
        got=[]
        for v,c in o:   # keep finalists at least 3 cards apart
            if len(got)<k and all(len(set(c)-set(g))>=3 for g in got): got.append(c); out[D(l,c)]='new'
        hs=[tuple(x) for x in starts(l,bl,k//2 if k>1 else 0)]
        for c in hs: out.setdefault(D(l,c),'real')
    P=players()
    for p in P:
        if p['ev']=='Main' and p['player'].lower()=='stefsot':
            for d in p['k']: out.setdefault(d,'stefsot')
    pr=pairs(bl,[LI[x] for x in('legion-of-the-dead','three-not-so-little-pigs','van-helsing','robin-hood')],2)
    seen=set()
    for v,(l1,l2,c1,c2) in pr:
        if (l1,l2) in seen or len(seen)>=2: continue
        seen.add((l1,l2)); out.setdefault(D(l1,c1),f'pair{len(seen)}'); out.setdefault(D(l2,c2),f'pair{len(seen)}'); print('pair',round(v,2),D(l1,c1),D(l2,c2))
    return out,fd,fw
if __name__=='__main__':
    n=int(sys.argv[1]); o,fd,fw=cands(); json.dump([[ds(d),t] for d,t in o.items()],open('final.json','w'),indent=0)
    r=np.random.default_rng(999); rr=random.Random(999); opp=[fd[i] for i in r.choice(len(fd),n,p=fw)]; seeds=[rr.getrandbits(48) for _ in range(n)]
    with open('sF.txt','w') as f:
        for g in range(n):
            for i,d in enumerate(o):
                a=(ds(d),ds(opp[g])); a=a if g%2 else a[::-1]; print(f'F{i}_{g}',seeds[g],*a,file=f)
    for i,(d,t) in enumerate(o.items()): print(i,t,nsp(d),nov(LI[d[0]],[CI[x] for x in d[1]]),ds(d))
