# joint search for two decks with no shared card, starting from pairs people really brought
from pick import *; import time
def mkscore(bb):
    L,C,LC,P=parts(bb); G=gen(bb)
    def s(l,c):
        c=list(c); k=ISP[c].sum()
        if k<2 or k>5: return -99
        return L[l]+(C+LC[l])[c].sum()+P[np.ix_(c,c)].sum()/2+cstat(c,G)+G[2][nov(l,c)]
    return s,(L,C,LC,P,G)
def joint(l1,c1,l2,c2,s,M):
    v=s(l1,c1)+s(l2,c2)
    while 1:
        c1,v1=climb(l1,c1,*M,ban=c2); c2,v2=climb(l2,c2,*M,ban=c1); best=(v1+v2+1e-6,None)
        for i in range(12):
            for j in range(12):
                a=c1[:];b=c2[:]; a[i],b[j]=b[j],a[i]; t=s(l1,a)+s(l2,b)
                if t>best[0]: best=(t,(a,b))
        if best[1] is None: return v1+v2,tuple(sorted(map(int,c1))),tuple(sorted(map(int,c2)))
        c1,c2=best[1]
def search(bb,tlim=70,top=None):
    s,M=mkscore(bb); st=collections.Counter()
    for p in players():
        a,b=sorted(p['k'])
        if a[0]!=b[0] and not set(a[1])&set(b[1]) and all(x in CI for x in a[1]+b[1]): st[(LI[a[0]],tuple(CI[x] for x in a[1]),LI[b[0]],tuple(CI[x] for x in b[1]))]+=1
    q=sorted(((s(a,b)+s(c,d),(a,b,c,d)) for a,b,c,d in st),reverse=True); out={}; t=time.time()
    for v,k in q:
        if time.time()-t>tlim: break
        w,c1,c2=joint(k[0],list(k[1]),k[2],list(k[3]),s,M); out[(k[0],c1,k[2],c2)]=w
    return sorted(((v,k) for k,v in out.items()),reverse=True),q,s
if __name__=='__main__':
    X,y,b,beta,h,fd,fw=setup('123456'); bl=b+.5*h/beta; base=F(fd)@bl@fw; r,q,s=search(bl); print(len(r),'optimised; best real pairs',[round(v/2-base,2) for v,_ in q[:3]])
    seen=collections.Counter(); keep=[]
    for v,(a,c1,d,c2) in r:
        if seen[(a,d)]>=(2 if len(seen)<2 else 1) or len(keep)>=4: continue
        seen[(a,d)]+=1; keep.append([ds(D(a,c1)),ds(D(d,c2))]); print(round(v/2-base,2),round(s(a,c1)-base,2),keep[-1][0],'|',round(s(d,c2)-base,2),keep[-1][1])
    k=q[0][1]; keep.append([ds(D(k[0],k[1])),ds(D(k[2],k[3]))]); print('real',keep[-1]); json.dump(keep,open('pairs.json','w'))
