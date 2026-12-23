from search import *
fin=[(pd(a),t) for a,t in json.load(open('final.json')) if not t.startswith('pair')]
drop={9,18}; o={d:t for i,(d,t) in enumerate(fin) if i not in drop and d[0] not in('queen-of-hearts',)}
for i,(a,b) in enumerate(json.load(open('pairs.json'))):
    if i==1: 
        o.setdefault(pd(b),'pair1alt'); continue
    t={0:'pair1',2:'pair2',3:'pair3',4:'realpair'}[i]
    o.setdefault(pd(a),t); o.setdefault(pd(b),t)
o.setdefault(('legion-of-the-dead',tuple(sorted('bagheera boitata count-orlok forbidden-knowledge lancelot lil-billy-goat-gruff obliterate pied-piper queen-guinevere searing-light shahrazad watson'.split()))),'q3pick')
o.setdefault(('three-not-so-little-pigs',tuple(sorted('bass-reeves beast dark-omen ellen-trechend galahad mary mowgli roo scarecrow sherlock three-blind-mice three-musketeers'.split()))),'q3pick')
n=int(sys.argv[1]); fd,fw=field(); json.dump([[ds(d),t] for d,t in o.items()],open('final.json2','w'),indent=0)
r=np.random.default_rng(999); rr=random.Random(999); opp=[fd[i] for i in r.choice(len(fd),n,p=fw/fw.sum())]; seeds=[rr.getrandbits(48) for _ in range(n)]
with open('sF.txt','w') as f:
    for g in range(n):
        for i,d in enumerate(o):
            a=(ds(d),ds(opp[g])); a=a if g%2 else a[::-1]; print(f'F{i}_{g}',seeds[g],*a,file=f)
print(len(o),'decks')
