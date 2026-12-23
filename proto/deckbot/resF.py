from search import *
o=json.load(open('final.json2')); k=sys.argv[1] if len(sys.argv)>1 else 'F'; r={l.split()[0]:float(l.split()[1]) for l in open(f'r{k}.txt') if len(l.split())==3}
Rs=[]
for i,(d,t) in enumerate(o):
    v=[(x if int(k.split('_')[1])%2 else 1-x) for k,x in r.items() if k.startswith(f'F{i}_')]
    if v: Rs.append((np.mean(v),len(v),t,i,d))
for m,n,t,i,d in sorted(Rs,reverse=True): print('%.3f ±%.3f %d'%(m,1.96*(m*(1-m)/n)**.5,n),t,'sp',nsp(pd(d)),i,d)
