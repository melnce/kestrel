import json,random,subprocess,collections,os,hashlib
import numpy as np
D='/tmp/w/data/'
CD={c['id']:c for c in json.load(open(D+'cards.json'))['cards']}
J=json.load(open(D+'closed-decks.json'))
W=[(l,tuple(sorted(J['cards'][i] for i in r[1:])),r[0]) for l,v in J['lists'].items() for r in v]
POOL=sorted({(l,c) for l,c,_ in W})
CARDS=sorted({x for _,c in POOL for x in c}); LEGS=sorted({l for l,_ in POOL})
cnt=collections.Counter(x for _,c in POOL for x in c)
def ds(d): return d[0]+':'+','.join(d[1])
def pd(s): l,c=s.split(':');return (l,tuple(sorted(c.split(','))))
def players():
    P=json.load(open(D+'combo3_players.json'))
    P+=[dict(p,ev='Main') for p in json.load(open(D+'main.json'))]
    P=[p for p in P if p.get('wins') is not None and len(p['decks'])==2 and 'melnce' not in p['player'].lower()]
    for p in P: p['k']=[(d['legendary'],tuple(sorted(d['cards']))) for d in p['decks']]
    return P
def nsp(d): return sum(CD[x]['type']=='spell' for x in d[1])
