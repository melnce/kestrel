from common import *
import sys
rng=random.Random(int(sys.argv[2])); n=int(sys.argv[1]); pre=sys.argv[3]
w=[r[2]**.5 for r in W]
def draw():
    l,c,_=rng.choices(W,w)[0]; c=list(c); u=rng.random()
    if u<.5: return (l,tuple(c))
    if u>.92: l=rng.choice(LEGS)
    for i in rng.sample(range(12),rng.randint(1,5)):
        x=rng.choice(CARDS)
        if x not in c: c[i]=x
    return (l,tuple(sorted(c)))
for i in range(n): print(f'{pre}{i}',rng.getrandbits(48),ds(draw()),ds(draw()))
