"""Checks that the matrix implementation in experiment.py infers the same facts as Pellet running the SWRL rules.

Usage: python verify_rules.py DATA_DIR [--dataset ML-100K] [--users 20] [--movies 80] [--seed 1] [--edge-cases]
Needs Java and owlready2==0.47 (newer versions ship a Pellet that needs a recent Java).
"""
import argparse, os, time
import numpy as np, owlready2 as ow
import experiment as ex
from build_ontology import build, RULES

ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--dataset',default='ML-100K'); ap.add_argument('--users',type=int,default=20)
ap.add_argument('--movies',type=int,default=80); ap.add_argument('--seed',type=int,default=1); ap.add_argument('--edge-cases',action='store_true'); z = ap.parse_args()
ex.D = os.path.join(z.data,''); d = ex.load(z.dataset); r = d['r']; rng = np.random.default_rng(z.seed)
popular = r.i.value_counts().index[:400].values; odd = np.array([],int); users = rng.choice(d['nu'],z.users,replace=False)
if z.edge_cases:  # every movie without year or genre, raters of such movies, and users without any five-star rating
    odd = np.where((d['y']==0)|(d['G'].sum(1)==0))[0]; no5 = np.setdiff1d(np.arange(d['nu']),r[r.r==5].u.unique())
    chosen = list(dict.fromkeys(list(rng.choice(no5,min(5,len(no5)),replace=False))+list(r[r.i.isin(odd)].u.unique()[:3])+list(users))); users = np.array(chosen[:z.users])
movies = np.r_[odd,rng.choice(np.setdiff1d(popular,odd),z.movies-len(odd),replace=False)]
q = r[r.u.isin(users)&r.i.isin(movies)]; seen = q.groupby('u').i.apply(set).to_dict()
world = ow.World(); onto = build(world,separate=True)
with onto:
    G = [onto.Genre('g%d'%j) for j in range(d['G'].shape[1])]; U = {u:onto.User('u%d'%u) for u in users}; M = {}
    for i in movies:
        M[i] = onto.Movie('m%d'%i); M[i].hasGenres = [G[j] for j in np.where(d['G'][i]>0)[0]]
        if d['y'][i]>0: M[i].hasYear = [int(d['y'][i])]
    for n,(u,i,x) in enumerate(zip(q.u,q.i,q.r)):
        e = onto.Evaluation('e%d'%n); e.hasEvaluated = [M[i]]; e.hasRating = [float(x)]; U[u].performsEvaluation.append(e)
    for u in users: U[u].hasNotWatched = [M[i] for i in movies if i not in seen.get(u,())]
t = time.time(); ow.sync_reasoner_pellet(world,infer_property_values=True,debug=0); t = time.time()-t
S = ex.rule_support(q,d); bad = 0
for m in RULES:
    got = {(u,int(c.name[1:])) for u in users for c in getattr(U[u],'wasRecommended_'+m)}
    exp = {(u,i) for u in users for i in movies if S[m][u,i]>0 and i not in seen.get(u,())}; bad += len(got^exp)
    print(m,'inferred by Pellet:',len(got),' by matrices:',len(exp),' mismatches:',len(got^exp))
print('%s: %d users, %d movies, %d ratings; Pellet took %.1f s; total mismatches: %d'%(z.dataset,len(users),len(movies),len(q),t,bad))
