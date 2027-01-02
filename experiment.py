"""Reproduces the evaluation of the SWRL movie rules (top-10 quality, tests, selectivity, bias-corrected lift).

Usage: python experiment.py DATA_DIR [--out results] [--permutations 10000] [--datasets ML-100K ML-Latest ML-1M]
DATA_DIR holds the folders ml-100k/, ml-latest-small/ and, if used, ml-1m/ from https://grouplens.org/datasets/movielens/
(the paper uses the October 2016 release of ml-latest-small). Needs numpy, pandas, scipy, statsmodels.
"""
import argparse, itertools, os, re
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy import stats
from statsmodels.stats.multitest import multipletests

D=None  # set by main()
def yr(t):
    m=re.search(r'\((\d{4})(?:[-\u2013]\d{0,4})?\)\s*$',str(t).strip()); return int(m.group(1)) if m else 0
def load(name):
    if name=='ML-100K':
        r=pd.read_csv(D+'ml-100k/u.data',sep='\t',names=['u','i','r','t'])
        g=[l.split('|')[0] for l in open(D+'ml-100k/u.genre') if '|' in l]
        m=pd.read_csv(D+'ml-100k/u.item',sep='|',encoding='latin-1',header=None,names=['i','title','date','v','url']+g)
        G=m[g[1:]].values.astype(float); y=m.title.map(yr).values
        y2=pd.to_datetime(m.date,format='%d-%b-%Y',errors='coerce').dt.year.fillna(0).astype(int).values
        y=np.where(y>0,y,y2); gn=g[1:]
    elif name=='ML-1M':
        r=pd.read_csv(D+'ml-1m/ratings.dat',sep='::',engine='python',header=None,names=['u','i','r','t'])
        m=pd.read_csv(D+'ml-1m/movies.dat',sep='::',engine='python',header=None,names=['i','title','genres'],encoding='latin-1')
        d=m.genres.str.get_dummies('|'); G=d.values.astype(float); gn=list(d.columns); y=m.title.map(yr).values
    else:
        r=pd.read_csv(D+'ml-latest-small/ratings.csv'); r.columns=['u','i','r','t']
        m=pd.read_csv(D+'ml-latest-small/movies.csv'); m.columns=['i','title','genres']
        d=m.genres.str.get_dummies('|').drop(columns='(no genres listed)',errors='ignore')
        G=d.values.astype(float); gn=list(d.columns); y=m.title.map(yr).values
    im={k:n for n,k in enumerate(m.i)}; us={k:n for n,k in enumerate(sorted(r.u.unique()))}
    r=r.assign(u=r.u.map(us),i=r.i.map(im)).sort_values(['u','t','i']).reset_index(drop=True)
    return dict(name=name,r=r,G=G,y=y,genres=gn,title=m.title.values,nu=len(us),ni=len(m))
def rule_support(tr,d):
    """number of antecedent bindings of each SWRL rule per (user,movie); >0 <=> wasRecommended (before the hasNotRated filter)"""
    nu,ni,y,G=d['nu'],d['ni'],d['y'],d['G']
    M=lambda q: sp.csr_matrix((np.ones(len(q)),(q.u,q.i)),shape=(nu,ni))
    P5,P3=M(tr[tr.r==5]),M(tr[tr.r>3])
    ys=np.unique(y[y>0]); Y=np.zeros((ni,len(ys)))
    ok=y>0; Y[np.where(ok)[0],np.searchsorted(ys,y[ok])]=1
    c5=P5@Y; c3=P3@Y
    ge=np.cumsum(c5[:,::-1],1)[:,::-1]   # liked movies with year >= candidate year
    le=np.cumsum(c5,1)                   # liked movies with year <= candidate year
    return {'R1':c5@Y.T,'R2':(P5@G)@G.T,'R3':(P3@G)@G.T,'R4':c3@Y.T,'R5':ge@Y.T,'R6':le@Y.T}
def folds(r,k=5,seed=42):
    rng=np.random.default_rng(seed); f=np.empty(len(r),int)
    for _,ix in r.groupby('u').indices.items():
        p=rng.permutation(len(ix)); f[ix[p]]=np.arange(len(ix))%k
    return f

RULES = ['R1','R2','R3','R4','R5','R6']
ALL = RULES + ['R2+R3','R-Sel','R-All','Random','MostPop','CB-TFIDF','ItemKNN','KNN+Rules']
K = 10; KS = (10,20,50,100,200); LAM = (0,.05,.1,.2,.4,.8)

def unit(X):
    n = np.sqrt((X**2).sum(1)) if not sp.issparse(X) else np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel())
    n[n==0] = 1
    return sp.diags(1/n)@X if sp.issparse(X) else X/n[:,None]
def rowmax(X):
    X = np.asarray(X,float); return X/np.maximum(X.max(1,keepdims=True),1e-12)
def liked(tr,d):
    q = tr[tr.r>=4]; return sp.csr_matrix((np.ones(len(q)),(q.u,q.i)),shape=(d['nu'],d['ni']))
def knn(tr,d,k):
    X = liked(tr,d); N = unit(X.T.tocsr()); S = (N@N.T).toarray(); np.fill_diagonal(S,0)
    th = np.partition(S,-k,axis=1)[:,-k][:,None]; S = np.where((S>=th)&(S>0),S,0)
    return np.asarray(X@S.T)
def content(tr,d):
    y = d['y']; ys = np.unique(y[y>0]); F = np.hstack([d['G'],(y[:,None]==ys[None,:]).astype(float)])
    F = unit(F*np.log(len(F)/np.maximum(F.sum(0),1))); return unit(liked(tr,d)@F)@F.T
def metrics(score,tr,te,d,rng,positive_only=False):
    S = np.asarray(score,float).copy()
    if positive_only: S[S<=0] = -np.inf
    S[tr.u.values,tr.i.values] = -np.inf
    order = np.lexsort((rng.random(S.shape),-S),axis=1)[:,:K]
    rel = np.zeros(S.shape,bool); p = te[te.r>=4]; rel[p.u.values,p.i.values] = True; nrel = rel.sum(1)
    h = np.take_along_axis(rel,order,1)&np.isfinite(np.take_along_axis(S,order,1))
    disc = 1/np.log2(np.arange(2,K+2)); m = np.minimum(np.maximum(nrel,1),K)
    o = pd.DataFrame(dict(u=np.arange(d['nu']),P=h.sum(1)/K,R=h.sum(1)/np.maximum(nrel,1),nDCG=(h*disc).sum(1)/np.cumsum(disc)[m-1],
        MAP=(h*np.cumsum(h,1)/np.arange(1,K+1)).sum(1)/m))
    return o[nrel>0]
def evaluate(tr,te,d,rng):
    f = folds(tr.reset_index(drop=True),5,7); a,b = tr[f!=0],tr[f==0]; nd = lambda s: metrics(s,a,b,d,rng).nDCG.mean()
    val = {k:knn(a,d,k) for k in KS}; k = max(KS,key=lambda q: nd(val[q]))
    sup = lambda t: {m:np.asarray(v) for m,v in rule_support(t,d).items()}
    A,B = rowmax(val[k]),sum(rowmax(v) for v in sup(a).values())/6; lam = max(LAM,key=lambda l: nd(A+l*B))
    S = sup(tr); seen = np.zeros((d['nu'],d['ni']),bool); seen[tr.u.values,tr.i.values] = True
    sel = {m:(((S[m]>0)&~seen).sum(1)/(~seen).sum(1)).mean() for m in RULES}
    V = [rowmax(v) for v in sup(a).values()]; subsets = [c for n in range(1,7) for c in itertools.combinations(range(6),n)]
    score = {c:metrics(sum(V[j] for j in c),a,b,d,rng,True).nDCG.mean() for c in subsets}; best = max(score,key=score.get)
    N = [rowmax(S[m]) for m in RULES]; S['R2+R3'] = N[1]+N[2]; S['R-Sel'] = sum(N[j] for j in best)
    print('  selected rules:',[RULES[j] for j in best])
    S['R-All'] = sum(N); S['Random'] = rng.random((d['nu'],d['ni']))+1e-9
    S['MostPop'] = np.tile(np.bincount(tr.i[tr.r>=4],minlength=d['ni']).astype(float),(d['nu'],1))
    S['CB-TFIDF'] = content(tr,d); S['ItemKNN'] = knn(tr,d,k); S['KNN+Rules'] = rowmax(S['ItemKNN'])+lam*S['R-All']/6
    print('  k =',k,' lambda =',lam,flush=True)
    return pd.concat([metrics(S[m],tr,te,d,rng,m in RULES+['R2+R3','R-Sel','R-All']).assign(m=m) for m in ALL]), sel
def boot(x,B=5000,seed=3):
    x = np.asarray(x); g = np.random.default_rng(seed); return np.percentile(x[g.integers(0,len(x),(B,len(x)))].mean(1),[2.5,97.5])
def rank_biserial(x):
    x = x[x!=0]; r = stats.rankdata(abs(x)); return (r[x>0].sum()-r[x<0].sum())/r.sum() if len(x) else 0.
def endorse(u,i,r,f,d,Yi,Gs):
    """which held-out ratings each rule endorses"""
    nu,ny = d['nu'],Yi.max()+1; out = np.zeros((6,len(r)),bool)
    for j in range(5):
        te = f==j
        if not te.any(): continue  # the temporal split holds out fold 0 only
        t5 = ~te&(r==5); t3 = ~te&(r>3)
        cy = lambda t: np.bincount(u[t&(Yi[i]>=0)]*ny+Yi[i[t&(Yi[i]>=0)]],minlength=nu*ny).reshape(nu,ny)
        cg = lambda t: np.asarray((sp.csr_matrix((np.ones(t.sum()),(u[t],i[t])),shape=(nu,d['ni']))@Gs).todense())
        c5,c3 = cy(t5),cy(t3); ge = np.cumsum(c5[:,::-1],1)[:,::-1]; le = np.cumsum(c5,1)
        uu,ii = u[te],i[te]; yy = Yi[ii]; ok = yy>=0; G = d['G'][ii]
        for n,v in enumerate([ok&(c5[uu,yy]>0),(cg(t5)[uu]*G).sum(1)>0,(cg(t3)[uu]*G).sum(1)>0,ok&(c3[uu,yy]>0),ok&(ge[uu,yy]>0),ok&(le[uu,yy]>0)]): out[n,te] = v
    return out
def lift(E,rel,u,nu):
    g = []
    for e in E:
        a,b = np.bincount(u[e],minlength=nu),np.bincount(u[~e],minlength=nu); ok = (a>0)&(b>0)
        g.append((np.bincount(u[e],rel[e],nu)[ok]/a[ok]-np.bincount(u[~e],rel[~e],nu)[ok]/b[ok]).mean())
    return np.array(g)
def reputation(r,i,ni,k=5):
    """share of OTHER users who found the movie relevant, shrunk towards the mean with k pseudo-ratings"""
    rel = (r>=4).astype(float); return (np.bincount(i,rel,ni)[i]-rel+k*rel.mean())/(np.bincount(i,minlength=ni)[i]-1+k)
def main():
    global D
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--out',default='results'); ap.add_argument('--permutations',type=int,default=10000)
    ap.add_argument('--datasets',nargs='+',default=['ML-100K','ML-Latest']); z = ap.parse_args(); D = os.path.join(z.data,''); os.makedirs(z.out,exist_ok=True)
    top,pairs,lifts = [],[],[]
    for n in z.datasets:
        print(n,flush=True); d = load(n); r = d['r']; f = folds(r); rng = np.random.default_rng(2027); g = r.groupby('u')
        last = (g.cumcount()/g.u.transform('size')>=.8).values; cv = [evaluate(r[f!=j],r[f==j],d,rng) for j in range(5)]
        for split,q in [('5-fold',pd.concat([c[0] for c in cv])),('temporal',evaluate(r[~last],r[last],d,rng)[0])]:
            for met in ['P','R','nDCG','MAP']:
                W = q.groupby(['u','m'])[met].mean().unstack()[ALL]
                top += [(n,split,met,m,W[m].mean(),*boot(W[m]),len(W)) for m in ALL]
                if met=='nDCG':
                    fr = stats.friedmanchisquare(*[W[m] for m in ALL]); print('  %s Friedman chi2 = %.1f, p = %.2g, W = %.3f'%(split,fr.statistic,fr.pvalue,fr.statistic/len(W)/(len(ALL)-1)))
                    c = list(itertools.combinations(ALL,2)); p = [stats.wilcoxon(W[a],W[b]).pvalue for a,b in c]
                    pairs += [(n,split,a,b,(W[a]-W[b]).mean(),h,rank_biserial((W[a]-W[b]).values)) for (a,b),h in zip(c,multipletests(p,method='holm')[1])]
        u,i,x = r.u.values,r.i.values,r.r.values.astype(float); ys = np.unique(d['y'][d['y']>0]); Yi = np.where(d['y']>0,np.searchsorted(ys,d['y']),-1); Gs = sp.csr_matrix(d['G'])
        E0 = endorse(u,i,x,f,d,Yi,Gs); obs = lift(E0,x>=4,u,d['nu']); rep = lift(E0,reputation(x,i,d['ni']),u,d['nu']); g = np.random.default_rng(99); N = []
        for _ in range(z.permutations):
            xp = x[np.lexsort((g.random(len(u)),u))]; N.append(lift(endorse(u,i,xp,f,d,Yi,Gs),xp>=4,u,d['nu']))
        N = np.array(N); mu = N.mean(0); p = (1+(abs(N-mu)>=abs(obs-mu)).sum(0))/(len(N)+1); h = multipletests(p,method='holm')[1]
        lifts += [(n,m,np.mean([c[1][m] for c in cv]),obs[a],mu[a],obs[a]-mu[a],h[a],rep[a],obs[a]-mu[a]-rep[a]) for a,m in enumerate(RULES)]
    for rows,cols,fn in [(top,'dataset split metric method mean ci_low ci_high users','topn'),(pairs,'dataset split a b difference p_holm rank_biserial','pairwise_tests'),(lifts,'dataset rule selectivity raw_lift bias corrected_lift p_holm reputation_component user_specific_component','rule_lift')]:
        t = pd.DataFrame(rows,columns=cols.split()); t.to_csv(os.path.join(z.out,fn+'.csv'),index=False)
        print(t[(t.metric=='nDCG')].to_string() if fn=='topn' else t.to_string() if fn=='rule_lift' else '')
if __name__ == '__main__': main()
