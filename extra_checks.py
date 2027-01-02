"""Robustness checks of the paper: lift in the temporal split, lift per fold, ties, larger ItemKNN neighborhoods, R3 and R4 with a common threshold, R5 and five-star ratings, reputation from training ratings only.

Usage: python extra_checks.py DATA_DIR [--out results] [--permutations 10000] [--datasets ML-100K ML-Latest]
Run experiment.py with the same --out first: the last check reads the five-fold bias from its rule_lift.csv.
"""
import argparse, os
import numpy as np, pandas as pd, scipy.sparse as sp
from statsmodels.stats.multitest import multipletests
import experiment as ex
from experiment import RULES, boot, endorse, folds, knn, load, metrics, reputation, rule_support

def user_lift(e, val, cell, n):
    """relevant share of endorsed minus non-endorsed ratings in each cell (user, or user and fold); NaN where one group is empty"""
    a, b = np.bincount(cell[e], minlength=n), np.bincount(cell[~e], minlength=n); ok = (a>0)&(b>0); z = np.full(n, np.nan)
    z[ok] = np.bincount(cell[e], val[e], n)[ok]/a[ok]-np.bincount(cell[~e], val[~e], n)[ok]/b[ok]; return z
def shuffled(x, u, g): return x[np.lexsort((g.random(len(u)), u))]
def training_reputation(x, i, ni, f, k=5):
    """reputation of the movie of each rating, from the ratings outside the fold of that rating; the user's own rating is in the fold, so it is left out too"""
    rel = (x>=4).astype(float); out = np.zeros(len(x))
    for j in np.unique(f):
        t = f!=j
        if t.any(): out[~t] = (np.bincount(i[t], rel[t], ni)[i[~t]]+k*rel[t].mean())/(np.bincount(i[t], minlength=ni)[i[~t]]+k)
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('--out', default='results'); ap.add_argument('--permutations', type=int, default=10000)
    ap.add_argument('--datasets', nargs='+', default=['ML-100K', 'ML-Latest']); z = ap.parse_args(); ex.D = os.path.join(z.data, ''); os.makedirs(z.out, exist_ok=True)
    temporal, perfold, ties, per_user, r5, thr, trep = [], [], [], [], [], [], []
    main_lift = pd.read_csv(next(p for p in (os.path.join(z.out, k) for k in ('rule_lift.csv', 'results_rule_lift.csv')) if os.path.exists(p))).set_index(['dataset', 'rule']); main_lift.index = main_lift.index.set_levels([v.replace('ML-Latest-Small', 'ML-Latest') for v in main_lift.index.levels[0]], level=0)
    for n in z.datasets:
        print(n, flush=True); d = load(n); r = d['r']; nu, ni = d['nu'], d['ni']; f = folds(r); q = r.groupby('u'); last = (q.cumcount()/q.u.transform('size')>=.8).values
        u, i, x = r.u.values, r.i.values, r.r.values.astype(float); ys = np.unique(d['y'][d['y']>0]); Yi = np.where(d['y']>0, np.searchsorted(ys, d['y']), -1); Gs = sp.csr_matrix(d['G'])
        rep = reputation(x, i, ni); rel = lambda v: (v>=4).astype(float)
        # temporal split: only fold 0 (the last 20% of each user's ratings) is held out
        one = np.where(last, 0, 9); E = lambda v: endorse(u, i, v, one, d, Yi, Gs)[:, last]; L = lambda v, w: [user_lift(e, w[last], u[last], nu) for e in E(v)]
        g = np.random.default_rng(5); obs = np.array([np.nanmean(k) for k in L(x, rel(x))]); N = []
        for _ in range(z.permutations): v = shuffled(x, u, g); N.append([np.nanmean(k) for k in L(v, rel(v))])
        N = np.array(N); mu = N.mean(0); p = multipletests((1+(abs(N-mu)>=abs(obs-mu)).sum(0))/(len(N)+1), method='holm')[1]
        for a, (m, k) in enumerate(zip(RULES, L(x, rel(x)-rep))): k = k[np.isfinite(k)]-mu[a]; temporal.append((n, m, len(k), obs[a], mu[a], obs[a]-mu[a], p[a], obs[a]-mu[a]-k.mean(), k.mean(), *boot(k)))
        # reputation from training ratings only, in both protocols
        tr5, tr1 = training_reputation(x, i, ni, f), training_reputation(x, i, ni, np.where(last, 0, 9))
        for a, (m, e, k1) in enumerate(zip(RULES, endorse(u, i, x, f, d, Yi, Gs), L(x, rel(x)-tr1))):
            b5 = main_lift.loc[(n, m), 'bias']; k5 = user_lift(e, rel(x)-tr5, u, nu)
            for split, k, c in [('5-fold', k5[np.isfinite(k5)]-b5, np.nanmean(user_lift(e, rel(x), u, nu))-b5), ('temporal', k1[np.isfinite(k1)]-mu[a], obs[a]-mu[a])]:
                trep.append((n, split, m, c, c-k.mean(), k.mean(), *boot(k)))
        # five folds: bias when ratings are pooled per user and when the lift of each fold is averaged
        def both(v):
            out = []
            for e in endorse(u, i, v, f, d, Yi, Gs):
                w = user_lift(e, rel(v), u*5+f, 5*nu).reshape(nu, 5); w = w[np.isfinite(w).any(1)]; out.append((np.nanmean(user_lift(e, rel(v), u, nu)), np.nanmean(w, 1).mean()))
            return out
        g = np.random.default_rng(11); B = np.mean([both(shuffled(x, u, g)) for _ in range(min(z.permutations, 300))], 0)
        perfold += [(n, m, *o, *b) for m, o, b in zip(RULES, both(x), B)]
        # R5 with other five-star conditions
        keep = np.random.default_rng(1).random(len(x))<15.1/21.2
        for name, five in [('r=5', lambda v: v==5), ('r>=4.5', lambda v: v>=4.5), ('r=5, thinned', lambda v: (v==5)&keep)]:
            def e5(v):  # only the five-star condition changes, so other ratings are set below it
                return endorse(u, i, np.where(five(v), 5., 1.), f, d, Yi, Gs)[4]
            g = np.random.default_rng(6); b = np.mean([np.nanmean(user_lift(e5(v), rel(v), u, nu)) for v in (shuffled(x, u, g) for _ in range(min(z.permutations, 500)))])
            k = user_lift(e5(x), rel(x)-rep, u, nu); k = k[np.isfinite(k)]-b; r5.append((n, name, five(x).mean(), np.nanmean(user_lift(e5(x), rel(x), u, nu))-b, k.mean(), *boot(k)))
        # R3 and R4 with profile ratings of at least 4.0 instead of above 3.0 (the same condition in both datasets)
        e34 = lambda v: endorse(u, i, np.where(v>=4, v, 1.), f, d, Yi, Gs)[2:4]; g = np.random.default_rng(12)
        N = np.array([[np.nanmean(user_lift(e, rel(v), u, nu)) for e in e34(v)] for v in (shuffled(x, u, g) for _ in range(z.permutations))]); mu = N.mean(0)
        for a, (m, e) in enumerate(zip(['R3', 'R4'], e34(x))):
            o = np.nanmean(user_lift(e, rel(x), u, nu)); k = user_lift(e, rel(x)-rep, u, nu); k = k[np.isfinite(k)]-mu[a]
            thr.append((n, m, '>=4.0', o, mu[a], o-mu[a], (1+(abs(N[:, a]-mu[a])>=abs(o-mu[a])).sum())/(len(N)+1), o-mu[a]-k.mean(), k.mean(), *boot(k)))
        for j in range(5):
            tr, te = r[f!=j], r[f==j]; g = np.random.default_rng(3); pop = np.bincount(tr.i[tr.r>=4], minlength=ni).astype(float); pop /= pop.max()+1
            for m, S in rule_support(tr, d).items():
                S = np.asarray(S, float).copy(); nd = lambda s: metrics(s, tr, te, d, g, True)[['u', 'nDCG']]; a, b = nd(S), nd(np.where(S>0, S+.9*pop, 0))
                per_user += [a.assign(what='ties', dataset=n, rule=m, k='ndcg_random_ties'), b.assign(what='ties', dataset=n, rule=m, k='ndcg_popularity_ties')]
                S[tr.u.values, tr.i.values] = -1; S = S[S.max(1)>0]; cut = np.partition(S, -10, 1)[:, -10][:, None]; above = (S>cut).sum(1); eq = (S==cut).sum(1)
                ties.append((n, m, np.median((S==S.max(1)[:, None]).sum(1)), np.where(eq>10-above, 10-above, 0).mean()/10))
            per_user += [metrics(knn(tr, d, k), tr, te, d, g)[['u', 'nDCG']].assign(what='grid', dataset=n, rule='', k=k) for k in (50, 100, 200, 400, 800)]
    # nDCG is averaged over folds for each user and then over users, as in the main experiment
    Q = pd.concat(per_user); Q = Q.groupby(['what', 'dataset', 'rule', 'k', 'u']).nDCG.mean().groupby(['what', 'dataset', 'rule', 'k']).mean()
    ties = pd.DataFrame(ties, columns=['dataset', 'rule', 'tied_at_top', 'share_of_random_positions']).groupby(['dataset', 'rule']).mean().join(Q['ties'].unstack()).reset_index().values.tolist()
    grid = Q['grid'].reset_index()[['dataset', 'k', 'nDCG']].values.tolist()
    for rows, cols, fn in [(temporal, 'dataset rule users raw_lift bias corrected_lift p_holm reputation_component user_specific_component ci_low ci_high', 'temporal_lift'),
            (perfold, 'dataset rule lift_pooled lift_per_fold bias_pooled bias_per_fold', 'bias_by_aggregation'), (r5, 'dataset five_star_condition share_of_ratings corrected_lift user_specific_component ci_low ci_high', 'r5_condition'),
            (thr, 'dataset rule threshold raw_lift bias corrected_lift p reputation_component user_specific_component ci_low ci_high', 'rule_threshold'),
            (trep, 'dataset split rule corrected_lift reputation_component user_specific_component ci_low ci_high', 'training_reputation'),
            (ties, 'dataset rule tied_at_top share_of_random_positions ndcg_popularity_ties ndcg_random_ties', 'ties'), (grid, 'dataset k ndcg', 'itemknn_neighbors')]:
        t = pd.DataFrame(rows, columns=cols.split())
        t.to_csv(os.path.join(z.out, 'results_'+fn+'.csv'), index=False); print(fn); print(t.round(4).to_string())
if __name__ == '__main__': main()
