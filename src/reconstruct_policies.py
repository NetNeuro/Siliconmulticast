"""Independent policy reconstruction; catalogues from reconstruct_frontier.py."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1]
index=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str})
cat=pd.read_csv(ROOT/'results/independent_shift_catalogue.csv',dtype={'site':str})
front=pd.read_csv(ROOT/'results/independent_reconstructed_frontier.csv',dtype={'anchor':str})
carcols=[c for c in cat if c.startswith('carrier_')]; ncar=len(carcols)

def choose(m,b):
    allowed=m<=b
    if not allowed.any(axis=1).all():return None
    active=np.flatnonzero(allowed.any(axis=0))
    for k in range(1,len(m)+1):
        sets=np.asarray(list(combinations(active,k)),dtype=int)
        if not len(sets):break
        valid=np.all(np.any(allowed[:,sets],axis=2),axis=0)
        if valid.any():
            sets=sets[valid]; costs=np.min(m[:,sets],axis=2).sum(axis=0); best=int(np.argmin(costs));return k,float(costs[best])/len(m),sets[best]
    return None

def greedy(m,b):
    good=m<=b;left=np.ones(len(m),bool);chosen=[]
    while left.any():
        score=good[left].sum(axis=0);k=np.argmax(score)
        if not score[k]:return None
        chosen.append(k);left&=~good[:,k]
    return chosen

budgets={}
for kind in ('local','uniform'):
    f=front.query("platform=='A4' and group==@kind and fanout==8 and admitted")
    budgets[kind]={k:float(np.quantile(f[c],0.9,method='higher')) for k,c in [(1,'one_pm'),(2,'two_pm'),(3,'three_pm')]}
records=[];fixed=[];design=[]
for die,c in cat.query("platform=='A4'").groupby('die',sort=True):
    f=index.query("platform=='A4' and scan==1 and scan_start_pm==1480000 and die==@die").sort_values('site').reset_index(drop=True)
    c=c.sort_values('site').reset_index(drop=True)
    assert np.array_equal(f.site,c.site)
    arr=c[carcols].to_numpy();n=len(c);coords=f[['x_um','y_um']].to_numpy()
    for kind in ('local','uniform'):
        if kind=='local':scores=cdist(coords,coords)
        else:
            rng=np.random.default_rng(17011+int(die)*101+8); scores=rng.uniform(size=(n,n));np.fill_diagonal(scores,-1)
        groups=np.argsort(scores,axis=1,kind='stable')[:,:8]
        req=arr[groups]; allowed=req<=1000
        best_one=np.argmax(allowed.all(axis=1).sum(axis=0));one=allowed[:,:,best_one].all(axis=1)
        best_pair=max(combinations(range(ncar),2),key=lambda p:(allowed[:,:,p[0]]|allowed[:,:,p[1]]).all(axis=1).sum())
        two=(allowed[:,:,best_pair[0]]|allowed[:,:,best_pair[1]]).all(axis=1)
        fixed.extend([('one',int(die),kind,int(one.sum())),('pair',int(die),kind,int(two.sum()))])
        for i,g in enumerate(groups):
            m=arr[g]; a=choose(m,1000)
            if a is not None:
                k,shift,selection=a; gr=greedy(m,1000); autonomous=np.argmin(m,axis=1)
                records.append((int(die),kind,c.site.iloc[i],k,shift/1000*4,len(gr),len(set(autonomous)),float(np.min(m,axis=1).mean()/1000*4)))
            for slot,bud in budgets[kind].items():
                item=choose(m,bud)
                if item and item[0]<=slot:
                    design.append((int(die),kind,c.site.iloc[i],slot,bud,item[0],item[1]/1000*4))
    print('die',die,flush=True)
r=pd.DataFrame(records,columns=['die','group','anchor','slots','heater_mw','greedy_slots','autonomous_slots','autonomous_heater_mw']);r.to_csv(ROOT/'results/independent_policy.csv',index=False)
d=pd.DataFrame(design,columns=['die','group','anchor','slot_limit','budget_pm','copies','heater_mw']);d.to_csv(ROOT/'results/independent_design.csv',index=False)
f=pd.DataFrame(fixed,columns=['policy','die','group','served']);f.to_csv(ROOT/'results/independent_fixed.csv',index=False)
for kind in ('local','uniform'):
 print(kind,'policy',r.query('group==@kind')[['slots','heater_mw','greedy_slots','autonomous_slots','autonomous_heater_mw']].mean().to_dict(), 'count',len(r.query('group==@kind')),'fixed',f.query('group==@kind').groupby('policy').served.sum().to_dict(),flush=True)
 print(kind,'design',d.query('group==@kind').groupby('slot_limit')[['copies','heater_mw']].mean().to_dict(),flush=True)
