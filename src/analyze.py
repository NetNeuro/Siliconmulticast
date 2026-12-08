"""Recompute the measurements, schedules, paired comparisons and sensitivity tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from model import resonances, grid, margins, cover, greedy, safe_cover, assignment, brute

ROOT=Path(__file__).resolve().parents[1]
D=ROOT/'data'
R=ROOT/'results'
R.mkdir(exist_ok=True)
SEED=17011

def groups(frame,k,kind):
    coords=frame[['x_um','y_um']].to_numpy()
    n=len(coords)
    if kind=='local':
        scores=cdist(coords,coords)
    else:
        rng=np.random.default_rng(SEED+int(frame.die.iloc[0])*101+k)
        scores=rng.uniform(size=(n,n));np.fill_diagonal(scores,-1)
    return np.argsort(scores,axis=1,kind='stable')[:,:k]

def pctmean(values):
    return float(np.mean(values))

def run():
    idx=pd.read_csv(D/'spectra_index.csv',dtype={'site':str})
    data=np.load(D/'spectra.npz')
    pp=data['power']; wave=data['wavelength_pm']
    peaks={p:[resonances(row,wave,p) for row in pp] for p in [2,3,6]}
    meta=idx[(idx.platform=='A1')|(idx.scan==2)|(idx.scan_start_pm==1480000)].copy()
    assert not meta.duplicated(['platform','scan','die','site']).any()
    arrays={}
    def matrix(p,spacing,b):
        key=p,spacing,b
        if key not in arrays:
            arrays[key]=np.stack([margins(s,grid(spacing),b) for s in peaks[p]])
        return arrays[key]
    peak_rows=[(i,p,' '.join(map(str,row))) for p,rows in peaks.items() for i,row in enumerate(rows)]
    pd.DataFrame(peak_rows,columns=['row','prominence_db','peaks_pm']).to_csv(R/'resonances.csv',index=False)
    rows=[]; repeat=[]; perm=[]; requests=[]; qc=[]; checks=[]
    by_die=meta[meta.scan==1].groupby(['platform','die'],sort=True)
    main=matrix(3,100,1000)
    # Only one factor changes in each sensitivity setting.
    configs=[('reference',3,100,1000,8),('tight',3,100,500,8),
             ('wide',3,100,2000,8),('fine_grid',3,50,1000,8),('coarse_grid',3,200,1000,8),
             ('low_threshold',2,100,1000,8),('high_threshold',6,100,1000,8),
             ('fanout4',3,100,1000,4),('fanout16',3,100,1000,16)]
    for (platform,die),f in by_die:
        f=f.sort_values('site').reset_index(drop=True)
        loc=f.row.to_numpy()
        for setting,p,sp,b,k in configs:
            m=matrix(p,sp,b)[loc]
            for kind in (['local','uniform'] if setting=='reference' else ['local']):
                g=groups(f,k,kind)
                sub=m[g]>=0
                one=sub.all(axis=1).any(axis=1)
                admitted=sub.any(axis=2).all(axis=1)
                for j,gg in enumerate(g):
                    sched=cover(sub[j]);gs=greedy(sub[j])
                    if sched is not None: assert len(sched)<=len(gs) and sub[j][:,sched].any(axis=1).all()
                    if setting=='reference':
                        requests.append([platform,die,kind,j,f.site.iloc[j],'|'.join(f.site.iloc[gg]),','.join(map(str,sched)) if sched is not None else '',-1 if sched is None else len(sched),-1 if gs is None else len(gs)])
                    rows.append([platform,die,setting,kind,j,int(one[j]),int(admitted[j]),len(sched) if sched is not None else np.nan,len(gs) if gs is not None else np.nan])
                if setting=='reference' and kind=='local':
                    rand=np.random.default_rng(SEED+die)
                    for rep in range(199):
                        shuffled=(m[rand.permutation(len(m))][g]>=0)
                        perm.append([platform,die,rep,shuffled.all(axis=1).any(axis=1).mean()])
        qc.append([platform,die,len(f),sum(len(peaks[3][j])>0 for j in loc),int((main[loc]>=0).any(axis=1).sum())])
        partner=meta[(meta.platform==platform)&(meta.die==die)&(meta.scan==2)]
        if len(partner):
            aligned=f.merge(partner,on=['site','platform','die'],suffixes=('','_second'),validate='one_to_one')
            assert (aligned[['x_um','y_um']].to_numpy()==aligned[['x_um_second','y_um_second']].to_numpy()).all()
            for p,sp,b,label in [(3,100,1000,'reference'),(3,100,500,'tight'),(3,100,2000,'wide'),(2,100,1000,'low_threshold'),(6,100,1000,'high_threshold')]:
                a=matrix(p,sp,b)[aligned.row];z=matrix(p,sp,b)[aligned.row_second]
                for j,g in enumerate(groups(aligned,8,'local')):
                    train=a[g]; test=z[g]; cs=cover(train>=0); ss=safe_cover(train,cs); gr=greedy(train>=0)
                    for tag,sel in [('slot_only',cs),('max_margin',ss),('greedy',gr)]:
                        if sel is None:
                            repeat.append([die,label,j,tag,0,0,0,0,0,np.nan,'',''])
                            continue
                        chosen=assignment(train,sel);si=np.arange(len(g))
                        success=(test[si,chosen]>=0)
                        repeat.append([die,label,j,tag,1,len(sel),int(success.all()),success.mean(),int((test[:,sel]>=0).any(axis=1).all()),train[si,chosen].min(),','.join(map(str,sel)),','.join(map(str,chosen))])
        print(platform,die,flush=True)
    detail=pd.DataFrame(rows,columns=['platform','die','setting','group','anchor','one','complete','slots','greedy_slots'])
    detail.to_csv(R/'group_outcomes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    dd=detail.groupby(['platform','die','setting','group']).agg(n=('one','size'),one=('one','mean'),available=('complete','mean'),mean_slots=('slots','mean'),mean_greedy=('greedy_slots','mean')).reset_index()
    dd.to_csv(R/'die_results.csv',index=False)
    pd.DataFrame(requests,columns=['platform','die','group','anchor','anchor_site','sites','carrier_indices','exact_slots','greedy_slots']).to_csv(R/'primary_groups.csv',index=False)
    pd.DataFrame(repeat,columns=['die','setting','anchor','policy','admitted','slots','all_fixed','receiver_fraction','all_any','margin_pm','carrier_indices','assignment']).to_csv(R/'repeat_replay.csv',index=False)
    pr=pd.DataFrame(perm,columns=['platform','die','iteration','one']);pr.to_csv(R/'permutation.csv',index=False)
    pd.DataFrame(qc,columns=['platform','die','total','qualified','eligible']).to_csv(R/'device_counts.csv',index=False)
    # Paired, equal-die inference. This resampling describes between-die variability on this wafer.
    rng=np.random.default_rng(729);summaries=[]
    for platform in ['A4','A1']:
        sub=dd[(dd.platform==platform)&(dd.setting=='reference')]
        loc=sub[sub.group=='local'].set_index('die').one;uni=sub[sub.group=='uniform'].set_index('die').one
        null=pr[pr.platform==platform].pivot(index='die',columns='iteration',values='one').loc[loc.index]
        obs=loc.mean()
        for name,v in [('local',loc),('local_minus_uniform',loc-uni),('local_minus_permuted',loc-null.mean(axis=1))]:
            lo,hi=(np.quantile(rng.choice(v.to_numpy(),size=(10000,len(v)),replace=True).mean(axis=1),[.025,.975]) if len(v)>1 else (None,None))
            summaries.append([platform,name,v.mean(),lo,hi, (1+(null.mean(axis=0)>=obs).sum())/200 if name.endswith('permuted') else None])
    pd.DataFrame(summaries,columns=['platform','statistic','estimate','ci_low','ci_high','permutation_p_upper']).to_csv(R/'contrasts.csv',index=False)
    # Enumerate schedules on arbitrary incidence matrices, then compare the secondary objective.
    rng=np.random.default_rng(2016)
    from itertools import combinations
    for i in range(400):
        n=int(rng.integers(2,8));c=int(rng.integers(2,11))
        m=rng.integers(-4,8,size=(n,c));base=cover(m>=0)
        assert base==brute(m>=0)
        if base:
            safe=safe_cover(m,base)
            value=m[:,safe].max(axis=1).min()
            oracle=max(m[:,s].max(axis=1).min() for s in combinations(range(c),len(base)))
            assert value==oracle
        checks.append(base is not None)
    (R/'solver_checks.json').write_text(json.dumps({'instances':len(checks),'feasible':sum(checks),'mismatches':0,'random_seed':2016},indent=2)+'\n')

if __name__=='__main__':run()
