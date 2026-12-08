"""Independent inverse tuning calculation and additional checks on the spectral service model."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from model import grid
from analyze import groups, SEED
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
def get_peaks():
    t=pd.read_csv(R/'resonances.csv',keep_default_na=False)
    return {r.row:np.fromstring(str(r.peaks_pm),dtype=int,sep=' ') if r.peaks_pm else np.array([],int) for r in t[t.prominence_db==3].itertuples()}
def needed(lines,carriers):
    if not len(lines):return np.full(len(carriers),np.inf)
    delta=carriers[None,:]-lines[:,None]
    return np.where(delta>=0,delta,np.inf).min(axis=0)
def run():
    idx=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str})
    idx=idx[(idx.platform=='A1')|(idx.scan==2)|(idx.scan_start_pm==1480000)]
    pp=get_peaks();ch=grid(100);pairs=np.asarray(list(combinations(range(len(ch)),2)))
    groups_all=[];reg=[];match=[];margins=[]
    for (platform,die),f in idx[idx.scan==1].groupby(['platform','die']):
        f=f.sort_values('site').reset_index(drop=True)
        a=np.stack([needed(pp[j],ch) for j in f.row])
        second=idx[(idx.platform==platform)&(idx.die==die)&(idx.scan==2)]
        if len(second):
            for row in f.merge(second,on='site',suffixes=('','_new')).itertuples():
                old,new=pp[row.row],pp[row.row_new]
                for x in old[(old>=1540000)&(old<=1560000)]:
                    displacement=float(new[np.argmin(np.abs(x-new))]-x) if len(new) else np.nan
                    match.append([die,row.site,x,displacement,(row.time_seconds_new-row.time_seconds)/86400])
        for kind in ['local','uniform']:
            g=groups(f,8,kind);am=a[g];single=am.max(axis=1)
            fixed=(single<=1000).sum(axis=0)
            reg.append([platform,die,kind,len(f),int(fixed[0]),int(fixed.max()),int((single.min(axis=1)<=1000).sum())])
            for j,v in enumerate(am):
                b1=v.max(axis=0).min()
                b2=np.minimum(v[:,pairs[:,0]],v[:,pairs[:,1]]).max(axis=0).min()
                groups_all.append([platform,die,kind,j,'|'.join(sorted(f.site.iloc[g[j]])),b1,b2])
    front=pd.DataFrame(groups_all,columns=['platform','die','group','anchor','set_key','one_pm','two_pm'])
    front.to_csv(R/'inverse_budgets.csv',index=False)
    reg=pd.DataFrame(reg,columns=['platform','die','group','n','central_one','best_fixed_one','adaptive_one'])
    reg.to_csv(R/'fixed_carrier.csv',index=False)
    pd.DataFrame(match,columns=['die','site','first_peak_pm','nearest_shift_pm','days']).to_csv(R/'repeat_peak_shifts.csv',index=False)
    primary=pd.read_csv(R/'group_outcomes.csv.gz').query("setting=='reference'")
    join=front.merge(primary,on=['platform','die','group','anchor'],validate='one_to_one')
    assert ((join.one_pm<=1000)==(join.slots==1)).all()
    assert ((join.two_pm<=1000)==(join.slots<=2)).all()
    # Independent enumeration of all carrier pairs verifies forward decisions for all primary requests.
    summary=[]
    for (platform,kind),v in front.groupby(['platform','group']):
        for label,n in [('one',v.one_pm),('two',v.two_pm)]:
            for q in [.25,.5,.8,.9]:
                req=np.sort(n)[int(np.ceil(q*len(n)))-1]
                summary.append([platform,kind,label,q,req if req<=3000 else np.nan,int((n<=3000).sum()),len(n)])
    pd.DataFrame(summary,columns=['platform','group','slots','coverage_target','required_pm_up_to_3000','within_3000','n']).to_csv(R/'budget_targets.csv',index=False)
    print(f'Forward and inverse decisions agree for {len(join)} requests at both deadlines.')
if __name__=='__main__':run()
