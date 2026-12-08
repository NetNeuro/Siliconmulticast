"""Matched spectral service, mutually exclusive failure causes and source switching."""
from itertools import combinations, product
from math import ceil
import numpy as np
import pandas as pd
from analyze import D, R, groups
from frontier import needed
from linewidth import width_ghz
from model import grid

KEYS = ['platform', 'die', 'anchor']
CARRIERS = grid(100)
PAIRS = np.array(list(combinations(range(len(CARRIERS)), 2)))
ORDER_SEED = 40591

def matched_contracts():
    master = pd.read_csv(R / 'contract_members.csv')
    widths = pd.read_csv(R / 'width_frontiers.csv').query("platform=='A4'")
    zero = master[master.one_contract]
    original_range = zero.one_pm.max()
    rows, retention = [], []
    for width, frame in widths.groupby('width_ghz'):
        frame = frame.merge(master[KEYS + ['set_key']], on=KEYS, validate='one_to_one')
        retained = frame.merge(zero[KEYS], on=KEYS, validate='one_to_one')
        for allowance in [zero.two_pm.max(), 3000.]:
            retention.append([width, allowance, len(retained), (retained.two_pm <= allowance).sum()])
        for weight in ['anchor', 'distinct']:
            data = frame if weight == 'anchor' else frame.drop_duplicates(['die','set_key'])
            for baseline in ['common_range', 'q50', 'q70', 'q80']:
                if baseline == 'common_range':
                    budget = original_range
                else:
                    q = int(baseline[1:]) / 100
                    budget = np.sort(data.one_pm)[ceil(q * len(data)) - 1]
                if budget > 3000:
                    rows.append([width,weight,baseline,len(data),np.nan,False,np.nan,np.nan,np.nan,np.nan])
                    continue
                cohort = data[data.one_pm <= budget]
                if cohort.empty:
                    rows.append([width,weight,baseline,len(data),budget,True,0,np.nan,np.nan,np.nan])
                    continue
                two = cohort.two_pm.max()
                extra = (cohort.one_pm > two).sum()
                rows.append([width, weight, baseline, len(data), budget, True, len(cohort), two, extra, len(cohort)+extra])
    cols=['width_ghz','weight','baseline','population','one_pm','within_ceiling','cohort','two_same_pm','extra_copies','copies']
    contracts = pd.DataFrame(rows, columns=cols)
    contracts.to_csv(R / 'matched_width_contracts.csv',index=False)
    pd.DataFrame(retention,columns=['width_ghz','budget_pm','original_groups','retained']).to_csv(R / 'original_group_retention.csv',index=False)
    return contracts

def die_intervals():
    """Conditional percentiles at the two fixed, center-derived tuning ranges."""
    master=pd.read_csv(R/'contract_members.csv')
    original=master[master.one_contract]
    base=original.one_pm.max()
    reduced=original.two_pm.max()
    finite=pd.read_csv(R/'width_frontiers.csv').query("platform=='A4' and width_ghz==10")
    frame=master.merge(finite,on=KEYS,validate='one_to_one',suffixes=('_center','_width'))
    rows=[]
    for die,part in frame.groupby('die'):
        orig=part[part.one_contract]
        eq=part[part.one_pm_width<=base]
        rows.append([die,len(orig),int((orig.two_pm_width<=reduced).sum()),len(eq),
                     int((eq.one_pm_width>reduced).sum())])
    cluster=np.asarray(rows)[:,1:]
    sampled=np.random.default_rng(40592).integers(len(cluster),size=(5000,len(cluster)))
    draws=cluster[sampled].sum(axis=1)
    values={'original_retention_10ghz':draws[:,1]/draws[:,0],
            'finite_baseline_coverage':draws[:,2]/(61*len(cluster)),
            'finite_extra_copies_per_request':draws[:,3]/draws[:,2]}
    full=cluster.sum(axis=0)
    points=[full[1]/full[0],full[2]/len(frame),full[3]/full[2]]
    report=[[label,point,*np.quantile(ratios,[.025,.975])] for (label,ratios),point in zip(values.items(),points)]
    pd.DataFrame(report,columns=['statistic','estimate','p025','p975']).to_csv(R/'matched_die_intervals.csv',index=False)

def failure_counts():
    peaks=pd.read_csv(R / 'resonances.csv',keep_default_na=False)
    sites=pd.read_csv(D / 'spectra_index.csv',dtype={'site':str})
    sites=sites[(sites.platform=='A1') | ((sites.scan==1)&(sites.scan_start_pm==1480000))]
    records=[]
    for (platform,die), frame in sites.groupby(['platform','die']):
        frame=frame.sort_values('site')
        neighbours=groups(frame,8,'local')
        for db, cat in peaks.groupby('prominence_db'):
            vals=frame.merge(cat,on='row',validate='one_to_one')
            lines=[np.fromstring(s,sep=' ',dtype=int) if s else np.array([],int) for s in vals.peaks_pm]
            observed=np.array([len(p)>0 for p in lines])
            matrix=np.stack([needed(p,CARRIERS)<=1000 for p in lines])
            masks=matrix[neighbours]
            found=observed[neighbours].all(axis=1)
            reachable=masks.any(axis=2).all(axis=1)
            pair=(masks[:,:,PAIRS[:,0]]|masks[:,:,PAIRS[:,1]]).all(axis=1).any(axis=1)
            one=masks.all(axis=1).any(axis=1)
            assert np.all(one<=pair) and np.all(pair<=reachable) and np.all(reachable<=found)
            pairwise=np.logical_and.reduce([(masks[:,i]&masks[:,j]).any(axis=1) for i,j in combinations(range(8),2)])
            records.append([platform,die,db,len(frame),(~found).sum(),(found&~reachable).sum(),
                            (reachable&~pair).sum(),pair.sum(),one.sum(),(pairwise&~one).sum()])
    cols=['platform','die','prominence_db','requests','missing_catalogue','no_reachable_carrier','more_than_two','at_most_two','one','all_pairs_share_but_group_fails']
    counts=pd.DataFrame(records,columns=cols)
    assert (counts.iloc[:,4:8].sum(axis=1)==counts.requests).all()
    counts.to_csv(R/'group_failure_causes.csv',index=False)

def minimum_copy_options(mask):
    common=np.flatnonzero(mask.all(axis=0))
    if len(common):
        return common,common
    viable=PAIRS[(mask[:,PAIRS[:,0]]|mask[:,PAIRS[:,1]]).all(axis=0)]
    assert len(viable)
    ordered=np.concatenate([viable,viable[:,::-1]])
    ordered=ordered[np.lexsort((ordered[:,1],ordered[:,0]))]
    return ordered[:,0],ordered[:,1]

def switch_counts(options,order,nchannels):
    # Arbitrary initial carrier costs zero. DP value is the fewest transitions
    # with the previous payload complete on each possible final carrier.
    last=None
    sequential=0
    cost=np.zeros(nchannels,int)
    sentinel=3*len(order)+10
    for i in order:
        start,end=options[i]
        incoming=np.minimum(cost[start],cost.min()+1)
        best=np.full(nchannels,sentinel)
        np.minimum.at(best,end,incoming+(start!=end))
        cost=best
        j=0 if last is None else int(np.argmax(start==last))
        sequential+=int(last is not None and last!=start[j])+int(start[j]!=end[j])
        last=end[j]
    return int(cost.min()),sequential

def verify_switch_solver():
    """Check short sequences against every combination of admissible choices."""
    rng=np.random.default_rng(92614)
    for _ in range(225):
        count=int(rng.integers(1,5))
        choices=[]
        for _ in range(count):
            size=int(rng.integers(1,6))
            start=rng.integers(0,4,size)
            end=start.copy() if rng.integers(2) else (start+rng.integers(1,4,size))%4
            choices.append((start,end))
        order=rng.permutation(count)
        possible=[list(zip(*choices[i])) for i in order]
        best=2*count
        for selections in product(*possible):
            sequence=[carrier for pair in selections for carrier in pair]
            transitions=sum(a!=b for a,b in zip(sequence,sequence[1:]))
            best=min(best,transitions)
        exact,online=switch_counts(choices,order,4)
        assert best==exact<=online

def source_time(contracts):
    modes=pd.read_csv(R/'notch_half_widths.csv',dtype={'site':str}).query("platform=='A4'")
    sites=pd.read_csv(D/'spectra_index.csv',dtype={'site':str}).query("platform=='A4' and scan==1 and scan_start_pm==1480000")
    frontier=pd.read_csv(R/'width_frontiers.csv').query("platform=='A4'")
    rng=np.random.default_rng(ORDER_SEED)
    scenarios=contracts.query("width_ghz in [0,10] and weight=='anchor' and baseline=='common_range'")
    rows=[]
    for sc in scenarios.itertuples():
        for die,frame in sites.groupby('die'):
            frame=frame.sort_values('site')
            member=groups(frame,8,'local')
            local=frontier[(frontier.die==die)&(frontier.width_ghz==sc.width_ghz)].sort_values('anchor')
            anchors=local.loc[local.one_pm<=sc.one_pm,'anchor'].to_numpy()
            if len(anchors)==0: continue
            by_site={site:rows for site,rows in modes[modes.die==die].groupby('site')}
            need=np.full((len(frame),len(CARRIERS)),np.inf)
            for j,site in enumerate(frame.site):
                if site not in by_site: continue
                for row in by_site[site].itertuples():
                    shift=CARRIERS-row.center_pm
                    valid=shift>=0
                    if sc.width_ghz:
                        valid&=width_ghz(CARRIERS,row.left_interpolated,row.right_interpolated)>=sc.width_ghz
                    need[j]=np.minimum(need[j],np.where(valid,shift,np.inf))
            orders=[np.arange(len(anchors))]+[rng.permutation(len(anchors)) for _ in range(100)]
            for slots,budget in [(1,sc.one_pm),(2,sc.two_same_pm)]:
                # CSV round-trip error is sub-femtometre; all input centers are discrete in pm.
                opts=[minimum_copy_options(need[member[a]]<=budget+1e-8) for a in anchors]
                copies=sum(1+int(s[0]!=e[0]) for s,e in opts)
                expected=len(anchors)+int((local.loc[local.anchor.isin(anchors),'one_pm']>budget).sum())
                assert copies==expected and (slots!=1 or copies==len(anchors))
                for trial,order in enumerate(orders):
                    optimal,online=switch_counts(opts,order,len(CARRIERS))
                    assert copies-len(anchors)<=optimal<=online<copies
                    rows.append([sc.width_ghz,die,slots,trial,len(anchors),copies,optimal,online])
    events=pd.DataFrame(rows,columns=['width_ghz','die','slot_limit','order','groups','copies','optimal_changes','online_changes'])
    events.to_csv(R/'source_switches.csv',index=False)
    agg=events.groupby(['width_ghz','slot_limit','order'],as_index=False)[['groups','copies','optimal_changes','online_changes']].sum()
    paired=agg[agg.slot_limit==1].merge(agg[agg.slot_limit==2],on=['width_ghz','order'],suffixes=('_one','_two'),validate='one_to_one')
    rates=[]
    for row in paired.itertuples():
        assert row.groups_one==row.groups_two
        for policy in ['optimal','online']:
            for ratio in [0,.1,.25,.5,1.]:
                t1=row.copies_one+ratio*getattr(row,policy+'_changes_one')
                t2=row.copies_two+ratio*getattr(row,policy+'_changes_two')
                rates.append([row.width_ghz,row.order,policy,ratio,t1,t2,t1/t2])
    pd.DataFrame(rates,columns=['width_ghz','order','policy','settling_to_payload','one_time','two_time','relative_rate']).to_csv(R/'source_rate.csv',index=False)

if __name__=='__main__':
    contracts=matched_contracts()
    die_intervals()
    failure_counts()
    verify_switch_solver()
    source_time(contracts)
