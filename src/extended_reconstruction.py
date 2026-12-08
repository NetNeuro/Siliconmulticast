"""Reconstruct uncertainty summaries, placement effects and queueing."""
from pathlib import Path
import numpy as np
import pandas as pd
R=Path(__file__).resolve().parents[1]/'results'
f=pd.read_csv(R/'independent_reconstructed_frontier.csv')
base=f.query("platform=='A4' and admitted").copy(); records=[];median_records=[];nboot=2000
for group in ['local','uniform']:
 for fanout in [4,8,16]:
  g=base.query('group==@group and fanout==@fanout');dies=sorted(g.die.unique());matrix=[g[g.die==d][['one_pm','two_pm','three_pm']].to_numpy() for d in dies]
  seed=260608 if (group=='local' and fanout==8) else 260608+fanout+(0 if group=='local' else 100)
  rng=np.random.default_rng(seed); a=[]
  for j in range(nboot):
   s=np.concatenate([matrix[x] for x in rng.integers(0,len(dies),len(dies))],axis=0)
   q=np.quantile(s,.9,axis=0,method='higher');valid=np.isfinite(s[:,0])&(s[:,0]>0)&np.isfinite(s[:,1]);med=np.median(1-s[valid,1]/s[valid,0]);a.append([*q,med])
  a=np.asarray(a);full=g[['one_pm','two_pm','three_pm']].to_numpy();medvals=1-full[:,1]/full[:,0]
  for k in range(3):records.append([group,fanout,k+1,len(g),float(np.quantile(full[:,k],.9,method='higher')),float(np.quantile(a[:,k],.025)),float(np.quantile(a[:,k],.975)),seed])
  if fanout==8:
   low,high=np.quantile(a[:,3],[.025,.975]);median_records.append([group,float(np.median(medvals)),float(low),float(high),seed]);print('median',group,float(np.median(medvals)),[low,high],flush=True)
pd.DataFrame(median_records,columns=['group','median','low','high','seed']).to_csv(R/'reconstructed_median_intervals.csv',index=False)
pd.DataFrame(records,columns=['group','fanout','slots','admitted','point_pm','low_pm','high_pm','seed']).to_csv(R/'reconstructed_fanout_intervals.csv',index=False)
s=pd.read_csv(R/'independent_spatial_permutation.csv'); per=[]
for die,z in s.groupby('die'):
 obs=z[z.rep==-1].iloc[0];null=z[z.rep>=0];per.append([die,obs.one_served,obs.two_served,null.one_served.mean(),null.two_served.mean(),int((obs.two_served>null.two_served.max()))])
per=pd.DataFrame(per,columns=['die','one_obs','two_obs','one_null_mean','two_null_mean','two_above_all']);rng=np.random.default_rng(260609)
boot=[];v=per[['one_obs','two_obs','one_null_mean','two_null_mean']].to_numpy()
for _ in range(nboot):
 x=v[rng.integers(len(v),size=len(v))];boot.append([(x[:,0]-x[:,2]).sum()/(61*len(v)),(x[:,1]-x[:,3]).sum()/(61*len(v))])
boot=np.asarray(boot);per.to_csv(R/'reconstructed_spatial_by_die.csv',index=False)
pd.DataFrame([['one',float((per.one_obs-per.one_null_mean).sum()/2074),float(np.quantile(boot[:,0],.025)),float(np.quantile(boot[:,0],.975))],['two',float((per.two_obs-per.two_null_mean).sum()/2074),float(np.quantile(boot[:,1],.025)),float(np.quantile(boot[:,1],.975))]],columns=['slots','difference','low','high']).to_csv(R/'reconstructed_spatial_intervals.csv',index=False)
print('spatial one/two mean diffs',[(per[c1]-per[c2]).sum()/2074 for c1,c2 in [('one_obs','one_null_mean'),('two_obs','two_null_mean')]],'CIs',np.quantile(boot,[.025,.975],axis=0),'dies above',per.two_above_all.sum(),flush=True)
d=pd.read_csv(R/'independent_design.csv'); policy=pd.read_csv(R/'independent_policy.csv');rows=[]
for typ in ['local','uniform']:
 for k in [1,2,3,4]:
  copies=(d.query('group==@typ and slot_limit==@k').copies.to_numpy() if k!=4 else policy.query('group==@typ').autonomous_slots.to_numpy())
  s=1.25*copies;mean=np.mean(s);sq=np.mean(s*s)
  for arrival in [0,.1,.2,.3,.4,.5,.6,.7]:
   rho=arrival*mean;resp=mean+arrival*sq/(2*(1-rho)) if rho<1 else np.nan;rows.append([typ,k,arrival,len(s),mean,sq,1/mean,resp])
pd.DataFrame(rows,columns=['group','policy','arrival','n','mean_service','second_service','peak_rate','mean_response']).to_csv(R/'reconstructed_queue.csv',index=False)
print('done',flush=True)
