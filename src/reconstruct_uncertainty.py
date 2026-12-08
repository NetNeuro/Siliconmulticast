"""Independent die bootstrap, leave-one-die-out and placement reconstruction.
The resampling seed is explicit and may differ from the revised manuscript's unknown seed.
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'
front=pd.read_csv(R/'independent_reconstructed_frontier.csv',dtype={'anchor':str})
cat=pd.read_csv(R/'independent_shift_catalogue.csv',dtype={'site':str})
index=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str})
columns=[x for x in cat.columns if x.startswith('carrier_')]
seed=260608
rng=np.random.default_rng(seed)
bootstrap=[];lodo=[]
for group in ('local','uniform'):
 f=front.query("platform=='A4' and group==@group and fanout==8 and admitted").copy()
 dies=sorted(f.die.unique());by={d:f[f.die==d] for d in dies}
 for rep in range(2000):
  sample=pd.concat([by[d] for d in rng.choice(dies,size=len(dies),replace=True)],ignore_index=True)
  for slots,col in [(1,'one_pm'),(2,'two_pm'),(3,'three_pm')]:
   bootstrap.append((group,rep,slots,float(np.quantile(sample[col],.9,method='higher'))))
 for die in dies:
  train=f[f.die!=die];test=f[f.die==die]
  for slots,col in [(1,'one_pm'),(2,'two_pm'),(3,'three_pm')]:
   b=float(np.quantile(train[col],.9,method='higher'));lodo.append((group,int(die),slots,b,len(test),int((test[col]<=b).sum())))
pd.DataFrame(bootstrap,columns=['group','rep','slots','threshold_pm']).to_csv(R/'independent_die_bootstrap.csv',index=False)
pd.DataFrame(lodo,columns=['group','held_die','slots','training_threshold_pm','admitted','served']).to_csv(R/'independent_leave_one_die_out.csv',index=False)
pairs=np.asarray(list(combinations(range(len(columns)),2)),dtype=int)
spatial=[]
local=front.query("platform=='A4' and group=='local' and fanout==8 and admitted")
b2=float(np.quantile(local.two_pm,.9,method='higher'));b1=float(np.quantile(local.one_pm,.9,method='higher'))
for die,c in cat.query("platform=='A4'").groupby('die',sort=True):
 meta=index.query("platform=='A4' and scan==1 and scan_start_pm==1480000 and die==@die").sort_values('site').reset_index(drop=True)
 c=c.sort_values('site').reset_index(drop=True);assert np.array_equal(meta.site,c.site)
 groups=np.argsort(cdist(meta[['x_um','y_um']],meta[['x_um','y_um']]),axis=1,kind='stable')[:,:8]
 arr=c[columns].to_numpy()
 for rep in range(-1,199):
  catalog=arr if rep==-1 else arr[rng.permutation(len(arr))]
  a=catalog[groups]
  one=(a<=b1).all(axis=1).any(axis=1)
  at2=a<=b2;two=np.any(np.all(at2[:,:,pairs[:,0]]|at2[:,:,pairs[:,1]],axis=1),axis=1)
  spatial.append((int(die),rep,int(one.sum()),int(two.sum()),len(groups)))
 print('placement',die,flush=True)
pd.DataFrame(spatial,columns=['die','rep','one_served','two_served','total']).to_csv(R/'independent_spatial_permutation.csv',index=False)
print('Bootstrap, held-out and spatial outputs generated; seed',seed)
