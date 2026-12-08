"""Independent reconstruction of the revised-manuscript spectral frontiers.
It uses the earlier release's peak detector, width extractor and group sampler.
Results must be compared with manuscript values; this is not original new-version code.
"""
from itertools import combinations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from model import resonances, grid
from linewidth import measure, width_ghz

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(); parser.add_argument('--a4-width',type=float,default=10); parser.add_argument('--crossing',choices=['inner','interpolated','outer'],default='interpolated'); parser.add_argument('--tag',default='independent');args=parser.parse_args(); bracket={'inner':0,'interpolated':1,'outer':2}[args.crossing]
idx=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str})
a=np.load(ROOT/'data/spectra.npz'); wave,power=a['wavelength_pm'],a['power']
idx=idx[(idx.platform=='A1')|(idx.scan==2)|(idx.scan_start_pm==1480000)].copy()
carrier=grid(100); pairs=np.array(list(combinations(range(len(carrier)),2))); triples=np.array(list(combinations(range(len(carrier)),3)))
records=[]; catalogs=[]
for (platform,die),frame in idx[idx.scan==1].groupby(['platform','die'],sort=True):
    frame=frame.sort_values('site').reset_index(drop=True); n=len(frame); cat=np.full((n,len(carrier)),np.inf)
    W=args.a4_width if platform=='A4' else 5
    for i,row in enumerate(frame.itertuples()):
        for p in resonances(power[row.row],wave,3):
            shifts=carrier-p; bounds=measure(wave,power[row.row],p)
            widths=width_ghz(carrier,bounds[bracket],bounds[bracket+3]); eligibility=np.ones(len(carrier),dtype=bool) if W==0 else widths>=W; cat[i]=np.minimum(cat[i],np.where((shifts>=0)&eligibility,shifts,np.inf))
        catalogs.append([platform,int(die),row.site,*cat[i]])
    coords=frame[['x_um','y_um']].to_numpy()
    for k in (4,8,16):
        for kind in ('local','uniform'):
            if kind=='local': score=cdist(coords,coords)
            else:
                rng=np.random.default_rng(17011+int(die)*101+k);score=rng.uniform(size=(n,n));np.fill_diagonal(score,-1)
            groups=np.argsort(score,axis=1,kind='stable')[:,:k]
            for j,group in enumerate(groups):
                need=cat[group]; admission=np.all(np.min(need,axis=1)<=7000)
                single=need.max(axis=0).min()
                pair=np.minimum(need[:,pairs[:,0]],need[:,pairs[:,1]]).max(axis=0).min()
                trip=np.minimum(np.minimum(need[:,triples[:,0]],need[:,triples[:,1]]),need[:,triples[:,2]]).max(axis=0).min()
                records.append((platform,int(die),kind,k,frame.site.iloc[j],admission,single,pair,trip))
    print(platform,die,n,flush=True)
out=ROOT/'results';out.mkdir(exist_ok=True)
pd.DataFrame(records,columns=['platform','die','group','fanout','anchor','admitted','one_pm','two_pm','three_pm']).to_csv(out/f'{args.tag}_reconstructed_frontier.csv',index=False)
pd.DataFrame(catalogs,columns=['platform','die','site']+[f'carrier_{i}_pm' for i in range(len(carrier))]).to_csv(out/f'{args.tag}_shift_catalogue.csv',index=False)
res=pd.DataFrame(records,columns=['platform','die','group','fanout','anchor','admitted','one_pm','two_pm','three_pm'])
for kind in ('local','uniform'):
 f=res.query("platform=='A4' and group==@kind and fanout==8 and admitted")
 print(kind,'admitted',len(f),'q90 nm',np.quantile(f[['one_pm','two_pm','three_pm']].values,0.9,axis=0,method='higher')/1000,'median paired',np.median(1-f.two_pm/f.one_pm),flush=True)
