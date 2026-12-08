"""Independent resonance-selection sensitivity and spectral boundary perturbation."""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import median_filter
from analyze import groups, ROOT, D, R
from model import grid,margins,cover
def detect(power,wv,raw,lower,upper):
    sig=power if raw else median_filter(power,3,mode='nearest')
    ii,_=find_peaks(-sig,prominence=3,wlen=201,distance=200,width=(1,80))
    p=wv[ii];dist=np.abs(p[:,None]-p)
    ok=np.zeros(dist.shape,bool)
    for j in (1,2,3,4):ok|=(dist>=j*lower)&(dist<=j*upper)
    return p[ok.any(axis=1)]
def run():
    z=np.load(D/'spectra.npz');wv=z['wavelength_pm'];power=z['power'];ch=grid(100)
    f=pd.read_csv(D/'spectra_index.csv',dtype={'site':str})
    f=f[(f.platform=='A1')|((f.scan==1)&(f.scan_start_pm==1480000))]
    out=[]
    for name,raw,lo,hi,guard in [('reference',False,6300,7300,0),('no_smoothing',True,6300,7300,0),('narrow_fsr',False,6500,7100,0),('broad_fsr',False,6000,7600,0),('ten_pm_guard',False,6300,7300,10)]:
        for (plat,die),v in f.groupby(['platform','die']):
            v=v.sort_values('site');m=np.stack([margins(detect(power[j],wv,raw,lo,hi),ch,1000) for j in v.row])
            valid=m[groups(v,8,'local')]>=guard
            slots=[cover(x) for x in valid]
            out.append([name,plat,die,len(v),valid.any(axis=2).all(axis=1).sum(),valid.all(axis=1).any(axis=1).sum(),sum(s is not None and len(s)<=2 for s in slots)])
    pd.DataFrame(out,columns=['extractor','platform','die','n','admitted','one','two']).to_csv(R/'extraction_checks.csv',index=False)
if __name__=='__main__':run()
