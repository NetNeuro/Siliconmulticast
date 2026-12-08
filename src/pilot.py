"""Replay one reference receiver, excluding every multicast that contains it."""
import numpy as np
import pandas as pd
from model import grid, margins, cover, greedy, safe_cover, assignment
from analyze import ROOT, D, R, groups
from frontier import get_peaks

def run():
    idx=pd.read_csv(D/'spectra_index.csv',dtype={'site':str})
    peaks=get_peaks();ch=grid(100);rec=[];stress=[]
    first=idx[(idx.platform=='A4')&(idx.scan==1)&(idx.scan_start_pm==1480000)]
    second=idx[(idx.platform=='A4')&(idx.scan==2)]
    for die,f in first.groupby('die'):
        z=second[second.die==die]
        if not len(z):continue
        a=f.sort_values('site').merge(z,on='site',suffixes=('','_new'),validate='one_to_one').reset_index(drop=True)
        # Use only coordinates to designate the reference before inspecting any second scan.
        pilot=int(a.sort_values(['x_um','y_um','site']).index[0])
        actual=np.stack([margins(peaks[j],ch,1000) for j in a.row_new])
        raw=np.stack([margins(peaks[j],ch,1000) for j in a.row])
        neighborhoods=groups(a,8,'local')
        cache={}
        def replay(matrix, robust):
            values=[]
            for g in neighborhoods:
                train=matrix[g];sel=cover(train>=0)
                if robust:sel=safe_cover(train,sel)
                if sel is None: values.append((0,0))
                else:
                    cols=assignment(train,sel)
                    values.append((len(sel),int((actual[g,cols]>=0).all())))
            return np.asarray(values)
        frozen=replay(raw,False);stable=replay(raw,True);fresh=replay(actual,False)
        for candidate in a.index:
            old=peaks[a.row[candidate]];new=peaks[a.row_new[candidate]]
            shifts=[]
            for x in old[(old>=1540000)&(old<=1560000)]:
                if len(new):
                    delta=new[np.argmin(abs(new-x))]-x
                    if abs(delta)<=500:shifts.append(delta)
            correction=float(np.median(shifts)) if shifts else 0.
            if correction not in cache:
                corrected=np.stack([margins(peaks[j]+correction,ch,1000) for j in a.row])
                cache[correction]=replay(corrected,False),replay(corrected,True)
            simple,robust=cache[correction]
            remaining=np.where((neighborhoods!=candidate).all(axis=1))[0]
            stress.append([die,a.site[candidate],len(shifts),correction,len(remaining),
                           frozen[remaining,1].sum(),simple[remaining,1].sum(),
                           robust[remaining,1].sum(),fresh[remaining,1].sum(),
                           *( (simple if len(shifts)>=2 and np.ptp(shifts)<=width else frozen)[remaining,1].sum() for width in (20,40,80))])
            if candidate==pilot:
                for j in remaining:
                    for tag,v in [('frozen',frozen),('margin',stable),('pilot_only',simple),('pilot_margin',robust),('fresh_oracle',fresh)]:
                        slots,ok=v[j]
                        rec.append([die,a.site[pilot],len(shifts),correction,j,tag,slots,ok])
    pd.DataFrame(stress,columns=['die','site','matched_peaks','correction_pm','requests','frozen','pilot_only','pilot_margin','fresh_oracle','guard20','guard40','guard80']).to_csv(R/'pilot_placement.csv',index=False)
    pd.DataFrame(rec,columns=['die','pilot_site','matched_pilot_peaks','correction_pm','anchor','policy','slots','passed']).to_csv(R/'pilot_replay.csv',index=False)
if __name__=='__main__':run()
