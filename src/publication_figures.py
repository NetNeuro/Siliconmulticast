"""Render figures reflecting reconstructed random seeds and uncertainty."""
from pathlib import Path
import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]/'results';O=Path(__file__).resolve().parents[1]/'figures';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9})
f=pd.read_csv(R/'reconstructed_fanout_intervals.csv');z=pd.read_csv(R/'independent_reconstructed_frontier.csv');fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8))
for group,label,marker in [('local','Clustered','o'),('uniform','Random','s')]:
 for k,color in [(1,'#336797'),(2,'#d47838'),(3,'#418a60')]:
  x=f.query('group==@group and slots==@k').sort_values('fanout');a.errorbar(x.fanout,x.point_pm/1000,yerr=np.array([x.point_pm-x.low_pm,x.high_pm-x.point_pm])/1000,color=color,marker=marker,fillstyle='full' if group=='local' else 'none',capsize=2,linestyle='-' if group=='local' else '--',label=f'{label}, ≤{k} slot'+('s' if k>1 else ''))
a.set(xlabel='Receiver fanout',ylabel='Tuning range for 90% of admitted requests (nm)',xticks=[4,8,16],title='A  Fanout and die-bootstrap intervals');a.legend(fontsize=6,ncol=2);a.grid(alpha=.2)
for group,label,color in [('local','Clustered','#336797'),('uniform','Random','#d47838')]:
 x=z.query("platform=='A4' and group==@group and fanout==8 and admitted");v=1-x.two_pm/x.one_pm;v=v[np.isfinite(v)];b.hist(v,bins=np.linspace(0,1,26),histtype='step',density=True,label=label,color=color,lw=1.5)
b.set(xlabel='Per-request range reduction with ≤2 slots',ylabel='Density',title='B  Paired range reduction');b.legend(fontsize=7);b.grid(alpha=.2);fig.tight_layout();fig.savefig(O/'figure_5_reconstructed.png',dpi=250,bbox_inches='tight');plt.close(fig)
p=pd.read_csv(R/'reconstructed_spatial_by_die.csv').sort_values('die');l=pd.read_csv(R/'independent_leave_one_die_out.csv').query("group=='local' and slots==2").sort_values('held_die');fig,(a,b)=plt.subplots(1,2,figsize=(10,3.8));x=np.arange(len(p));a.plot(x,p.two_obs/61,'o',ms=3,label='Measured layout');a.plot(x,p.two_null_mean/61,'_',ms=5,label='Permuted mean');a.set(xlabel='Die (ordered)',ylabel='Fraction of all requests served',ylim=(-.05,1.05),title='A  Placement at two-slot range');a.legend(fontsize=7);a.grid(alpha=.2)
b.bar(np.arange(len(l)),l.served/l.admitted,color='#5783a0',width=.8);b.axhline(.9,color='#ae6349',ls='--',lw=1);b.set(xlabel='Held-out die (ordered)',ylabel='Fraction of admitted requests served',ylim=(0,1.05),title='B  Leave-one-die-out service');b.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(O/'figure_8_reconstructed.png',dpi=250,bbox_inches='tight');plt.close(fig)
