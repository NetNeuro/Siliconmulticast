"""Generate independent check plots; not copies of manuscript figure artwork."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';F=ROOT/'figures';F.mkdir(exist_ok=True)
f=pd.read_csv(R/'independent_reconstructed_frontier.csv'); fig,axes=plt.subplots(1,2,figsize=(9,3.6),sharey=True)
for ax,group,title in zip(axes,['local','uniform'],['Clustered destinations','Random destinations']):
 x=f.query("platform=='A4' and group==@group and fanout==8 and admitted")
 for col,label in [('one_pm','1 slot'),('two_pm','up to 2 slots'),('three_pm','up to 3 slots')]:
  vals=np.sort(x[col].values)/1000; y=np.arange(1,len(vals)+1)/len(vals);ax.step(vals,y,where='post',label=label)
 ax.axhline(.9,c='grey',ls='--',lw=.8);ax.set(xlim=(0,7),ylim=(0,1.02),xlabel='Tuning range (nm)',title=title);ax.grid(alpha=.2)
axes[0].set_ylabel('Fraction of admitted requests');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(F/'check_service_frontiers.png',dpi=200);plt.close(fig)
r=pd.read_csv(R/'independent_policy.csv');fig,axes=plt.subplots(1,2,figsize=(9,3.5));labels=['Exact','Greedy','Independent']
for ax,group,title in zip(axes,['local','uniform'],['Clustered','Random']):
 x=r[r.group==group];values=[x.slots.mean(),x.greedy_slots.mean(),x.autonomous_slots.mean()];ax.bar(labels,values,color=['#285e87','#5c93aa','#c28c54']);ax.set(title=title,ylabel='Mean payload copies',ylim=(0,6));ax.grid(axis='y',alpha=.2)
fig.tight_layout();fig.savefig(F/'check_policy_copies.png',dpi=200);plt.close(fig)
b=pd.read_csv(R/'independent_die_bootstrap.csv');fig,ax=plt.subplots(figsize=(7,3.5))
vals=[b.query("group=='local' and slots==@k").threshold_pm.to_numpy()/1000 for k in (1,2,3)];ax.boxplot(vals,tick_labels=['1','2','3'],showfliers=False);ax.set(xlabel='Maximum slots',ylabel='90% coverage range (nm)',title='Independent die bootstrap, seed 260608');ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(F/'check_bootstrap.png',dpi=200);plt.close(fig)
print('Independent check plots written to figures/')
