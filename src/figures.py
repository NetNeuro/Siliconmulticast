"""Regenerate all manuscript figures from the released spectra and result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from model import grid, margins, cover, safe_cover, assignment
from frontier import get_peaks
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results';F=ROOT/'figures';F.mkdir(exist_ok=True)
BLUE='#246189';TEAL='#12766D';GOLD='#B86525';GRAY='#52616A';LIGHT='#DCE6EB';DARK='#1A2C36'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'axes.titleweight':'bold','axes.labelcolor':DARK,'text.color':DARK,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
def save(fig,name):
    fig.savefig(F/(name+'.png'),dpi=240,bbox_inches='tight',pad_inches=.12)
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.12)
    plt.close(fig)
def box(ax,x,y,w,h,txt,fc):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.01,rounding_size=.018',facecolor=fc,edgecolor='none'))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=9,color=DARK,linespacing=1.4)
def arrow(ax,x,y,u,v):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=12,color=GRAY,lw=1.15))
def architecture():
    f,a=plt.subplots(figsize=(7.0,3.25)); a.set(xlim=(0,1),ylim=(0,1));a.axis('off')
    a.text(.02,.95,'Measured inputs',fontweight='bold',color=TEAL);a.text(.36,.95,'Control plane',fontweight='bold',color=BLUE);a.text(.72,.95,'Modeled data plane',fontweight='bold',color=GOLD)
    box(a,.02,.59,.25,.25,'First-scan spectra\n+ device coordinates','#DCEEEA')
    box(a,.02,.12,.25,.25,'Repeat spectrum\nat one reference site','#DCEEEA')
    box(a,.36,.59,.28,.25,'Resonance catalogue\n+ permitted carriers','#E1ECF4')
    box(a,.36,.12,.28,.25,'Carrier and slot selection\n+ receiver assignments','#E1ECF4')
    box(a,.73,.59,.24,.25,'Tunable source sends\none payload per slot','#F8E9DB')
    box(a,.73,.12,.24,.25,'Parallel gated taps\nfor requested receivers','#F8E9DB')
    arrow(a,.275,.715,.35,.715);arrow(a,.50,.575,.50,.385);arrow(a,.275,.25,.352,.25);arrow(a,.647,.28,.726,.65);arrow(a,.85,.575,.85,.385)
    save(f,'01_architecture')
def traces():
    i=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str});z=np.load(ROOT/'data/spectra.npz')
    peaks=get_peaks()
    f,axs=plt.subplots(2,1,figsize=(7,3.6),layout='constrained')
    for ax,(plat,die,site) in zip(axs,[('A4',2,'440'),('A1',10,None)]):
        a=i[(i.platform==plat)&(i.die==die)&(i.scan==1)]
        if site:a=a[(a.site==site)&(a.scan_start_pm==1480000)]
        else:a=a.iloc[[0]]
        j=a.row.iloc[0];wv=z['wavelength_pm'];power=z['power'][j]
        ax.plot(wv/1000,power,color=BLUE,lw=.85);pp=peaks[j];pos=np.searchsorted(wv,pp)
        ax.scatter(pp/1000,power[pos],s=22,facecolor='white',edgecolor=GOLD,lw=1.4,zorder=3,label='Qualified notch')
        ax.axvspan(1540,1560,color=TEAL,alpha=.075)
        ax.set_ylabel('Power (dB scale)');ax.set_title(f'{plat} · die {die} · site {a.site.iloc[0]}',loc='left');ax.set_xlim(1535,1563)
    axs[0].legend(loc='lower right',frameon=False);axs[-1].set_xlabel('Wavelength (nm)');save(f,'02_spectra')
def scheduling():
    pp=get_peaks();t=pd.read_csv(R/'primary_groups.csv')
    item=t.query("platform=='A4' and die==2 and group=='local' and anchor_site=='403'") if t.anchor_site.dtype!='object' else t[(t.platform=='A4')&(t.die==2)&(t.group=='local')&(t.anchor_site.astype(str)=='403')]
    sites=item.iloc[0].sites.split('|')
    ix=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str}).query("platform=='A4' and die==2 and scan_start_pm==1480000").set_index('site')
    ch=grid(100);m=np.stack([margins(pp[ix.loc[s,'row']],ch,1000) for s in sites])
    order=ch.argsort();sel=safe_cover(m,cover(m>=0));asgn=assignment(m,sel);sort_idx=np.argsort(order)
    f,(a,b)=plt.subplots(1,2,figsize=(7.0,2.7),gridspec_kw={'width_ratios':[1,2.1]},layout='constrained')
    a.scatter(ix.x_um/1000,ix.y_um/1000,color='#BCC8CF',s=15);sub=ix.loc[sites]
    a.scatter(sub.x_um/1000,sub.y_um/1000,color=TEAL,s=22);a.scatter(sub.x_um.iloc[0]/1000,sub.y_um.iloc[0]/1000,color=GOLD,s=40,marker='*')
    a.set(xlabel='Layout x (mm)',ylabel='Layout y (mm)');a.set_aspect('equal',adjustable='datalim');a.set_title('A   Requested sites',loc='left')
    b.imshow(m[:,order]>=0,aspect='auto',cmap=ListedColormap(['#F1F4F5','#9AC8C0']),vmin=0,vmax=1,interpolation='nearest')
    b.scatter(sort_idx[asgn],np.arange(8),color=DARK,s=17,marker='D');b.set_yticks(range(8),sites)
    ticks=np.arange(0,25,5);b.set_xticks(ticks,[f'{ch[order[j]]/1000:.1f}' for j in ticks]);b.set(xlabel='Source carrier (nm)',ylabel='Site');b.set_title('B   Eligibility and assignment',loc='left')
    save(f,'03_scheduling')
def frontier():
    v=pd.read_csv(R/'inverse_budgets.csv')
    f,axs=plt.subplots(1,2,figsize=(7,2.9),layout='constrained',sharey=True)
    for a,plat in zip(axs,['A4','A1']):
        for kind,c in [('local',TEAL),('uniform',BLUE)]:
            sub=v[(v.platform==plat)&(v.group==kind)]
            for col,sty,lbl in [('one_pm','-','1 slot'),('two_pm','--','≤2 slots')]:
                n=np.sort(sub[col])/1000;x=np.unique(np.r_[0,n[n<=3],3]);y=np.searchsorted(n,x,side='right')/len(n)
                a.step(x,y,where='post',color=c,ls=sty,lw=2,label=f'{kind.capitalize()}, {lbl}')
        a.axvline(1,color=GRAY,lw=.8,ls=':');a.grid(axis='y',alpha=.18);a.set(xlim=(0,3),ylim=(-.015,1.01),xlabel='Available red shift (nm)');a.yaxis.set_major_formatter(PercentFormatter(1))
        a.set_title(f'{plat} · '+('34 dies' if plat=='A4' else 'one die'),loc='left')
    axs[0].set_ylabel('All requested groups served');axs[1].legend(frameon=False,loc='upper left',fontsize=8)
    save(f,'04_frontier')
def spatial():
    v=pd.read_csv(R/'die_results.csv').query("platform=='A4' and setting=='reference'").pivot(index='die',columns='group',values='one')
    p=pd.read_csv(R/'permutation.csv').query("platform=='A4'").groupby('die').one.mean()
    f,axs=plt.subplots(1,2,figsize=(7,3),layout='constrained',gridspec_kw={'width_ratios':[1.55,1]})
    a,b=axs;q=v.sort_values('local');x=np.arange(len(q));a.plot(x,q.local,'o',color=TEAL,ms=3.8,label='Nearby');a.plot(x,p[q.index],'.',color=GOLD,ms=6,label='Permuted spectra');a.set(xlabel='Dies ordered by nearby-group coverage',ylabel='One-slot group coverage',ylim=(-.03,.72));a.yaxis.set_major_formatter(PercentFormatter(1));a.legend(frameon=False,fontsize=8);a.set_title('A   Spatial dependence',loc='left')
    d=pd.read_csv(R/'group_outcomes.csv.gz').query("platform=='A4' and setting=='reference' and group=='local'");n=len(d)
    counts=[(d.slots==i).mean() for i in (1,2,3)]+[(d.slots>=4).mean(),d.slots.isna().mean()]
    b.bar(['1','2','3','4–6','None'],counts,color=[TEAL,TEAL,TEAL,TEAL,GRAY]);b.yaxis.set_major_formatter(PercentFormatter(1));b.set_ylim(0,.62);b.set_xlabel('Minimum slots');b.set_title('B   Service distribution',loc='left')
    for j,c in enumerate(counts):b.text(j,c+.012,f'{100*c:.0f}%',ha='center',fontsize=8)
    save(f,'05_layout')
def repeats():
    q=pd.read_csv(R/'pilot_replay.csv');p=pd.read_csv(R/'pilot_placement.csv')
    f,(a,b)=plt.subplots(1,2,figsize=(7,3.05),layout='constrained')
    tags=['frozen','margin','pilot_only','pilot_margin','fresh_oracle']
    colors=[GRAY,BLUE,TEAL,'#68A695',GOLD]
    names=['Frozen','Margin','Pilot','Pilot + margin','Fresh oracle'];x=np.arange(3)
    for j,(t,c) in enumerate(zip(tags,colors)):
        vals=q[q.policy==t].groupby('die').passed.mean();a.bar(x+(j-2)*.15,vals,width=.15,color=c,label=names[j])
    a.set_xticks(x,['2','5','6']);a.set(ylim=(0,1.05),xlabel='Repeated die',ylabel='Groups spectrally served');a.yaxis.set_major_formatter(PercentFormatter(1));a.set_title('A   Corner reference',loc='left')
    a.legend(ncol=2,fontsize=7,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.2))
    for j,(die,t) in enumerate(p.groupby('die')):
        delta=(t.pilot_only-t.frozen)/t.requests
        y=np.sort(delta);b.scatter(np.linspace(j-.19,j+.19,len(y)),y,s=9,color=[TEAL,BLUE,GOLD][j],alpha=.76)
    b.axhline(0,color=GRAY,ls=':',lw=1);b.set_xticks(x,['2','5','6']);b.set(xlabel='Repeated die',ylabel='Change in served fraction',ylim=(-.83,.8));b.yaxis.set_major_formatter(PercentFormatter(1));b.set_title('B   All reference locations',loc='left')
    save(f,'06_repeat')
if __name__=='__main__':
    architecture();traces();scheduling();frontier();spatial();repeats()

def component_models():
    f,axs=plt.subplots(1,3,figsize=(7,2.25),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.08]})
    a,b,d=axs
    x=np.linspace(-.25,1.25,140);y=np.minimum(x,1-x)
    a.plot(x,y,color=TEAL,lw=2);a.axhline(0,color=GRAY,lw=.8);a.fill_between(x,y,where=(y>=0),alpha=.17,color=TEAL)
    a.set(xlabel='Carrier minus peak (nm)',ylabel='Slack (nm)',xticks=[0,.5,1],ylim=(-.27,.58));a.set_title('A   Tuning interval',loc='left')
    example=np.array([[1,0,1,0],[1,1,0,0],[0,1,0,1],[0,0,1,0]])
    b.imshow(example,cmap=ListedColormap(['#F1F4F5','#9AC8C0']),aspect='auto',interpolation='nearest');b.scatter([2,1,1,2],range(4),s=22,c=DARK,marker='D')
    b.set(xticks=range(4),xticklabels=['a','b','c','d'],yticks=range(4),yticklabels=['1','2','3','4'],xlabel='Candidate carrier',ylabel='Receiver');b.set_title('B   Minimum cover',loc='left')
    d.set(xlim=(0,1),ylim=(0,1));d.axis('off');d.set_title('C   Repeat check',loc='left')
    box(d,.04,.64,.92,.21,'Reference shift','#DCEEEA');box(d,.04,.32,.92,.20,'Update old peaks','#E1ECF4');box(d,.04,.01,.92,.20,'Test other sites','#F8E9DB');arrow(d,.5,.63,.5,.54);arrow(d,.5,.31,.5,.23)
    save(f,'07_components')
if __name__=='__main__':component_models()

def contract_and_width():
    held = pd.read_csv(R/'held_die_targets.csv').sort_values('one_test_count')
    contracts = pd.read_csv(R/'contract_members.csv')
    one = contracts[contracts.one_contract]
    same = one.two_pm.max()
    base = one.one_pm.max()
    two = contracts.loc[contracts.two_contract,'two_pm'].max()
    f,(a,b) = plt.subplots(1,2,figsize=(7,2.65),layout='constrained')
    a.barh([2,1,0],[base/1000,two/1000,same/1000],color=[BLUE,'#91B7B1',TEAL],height=.58)
    a.set_yticks([2,1,0],['1 slot\noriginal groups','≤2 slots\npooled 80%','≤2 slots\nsame groups'])
    for yy,xx in zip([2,1,0],[base,two,same]):a.text(xx/1000+.04,yy,f'{xx/1000:.3f}',va='center',fontsize=8)
    a.set(xlim=(0,2.6),xlabel='Tuning range (nm)');a.set_title('A   Which groups must be served?',loc='left')
    x=np.arange(len(held));b.axhline(.8,color=GRAY,ls=':',lw=1)
    b.plot(x,held.one_test_count/61,'o',color=BLUE,ms=3.8,label='1 slot')
    b.plot(x,held.two_test_count/61,'x',color=GOLD,ms=4.6,label='≤2 slots')
    b.set(xlabel='Held-out dies, ordered by 1-slot coverage',ylabel='Groups served',ylim=(-.04,1.04));b.yaxis.set_major_formatter(PercentFormatter(1));b.legend(frameon=False,fontsize=8)
    b.set_title('B   Range set on the other 33 dies',loc='left')
    save(f,'08_same_groups')
    d=pd.read_csv(R/'notch_half_widths.csv',dtype={'site':str})
    modes=d[(d.platform=='A4')&(d.die==2)&(d.site=='440')]
    mode=modes.loc[(modes.center_pm-1550000).abs().idxmin()]
    ix=pd.read_csv(ROOT/'data/spectra_index.csv',dtype={'site':str})
    row=ix[(ix.platform=='A4')&(ix.die==2)&(ix.site=='440')&(ix.scan_start_pm==1480000)].row.iloc[0]
    source=np.load(ROOT/'data/spectra.npz'); offset=source['wavelength_pm']-mode.center_pm
    lin=10**(source['power'][row]/10)
    l=np.median(lin[(offset>=-550)&(offset<=-300)]);r=np.median(lin[(offset>=300)&(offset<=550)])
    deficit=1-lin/np.interp(offset,[-425,425],[l,r]);deficit/=deficit[offset==0][0]
    f,(a,b)=plt.subplots(1,2,figsize=(7,2.55),layout='constrained')
    window=np.abs(offset)<=210
    a.plot(offset[window],deficit[window],'.-',ms=3.8,color=BLUE)
    a.axhline(.5,color=GRAY,ls=':',lw=1)
    a.plot([-mode.left_interpolated,mode.right_interpolated],[.5,.5],'o',color=GOLD,ms=5)
    a.set(xlabel='Offset from measured center (pm)',ylabel='Relative power deficit');a.set_title('A   Half-depth crossings',loc='left')
    v=pd.read_csv(R/'width_service.csv').query("platform=='A4'").groupby(['width_ghz','crossing']).sum(numeric_only=True)
    for key,label,col,mark in [('one','1 slot',BLUE,'o'),('two','≤2 slots',TEAL,'s')]:
        g=(v[key]/v.requests).unstack()
        b.fill_between(g.index,g.inner,g.outer,color=col,alpha=.13)
        b.plot(g.index,g.interpolated,color=col,marker=mark,ms=3.4,label=label)
    b.set(xlabel='Full centered optical window (GHz)',ylabel='Groups served',ylim=(-.03,1.02),xticks=[0,5,10,15,20,25]);b.yaxis.set_major_formatter(PercentFormatter(1));b.legend(frameon=False,fontsize=8)
    b.set_title('B   A4 at 1 nm tuning range',loc='left');save(f,'09_linewidth')
if __name__=='__main__':contract_and_width()

def switching_and_failures():
    rates=pd.read_csv(R/'source_rate.csv').query("width_ghz==10")
    f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.75),layout='constrained')
    for label,policy,col,mark in [('Minimum changes','optimal',BLUE,'o'),('Online choice','online',GOLD,'s')]:
        prim=rates.query('order==0 and policy==@policy')
        a.plot(prim.settling_to_payload,prim.relative_rate,marker=mark,ms=4,color=col,label=label)
    trials=rates.query("order>0 and policy=='optimal'").groupby('settling_to_payload').relative_rate
    lo,hi=trials.min(),trials.max()
    a.fill_between(lo.index,lo,hi,color=BLUE,alpha=.17,label='100 shuffled orders')
    a.set(xlim=(-.03,1.03),ylim=(.51,.715),xlabel='Settling time / payload duration',ylabel='Two-slot / one-slot request rate')
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));a.legend(frameon=False,fontsize=7.2)
    a.set_title('A   Same 1,541 groups, 10 GHz',loc='left')
    q=pd.read_csv(R/'group_failure_causes.csv').groupby(['platform','prominence_db']).sum(numeric_only=True)
    key=[('A4',2),('A4',3),('A4',6),('A1',2),('A1',3),('A1',6)]
    q=q.reindex(key);base=np.zeros(len(q));y=np.array([6,5,4,2,1,0])
    for label,col,color in [('≤2 slots','at_most_two',TEAL),('>2 slots','more_than_two',GOLD),('Missing catalogue','missing_catalogue','#B8C6CE')]:
        height=q[col]/q.requests
        b.barh(y,height,left=base,color=color,height=.72,label=label)
        base+=height.to_numpy()
    b.set(yticks=y,yticklabels=[f'{p}  {db} dB' for p,db in key],xlabel='Share of local requests',xlim=(0,1))
    b.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    b.legend(loc='upper center',bbox_to_anchor=(.5,-.26),ncol=2,frameon=False,fontsize=7)
    b.set_title('B   Group eligibility at 1 nm',loc='left')
    save(f,'10_source_and_failure')

if __name__=='__main__':
    switching_and_failures()
