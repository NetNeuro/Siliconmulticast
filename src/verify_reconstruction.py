"""Compare independently reconstructed key manuscript figures to stated rounded values."""
from pathlib import Path
import math
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'; rows=[]
def check(name, actual, reported, atol):
    ok=abs(actual-reported)<=atol;rows.append((name,actual,reported,atol,ok))
    print(('PASS' if ok else 'FAIL'),name,round(float(actual),6),'reported',reported)
base=pd.read_csv(R/'independent_reconstructed_frontier.csv')
for group,expected,count in [('local',[2.28,1.05,0.72],1778),('uniform',[3.96,1.81,1.07],1734)]:
    f=base.query("platform=='A4' and group==@group and fanout==8 and admitted")
    check(group+' admitted',len(f),count,0)
    for col,expected_nm in zip(['one_pm','two_pm','three_pm'],expected):
        check(group+' q90 '+col,float(np.quantile(f[col],.9,method='higher')/1000),expected_nm,.0051)
    if group=='local':check('local paired median reduction',float(np.median(1-f.two_pm/f.one_pm)),.476,.00051)
for group,admitted,expected in [('local',298,[3.64,1.68,6.02,5.34]),('uniform',289,[4.76,3.45,6.28,5.44])]:
    f=base.query("platform=='A1' and group==@group and fanout==8 and admitted")
    check('A1 '+group+' admitted',len(f),admitted,0)
    for q,col,value in [(0.8,'two_pm',expected[0]),(.8,'three_pm',expected[1]),(.9,'two_pm',expected[2]),(.9,'three_pm',expected[3])]:
        check(f'A1 {group} q{q} {col}',float(np.quantile(f[col],q,method='higher')/1000),value,.0051)
policy=pd.read_csv(R/'independent_policy.csv');fixed=pd.read_csv(R/'independent_fixed.csv');design=pd.read_csv(R/'independent_design.csv',dtype={'anchor':str})
for group,count,vals in [('local',1778,[1.83,1.59,1.88,3.78]),('uniform',1729,[2.56,1.56,2.66,4.90])]:
    f=policy.query('group==@group');check(group+' served at 1 nm',len(f),count,0)
    for col,v in zip(['slots','heater_mw','greedy_slots','autonomous_slots'],vals):check(group+' '+col,float(f[col].mean()),v,.0051)
    for pol,num in ([('one',353),('pair',1049)] if group=='local' else [('one',84),('pair',651)]):
        check(f'{group} fixed {pol}',int(fixed.query('group==@group and policy==@pol').served.sum()),num,0)
for slot,copies,heater in [(1,1,2.74),(2,1.58,1.69),(3,2.19,1.19)]:
    f=design.query("group=='local' and slot_limit==@slot")
    check(f'local {slot} slot mean copies',float(f.copies.mean()),copies,.0051)
    check(f'local {slot} slot mean heater',float(f.heater_mw.mean()),heater,.0051)
for tag,admitted,expected in [('center',2005,[2.64,1.11,.75]),('width5',2005,[2.74,1.11,.75]),('inner',1681,[2.28,1.13,.75]),('outer',1977,[2.99,1.24,.75]),('width15',252,[None,1.87,.97])]:
    f=pd.read_csv(R/f'{tag}_reconstructed_frontier.csv').query("platform=='A4' and group=='local' and fanout==8 and admitted")
    check(tag+' admitted',len(f),admitted,0)
    for col,v in zip(['one_pm','two_pm','three_pm'],expected):
        q=float(np.quantile(f[col],.9,method='higher')/1000)
        if v is None:check(tag+' one-slot exceeds 7 nm',float(q>7),1,0)
        else:check(tag+' '+col,q,v,.0051)
pd.DataFrame(rows,columns=['check','reconstructed','manuscript','tolerance','pass']).to_csv(R/'independent_verification.csv',index=False)
print('Checks:',len(rows),'passed:',sum(x[-1] for x in rows))
if not all(x[-1] for x in rows):raise SystemExit('One or more checks failed; inspect numerical assumptions.')
