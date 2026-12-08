"""Cross-check selected held-out-die, spatial and drift results."""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'results';results=[]
def test(label,got,expected,tol=0):
 ok=abs(got-expected)<=tol;results.append((label,got,expected,tol,ok));print(('PASS' if ok else 'DIFF'),label,got,expected)
f=pd.read_csv(R/'independent_leave_one_die_out.csv')
for group,expected in [('local',1595),('uniform',1548)]:
 q=f.query('group==@group and slots==2');test(group+' held-out served',int(q.served.sum()),expected)
test('local dies achieving target',int((f.query("group=='local' and slots==2").eval('served/admitted')>=.9).sum()),24)
s=pd.read_csv(R/'independent_spatial_permutation.csv');test('placement measured fraction',s.query('rep==-1').two_served.sum()/2074,.772,.0006)
test('placement permuted fraction (new seed)',s.query('rep>=0').groupby('rep').two_served.sum().mean()/2074,.489,.01)
r=pd.read_csv(R/'repeat_replay.csv');g=r.query("setting=='reference'").groupby('policy')[['admitted','all_fixed','slots']].sum()
for policy,admitted,passed in [('slot_only',167,124),('max_margin',167,134),('greedy',167,134)]:
 test(policy+' first scan admitted',int(g.loc[policy,'admitted']),admitted);test(policy+' later passed',int(g.loc[policy,'all_fixed']),passed)
p=pd.read_csv(R/'pilot_replay.csv').groupby('policy').passed.sum()
for policy,num in [('frozen',120),('pilot_only',153),('pilot_margin',154),('fresh_oracle',159)]:test('reference '+policy,int(p[policy]),num)
pd.DataFrame(results,columns=['check','reconstructed','reported','tolerance','pass']).to_csv(R/'extended_verification.csv',index=False)
print('Checks',len(results),'passed',sum(r[-1] for r in results))
if not all(r[-1] for r in results): raise SystemExit('Differences found: inspect details.')
