"""Compare pooled design thresholds, identical destination contracts and held-out dies."""
from pathlib import Path
import math
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / 'results'
TARGET = 0.80

def threshold(values):
    rank = math.ceil(TARGET * len(values)) - 1
    return np.partition(np.asarray(values), rank)[rank]

def run():
    groups = pd.read_csv(RESULTS / 'inverse_budgets.csv').query(
        "platform == 'A4' and group == 'local'").copy()
    one = threshold(groups.one_pm)
    two = threshold(groups.two_pm)
    groups['one_contract'] = groups.one_pm <= one
    groups['two_contract'] = groups.two_pm <= two
    original = groups[groups.one_contract]
    retain_budget = original.two_pm.max()
    assert retain_budget <= one and retain_budget >= two
    assert (groups.two_pm <= groups.one_pm).all()
    rows = []
    for die, test in groups.groupby('die'):
        train = groups[groups.die != die]
        row = {'die':die, 'requests':len(test)}
        for label, col in [('one','one_pm'),('two','two_pm')]:
            b = threshold(train[col])
            row[label + '_train_pm'] = b
            row[label + '_test_count'] = int((test[col] <= b).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv(RESULTS/'held_die_targets.csv',index=False)
    groups.to_csv(RESULTS/'contract_members.csv',index=False)
    by_die = [v[['one_pm','two_pm']].to_numpy() for _,v in groups.groupby('die')]
    arr = np.stack(by_die)
    rng = np.random.default_rng(73116)
    cluster = []
    for _ in range(5000):
        sample = arr[rng.integers(len(arr),size=len(arr))].reshape(-1,2)
        b1,b2 = threshold(sample[:,0]),threshold(sample[:,1])
        cluster.append([b1 if b1<=3000 else np.nan, b2 if b2<=3000 else np.nan, b1>3000, b2>3000])
    boot=pd.DataFrame(cluster,columns=['one_pm','two_pm','one_above_3000','two_above_3000'])
    boot.to_csv(RESULTS/'die_bootstrap_targets.csv',index=False)
    print('budgets',one,two,retain_budget,'retention saving',1-retain_budget/one)
    print(pd.crosstab(groups.one_contract,groups.two_contract))
    print('original set',len(original),'one slot at retained budget',(original.one_pm<=retain_budget).sum())
    print('Bootstrap thresholds above 3 nm:',boot[['one_above_3000','two_above_3000']].sum().to_dict())
    outcomes=pd.DataFrame(rows)
    for label in ['one','two']:
        counts=outcomes[label+'_test_count']
        print(label,'held-die pooled',counts.sum(), 'target dies',(counts>=49).sum(), 'range',counts.min(),counts.max())
if __name__=='__main__':run()
