"""Evaluate the 10 GHz matched-destination comparison and its transfer across dies."""
import json
import math

import pandas as pd
from analyze import R
from service_targets import threshold

GROUP = ['platform', 'die', 'anchor']

def crossing_contracts(frontiers, one_budget):
    """Reselect a one-slot cohort for each rule and separately test a fixed cohort."""
    a4_interpolated = frontiers.query("platform == 'A4' and crossing == 'interpolated'")
    reference_two = a4_interpolated.loc[a4_interpolated.one_pm <= one_budget, 'two_pm'].max()
    records = []
    for platform, chip in frontiers.groupby('platform'):
        chip_ref = chip.query("crossing == 'interpolated' and one_pm <= @one_budget")
        reference_ids = chip_ref[GROUP]
        for crossing, frame in chip.groupby('crossing', sort=False):
            baseline = frame[frame.one_pm <= one_budget]
            tested = reference_ids.merge(frame, on=GROUP, validate='one_to_one')
            record = {
                'platform': platform, 'crossing': crossing, 'population': len(frame),
                'one_reference_pm': one_budget, 'baseline_groups': len(baseline),
                'matched_two_pm': None, 'tuning_saving_fraction': None,
                'two_slot_payload_copies': None, 'fixed_test_pm': reference_two,
                'interpolated_baseline_groups': len(tested),
                'fixed_groups_retained': int((tested.two_pm <= reference_two).sum()),
            }
            if not baseline.empty:
                matched_two = baseline.two_pm.max()
                extra = int((baseline.one_pm > matched_two).sum())
                record.update(matched_two_pm=matched_two,
                              tuning_saving_fraction=1 - matched_two / one_budget,
                              two_slot_payload_copies=len(baseline) + extra)
            records.append(record)
    summary = pd.DataFrame(records)
    summary['two_slot_payload_copies'] = summary.two_slot_payload_copies.astype('Int64')
    summary.to_csv(R / 'crossing_contracts_10ghz.csv', index=False)

def held_out_retention(center, frontiers):
    """Fit both tuning ranges exclusively on the training dies, then freeze them."""
    finite = frontiers.query("platform == 'A4' and crossing == 'interpolated'")
    data = finite.merge(center[GROUP + ['one_pm']].rename(columns={'one_pm':'center_one_pm'}),
                        on=GROUP, validate='one_to_one')
    records = []
    for die, test in data.groupby('die'):
        train = data[data.die != die]
        one_budget = threshold(train.center_one_pm)
        train_cohort = train[train.one_pm <= one_budget]
        if train_cohort.empty:
            raise ValueError(f'No training groups qualified when die {die} was held out')
        two_budget = train_cohort.two_pm.max()
        cohort = test[test.one_pm <= one_budget]
        retained = int((cohort.two_pm <= two_budget).sum())
        served = test.two_pm <= two_budget
        additional = int((served & (test.one_pm > one_budget)).sum())
        assert retained + additional == int(served.sum())
        records.append({
            'held_die': die, 'training_dies': train.die.nunique(),
            'train_one_pm':one_budget, 'train_two_pm':two_budget,
            'train_groups_qualified':len(train_cohort), 'test_requests':len(test),
            'test_groups_qualified':len(cohort), 'test_groups_retained':retained,
            'missed':len(cohort) - retained,
            'test_groups_newly_served':additional, 'test_groups_served_two':int(served.sum()),
        })
    folds = pd.DataFrame(records)
    folds.to_csv(R / 'held_out_10ghz_contracts.csv', index=False)
    return folds

def summarize_qualification(frontiers, one_budget, folds):
    """Report sensitivity on fixed A4 destinations and variation across held-out dies."""
    primary = frontiers.loc[frontiers.platform == 'A4']
    interpolated = primary.loc[primary.crossing == 'interpolated'].set_index(GROUP)
    cohort = interpolated.loc[interpolated.one_pm <= one_budget]
    inner = primary.loc[primary.crossing == 'inner'].set_index(GROUP).loc[cohort.index]
    full_budget = cohort.two_pm.max()
    ceiling_pm = 3000
    failed_at_ceiling = int((inner.two_pm > ceiling_pm).sum())

    # The empirical quantile includes all requests tied at the selected threshold.
    sorted_budgets = cohort.two_pm.sort_values()
    partial_budget = sorted_budgets.iloc[math.ceil(0.99 * len(cohort)) - 1]
    partial = cohort.loc[cohort.two_pm <= partial_budget]
    full_dies = folds.test_groups_served_two == folds.test_requests
    empty_dies = folds.test_groups_served_two == 0
    summary = {
        'platform': 'A4', 'window_GHz': 10, 'receiver_count': 8,
        'reference_one_slot_pm': float(one_budget),
        'interpolated_qualifying_requests': len(cohort),
        'two_slot_full_retention_pm': float(full_budget),
        'inner_retained_at_full_retention_range': int((inner.two_pm <= full_budget).sum()),
        'ceiling_pm': ceiling_pm, 'inner_failed_at_ceiling': failed_at_ceiling,
        'inner_retained_at_ceiling': len(cohort) - failed_at_ceiling,
        'fractional_retention_target': 0.99, 'fractional_target_range_pm': float(partial_budget),
        'fractional_target_retained': len(partial),
        'fractional_target_payload_copies': int(len(partial) + (partial.one_pm > partial_budget).sum()),
        'full_retention_payload_copies': int(len(cohort) + (cohort.one_pm > full_budget).sum()),
        'held_out_dies': len(folds), 'all_served_dies': folds.loc[full_dies, 'held_die'].tolist(),
        'zero_served_dies': folds.loc[empty_dies, 'held_die'].tolist(),
        'below_half_served_dies': int((2 * folds.test_groups_served_two < folds.test_requests).sum()),
    }
    (R / 'qualification_summary_10ghz.json').write_text(json.dumps(summary, indent=2) + '\n')


def run():
    frontiers = pd.read_csv(R / 'crossing_frontiers_10ghz.csv')
    center = pd.read_csv(R / 'contract_members.csv')
    assert not frontiers.duplicated(GROUP + ['crossing']).any()
    for col in ('one_pm', 'two_pm'):
        by_group = frontiers.pivot(index=GROUP, columns='crossing', values=col)
        assert (by_group.inner >= by_group.interpolated).all()
        assert (by_group.interpolated >= by_group.outer).all()
    one_budget = threshold(center.one_pm)
    crossing_contracts(frontiers, one_budget)
    folds = held_out_retention(center, frontiers)
    summarize_qualification(frontiers, one_budget, folds)

if __name__ == '__main__':
    run()
