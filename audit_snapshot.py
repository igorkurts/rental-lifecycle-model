"""Independent synthetic scenario for transaction-level financial diagnostics."""
import numpy as np
import pandas as pd

from generate_synthetic import make_snapshot


def make_audit_snapshot(seed=46127):
    """Generate fictional lines with mixed orders and distinct observation units.

    The audit scenario deliberately changes both status composition and within-status
    profit. Every rental has one unit; sales may have multiple units. Order groups
    share a confirmation date but may mix operations and statuses. Product IDs are
    labels unique to a line, not longitudinal identifiers. No external data are read.
    """
    rows, _, _, _, snapshot = make_snapshot(seed=seed)
    rng = np.random.default_rng(seed + 1)
    rows = rows.sample(frac=1, random_state=seed).sort_values('date_confirm', kind='stable').reset_index(drop=True)
    order_ids = np.zeros(len(rows), dtype=int)
    order = 0
    for indices in rows.groupby('date_confirm', sort=True).indices.values():
        position = 0
        while position < len(indices):
            size = min(int(rng.choice([1, 2, 3, 4], p=[.72, .17, .08, .03])), len(indices)-position)
            order += 1
            order_ids[indices[position:position+size]] = order
            position += size
    rows['order_id'] = pd.Series([f'ORDER-{n:07d}' for n in order_ids], dtype='string')
    rows['product_id'] = pd.Series([f'LINE-{n:07d}' for n in range(1, len(rows)+1)], dtype='string')
    rows.loc[rows.is_rental, 'count'] = 1
    sales = ~rows.is_rental
    rows.loc[sales, 'count'] = rng.choice([1, 2, 3, 4], sales.sum(), p=[.75, .16, .07, .02])
    # Independent accounting-like shift in later rental cohorts; this tests whether
    # a composition-only explanation is robust even when cohort age also changes.
    last_window = pd.Timestamp('2026-02-01')
    progress = ((rows.date_confirm - last_window).dt.days /
                (snapshot - last_window).days).clip(0, 1)
    rows.loc[rows.is_rental, 'profit_per_item'] = (
        rows.loc[rows.is_rental, 'profit_per_item']
        - .50 * progress[rows.is_rental] * rows.loc[rows.is_rental, 'price']
    ).round(2)
    return rows[['order_id','product_id','price','count','profit_per_item','status','is_rental','date_confirm']].copy()


if __name__ == '__main__':
    print(make_audit_snapshot().dtypes)
