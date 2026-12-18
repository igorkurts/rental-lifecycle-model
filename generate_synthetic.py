"""Reproducible fictional rental and sales snapshot with known latent histories."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit


@dataclass(frozen=True)
class Parameters:
    delay: float = 9.5
    exit_rate: float = 0.038
    old_return_rate: float = 0.0035
    old_low_probability: float = 0.16
    cohort_logit_mean: float = float(logit(0.34))
    cohort_logit_sd: float = 0.52


def make_snapshot(seed=17019, horizon=90):
    """Return (observed rows, latent rental histories, arrivals, truth, snapshot date).

    Future dates and latent histories are supplied only for evaluating estimates.
    The observed rows have the same field names and types as a transaction snapshot.
    Each synthetic row has its own order ID. Prices and profits are fictional units.
    """
    rng = np.random.default_rng(seed)
    parameters = Parameters()
    start = pd.Timestamp('2025-01-01')
    snapshot = pd.Timestamp('2026-06-30')
    dates = pd.date_range(start, snapshot + pd.Timedelta(days=horizon), freq='D')
    periods = dates.to_period('M').unique()
    cohort_prob = pd.Series(expit(rng.normal(parameters.cohort_logit_mean,
                                              parameters.cohort_logit_sd, len(periods))),
                            index=periods, name='true_old_probability')

    # Log rates have a stable weekly component, persistent shocks, and Poisson noise.
    indices = np.arange(len(dates))
    arrivals = pd.DataFrame(index=dates)
    for label, mean, persistence, shock, season in [('rental', 32, .94, .04, .22),
                                                   ('sale', 12, .88, .05, .17)]:
        swing = np.zeros(len(dates))
        for day in range(1, len(dates)):
            swing[day] = persistence * swing[day - 1] + rng.normal(0, shock)
        weekly = season * np.cos(2 * np.pi * indices / 7) + .08 * np.sin(4 * np.pi * indices / 7)
        arrivals[label] = rng.poisson(np.exp(np.log(mean) + weekly + swing))
    arrivals.index.name = 'date'

    records, histories = [], []
    order = 0
    for date, counts in arrivals.iterrows():
        age = (snapshot - date).days
        cohort = date.to_period('M')
        for is_rental, count in [(True, counts.rental), (False, counts.sale)]:
            for _ in range(int(count)):
                order += 1
                order_id = f'SIM-{order:07d}'
                price = float(np.round(np.exp(rng.normal(np.log(65), .43)), 2))
                quantity = int(rng.choice([1, 2, 3], p=[.85, .12, .03]))
                product = f'SKU-{rng.integers(1, 101):03d}'
                if is_rental:
                    enter_old = rng.random() < cohort_prob.loc[cohort]
                    new_end = parameters.delay + rng.exponential(1 / parameters.exit_rate)
                    return_age = (new_end + rng.exponential(1 / parameters.old_return_rate)
                                  if enter_old else new_end)
                    histories.append({'order_id': order_id, 'date_confirm': date,
                                      'new_end': new_end, 'return_age': return_age,
                                      'entered_old': enter_old, 'cohort': cohort})
                    if age >= return_age:
                        state = 'Returned'
                        ratio = rng.normal(.72, .19)
                    elif enter_old and age >= new_end:
                        state = 'Shipped'
                        ratio = (rng.normal(-.25, .13) if rng.random() < parameters.old_low_probability
                                 else rng.normal(1.65, .12))
                    else:
                        state = 'Shipped'
                        ratio = rng.normal(-.23, .16)
                else:
                    state = 'Returned' if rng.random() < .10 else 'Shipped'
                    ratio = rng.normal(.20 if state == 'Shipped' else -.08, .12)
                if date <= snapshot:
                    records.append({'order_id': order_id, 'product_id': product,
                                    'status': state, 'is_rental': is_rental,
                                    'date_confirm': date, 'days_out': age,
                                    'price': price, 'profit_per_item': round(price * ratio, 2),
                                    'count': quantity})

    observed = pd.DataFrame(records).astype({'order_id': 'string', 'product_id': 'string',
                                            'status': 'category', 'is_rental': 'bool'})
    history = pd.DataFrame(histories)
    return observed, history, arrivals, {'parameters': parameters, 'cohorts': cohort_prob}, snapshot


if __name__ == '__main__':
    rows, _, _, _, snapshot = make_snapshot()
    print(f'Synthetic snapshot on {snapshot.date()}: {len(rows):,} rows')
    print(rows.dtypes)
