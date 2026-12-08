"""Run the archived proxy rules with the hybrid score and compare the same fills policy."""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import polars as pl

from run import HERE, KEY, REFERENCE, ROOT, check, digest, read, save_json


def main(out):
    source = ROOT / 'outputs/lgbm-stage3-20261206'
    prior = read(source / 'manifest.json')
    check(source, {'run.py': prior['code_sha256'], 'config.json': prior['config_sha256']})
    baseline = read(REFERENCE / 'portfolio_manifest.json')
    check(source, {'manifest.json': baseline['stage3_manifest']})
    archived = 'portfolio_weekly.parquet'
    check(REFERENCE, {archived: baseline['outputs'][archived]})
    manifest = read(out / 'manifest.json')
    name = 'predictions.parquet'
    check(out, {name: manifest['outputs'][name]})
    if (out / 'portfolio_manifest.json').exists():
        raise FileExistsError(out / 'portfolio_manifest.json')
    spec = importlib.util.spec_from_file_location('stage3', source / 'run.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    cfg = read(source / 'config.json')
    verified = {}
    panel, codes, columns, days, raw, marks, reasons, returns, market_rows = stage.inputs(verified)
    pred = pl.read_parquet(out / name).select(*KEY, 'eligible', 'ridge', 'nn_lgbm')
    assert panel.select(*KEY, 'eligible', 'ridge').equals(pred.select(*KEY, 'eligible', 'ridge').sort(KEY))
    panel = panel.drop('lgbm_7_31').join(pred.select(*KEY, pl.col('nn_lgbm').alias('lgbm_7_31')),
                                          on=KEY, validate='1:1', maintain_order='left')
    dates = stage.targets(panel, columns, days, returns, cfg)
    for _, _, _, plans, _ in dates:
        plans['nn_lgbm'] = plans.pop('lgbm_7_31')
    archived_ledger = pl.read_parquet(REFERENCE / archived).filter(pl.col('model').is_in(['base', 'ridge']))
    comparison = archived_ledger.filter(pl.col('model') == 'base').select(
        'trade_date', 'scenario', 'benchmark_return', 'ridge_return', pl.col('net_return').alias('base_return'))
    weekly, orders, holdings = [], [], []
    for scenario, bps in cfg['one_way_slippage_bps'].items():
        w, o, h = stage.simulate('nn_lgbm', scenario, bps, dates, codes, days, raw, marks, reasons, cfg)
        weekly.extend(w)
        orders.extend(o)
        holdings.extend(h)
    ledger = (pl.DataFrame(weekly).join(comparison, on=['trade_date', 'scenario'], validate='1:1')
              .sort('scenario', 'trade_date')
              .with_columns((1 + pl.col('net_return')).cum_prod().over('scenario').alias('nav'),
                            ((1 + pl.col('net_return')) / (1 + pl.col('benchmark_return')))
                            .cum_prod().over('scenario').alias('relative_nav')))
    assert ledger.height == len(weekly) == comparison.height
    result = stage.metrics(pl.concat([ledger.drop('base_return'), archived_ledger], how='diagonal'))
    order = pl.DataFrame(orders)
    holding = pl.DataFrame(holdings)
    key = ['scenario', 'trade_date']
    assert order.n_unique(key + ['stock_code']) == order.height
    assert holding.n_unique(key + ['stock_code']) == holding.height
    np.testing.assert_allclose(order['cost'], order['slippage'] + order['commission'] + order['tax'], atol=1e-9)
    blocked = order.filter(pl.col('reason').is_in(['suspended', 'missing_quote', 'missing_or_status']))
    assert blocked.filter(pl.col('filled') != 0).is_empty()
    blocked_sells = blocked.filter(pl.col('side') == 'sell').join(holding, on=key + ['stock_code'], validate='1:1')
    assert blocked_sells.select(pl.col('units_before').eq(pl.col('units_after')).all()).item()
    flows = order.group_by(key).agg(pl.col('cost', 'requested', 'unfilled').sum().name.suffix('_order_sum'))
    totals = (ledger.join(holding.group_by(key).agg(pl.col('value_after').sum()), on=key, validate='1:1')
              .join(flows, on=key, validate='1:1'))
    assert totals.height == ledger.height
    for left, right in [('trade_cost', 'cost'), ('requested', 'requested'), ('unfilled', 'unfilled')]:
        np.testing.assert_allclose(totals[left], totals[f'{right}_order_sum'], rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(totals['cash_after'] + totals['value_after'], totals['post_nav'], rtol=1e-12)
    for scenario in ledger.partition_by('scenario'):
        np.testing.assert_allclose(scenario['start_nav'][1:], scenario['end_nav'][:-1], rtol=1e-12)
    ledger.write_parquet(out / archived)
    order.write_parquet(out / 'portfolio_orders.parquet')
    holding.write_parquet(out / 'portfolio_holdings.parquet')
    result.write_csv(out / 'portfolio_metrics.csv')
    files = [archived, 'portfolio_orders.parquet', 'portfolio_holdings.parquet', 'portfolio_metrics.csv']
    save_json(out / 'portfolio_manifest.json', dict(configuration=cfg, inputs=verified,
              stage3_manifest=baseline['stage3_manifest'], baseline_weekly=baseline['outputs'][archived],
              predictions=manifest['outputs'][name], code=digest(Path(__file__)), market_rows=market_rows,
              weeks=len(dates), securities=len(codes), orders=order.height, holdings=holding.height,
              first_open=dates[0][1], final_open=dates[-1][2], outputs={p: digest(out / p) for p in files}))
    print(f'Proxy ledger reconciled: {len(dates)} weeks, {order.height} orders')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'outputs' / f"lgbm-nn-{read(HERE / 'config.json')['version']}")
    main(parser.parse_args().run)
