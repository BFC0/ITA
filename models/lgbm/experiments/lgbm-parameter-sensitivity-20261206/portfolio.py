"""Run the existing stage-three proxy on the recommended and fold-selected scores."""
import importlib.util

import numpy as np
import polars as pl

from run import OUT, ROOT, KEY, digest, read, save_json


def main():
    source = ROOT / 'outputs/lgbm-stage3-20261206'
    spec = importlib.util.spec_from_file_location('stage3', source / 'run.py')
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    prior = read(source / 'manifest.json')
    assert digest(source / 'run.py') == prior['code_sha256']
    assert digest(source / 'config.json') == prior['config_sha256']
    cfg = read(source / 'config.json')
    manifest = read(OUT / 'manifest.json')
    prediction_file = OUT / 'predictions.parquet'
    assert digest(prediction_file) == manifest['outputs'][prediction_file.name]
    stamp = OUT / 'portfolio_manifest.json'
    assert not stamp.exists()
    verified = {}
    panel, codes, columns, days, raw, marks, reasons, returns, market_rows = stage.inputs(verified)
    prediction = pl.read_parquet(prediction_file).select(*KEY, 'eligible', 'ridge', 'base', 'validated_shift0')
    assert panel.select(*KEY, 'eligible', 'ridge').equals(prediction.select(*KEY, 'eligible', 'ridge').sort(KEY))
    panel = panel.drop('lgbm_7_31', 'lgbm_9_63').join(
        prediction.select(*KEY, pl.col('base').alias('lgbm_7_31'),
                          pl.col('validated_shift0').alias('lgbm_9_63')), on=KEY, validate='1:1', maintain_order='left')
    dates = stage.targets(panel, columns, days, returns, cfg)
    for _, _, _, plans, _ in dates:
        plans['base'] = plans.pop('lgbm_7_31')
        plans['validated_shift0'] = plans.pop('lgbm_9_63')
    weekly, orders, holdings = [], [], []
    for model in ('passive', 'ridge', 'base', 'validated_shift0'):
        scenarios = {'reference': 0} if model == 'passive' else cfg['one_way_slippage_bps']
        for scenario, bps in scenarios.items():
            p, o, h = stage.simulate(model, scenario, bps, dates, codes, days, raw, marks, reasons, cfg)
            weekly.extend(p)
            orders.extend(o)
            holdings.extend(h)
    weekly = pl.DataFrame(weekly)
    benchmark = weekly.filter(pl.col('model') == 'passive').select(
        'trade_date', pl.col('net_return').alias('benchmark_return'))
    ridge = weekly.filter(pl.col('model') == 'ridge').select(
        'trade_date', 'scenario', pl.col('net_return').alias('ridge_return'))
    result = (weekly.filter(pl.col('model') != 'passive')
              .join(benchmark, on='trade_date', validate='m:1')
              .join(ridge, on=['trade_date', 'scenario'], validate='m:1')
              .sort('model', 'scenario', 'trade_date')
              .with_columns((1 + pl.col('net_return')).cum_prod().over('model', 'scenario').alias('nav'),
                            ((1 + pl.col('net_return')) / (1 + pl.col('benchmark_return')))
                            .cum_prod().over('model', 'scenario').alias('relative_nav')))
    assert digest(source / 'weekly.parquet') == prior['outputs']['weekly.parquet']
    old_ridge = pl.read_parquet(source / 'weekly.parquet').filter(pl.col('model') == 'ridge')
    keys = ['scenario', 'trade_date', 'net_return', 'benchmark_return']
    old = old_ridge.select(keys).sort(keys[:2])
    new = result.filter(pl.col('model') == 'ridge').select(keys).sort(keys[:2])
    assert new.select(keys[:2]).equals(old.select(keys[:2]))
    np.testing.assert_allclose(new.select(keys[2:]).to_numpy(), old.select(keys[2:]).to_numpy(), rtol=0, atol=1e-12)
    result.write_parquet(OUT / 'portfolio_weekly.parquet')
    for name, table in [('portfolio_orders', pl.DataFrame(orders)), ('portfolio_holdings', pl.DataFrame(holdings))]:
        table.write_parquet(OUT / f'{name}.parquet')
    stage.metrics(result).write_csv(OUT / 'portfolio_metrics.csv')
    files = ['portfolio_weekly.parquet', 'portfolio_orders.parquet', 'portfolio_holdings.parquet', 'portfolio_metrics.csv']
    save_json(stamp, dict(configuration=cfg, inputs=verified, stage3_manifest=digest(source / 'manifest.json'),
                          predictions=digest(prediction_file), code=digest(OUT / 'portfolio.py'),
                          rows=panel.height, eligible=int(panel['eligible'].sum()), securities=len(codes),
                          market_rows=market_rows, weeks=len(dates), first_open=dates[0][1],
                          final_open=dates[-1][2], outputs={p: digest(OUT / p) for p in files}))
    print('Proxy portfolios reconciled against the archived Ridge and passive returns.')


if __name__ == '__main__':
    main()
