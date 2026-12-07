"""Re-score frozen models and reconcile the prediction and portfolio ledgers."""
import hashlib
from pathlib import Path
from zipfile import ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from run import OUT, ROOT, KEY, check, digest, panel, read, transform


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def main():
    manifest = read(OUT / 'manifest.json')
    check(ROOT, manifest['input_hashes'])
    check(ROOT, manifest['code'])
    check(OUT, manifest['outputs'])
    assert digest(ROOT / manifest['source'] / 'manifest.json') == manifest['source_manifest']
    prior = read(ROOT / manifest['source'] / 'manifest.json')
    for path, expected in prior['code'].items():
        if Path(path).name in ('train.py', 'build_weekly.py'):
            assert digest(ROOT / path) == expected
    combined = ROOT / 'outputs/combined-data-20261205'
    registration = read(combined / 'manifest.json')['members']
    used_tables = {Path(path).name: expected for path, expected in manifest['input_hashes'].items()
                   if '/input/' in path and path.endswith('.parquet')}
    assert len(used_tables) == 7
    with ZipFile(combined / 'combined.zip') as archive:
        for file, expected in used_tables.items():
            member = next(name for name in archive.namelist() if Path(name).name == file)
            with archive.open(member) as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == registration[member]['sha256'] == expected
    frozen = ROOT / manifest['frozen']
    assert digest(frozen / 'manifest.json') == manifest['frozen_manifest']
    check(frozen, read(frozen / 'manifest.json')['artifacts'])
    data, _ = panel(ROOT / 'outputs/lgbm-month-end-20261206',
                    ROOT / 'outputs/lgbm-weekly-excess-20261206/samples.parquet')
    labels = data.select('trade_date', 'entry', 'exit', 'total_return', 'constituent_mean', 'target')
    means = labels.group_by('trade_date').agg(pl.col('total_return').mean().alias('independent_mean'))
    aligned = labels.join(means, on='trade_date', validate='m:1')
    close(aligned['constituent_mean'], aligned['independent_mean'])
    close(aligned['target'], aligned['total_return'] - aligned['independent_mean'])
    quotes = ROOT / 'outputs/lgbm-month-end-20261206/input/db/eod_prices.parquet'
    days = (pl.scan_parquet(quotes).select(pl.col('trade_date').cast(pl.String)).unique().sort('trade_date')
            .with_columns(pl.col('trade_date').str.to_date('%Y%m%d').dt.truncate('1w').alias('week'),
                          pl.col('trade_date').shift(-1).alias('entry'))
            .group_by('week', maintain_order=True).last().with_columns(pl.col('entry').shift(-1).alias('exit'))
            .drop('week').collect())
    edges = labels.select('trade_date', 'entry', 'exit').unique().sort('trade_date')
    assert edges.equals(days.join(edges.select('trade_date'), on='trade_date', how='semi').sort('trade_date'))
    future = data.filter(pl.col('trade_date').str.slice(0, 4).is_in(['2023', '2024', '2025'])).to_pandas()
    del data
    pred = pd.read_parquet(OUT / 'predictions.parquet').set_index(KEY, verify_integrity=True)
    future[KEY] = future[KEY].astype(str)
    future = future.set_index(KEY, verify_integrity=True)
    assert future.index.equals(pred.index) and future.eligible.equals(pred.eligible)
    close(future.target.where(future.eligible), pred.target)
    validation = pd.read_csv(OUT / 'validation.csv')
    assert len(validation) == 162
    for fold in read(OUT / 'folds.json'):
        first_prediction = future.loc[future.index.get_level_values('trade_date').str.startswith(
            str(fold['year']))].index.get_level_values('trade_date').min()
        assert fold['refit']['label_end'] < first_prediction
        for selection in fold['selections']:
            window = validation[(validation.year == fold['year']) & (validation['shift'] == selection['shift'])]
            assert len(window) == 27 and window.selected.eq(True).sum() == 1
            victor = window.sort_values(['rank_ic', 'mse', 'rounds', 'model'],
                                       ascending=[False, True, True, True]).iloc[0]
            assert victor.selected == True
            assert selection['fit']['label_end'] < selection['validation']['first'] < first_prediction
            assert (victor.model, victor.rounds) == (selection['selected']['model'], selection['selected']['rounds'])
    max_score_error = 0.
    for weight in sorted(frozen.glob('*.txt')):
        year, name = weight.stem.split('-', 1)
        name = name.replace('-', '_')
        test = future[future.eligible & future.index.get_level_values('trade_date').str.startswith(year)]
        state = read(frozen / f'{weight.stem}-preprocess.json')
        model = lgb.Booster(model_file=str(weight))
        trees = model.dump_model()['tree_info']
        assert max(t['num_leaves'] for t in trees) <= 2
        assert model.feature_name() == state['features']
        assert ('vrb_v1' in state['features']) == (name != 'without_vrb')
        x = transform(test, state)
        scores = model.predict(x)
        expected = pred.loc[test.index, name].to_numpy()
        close(scores, expected)
        max_score_error = max(max_score_error, float(np.max(np.abs(scores - expected))))
        if name == 'base':
            assert len(trees) == 1500
            close(model.predict(x, pred_contrib=True)[:, state['features'].index('vrb_v1')], pred.loc[test.index, 'vrb_shap'])
    common = pred[pred.eligible & pred.target.notna()].reset_index()
    weekly = pd.read_csv(OUT / 'weekly_rank_ic.csv', dtype={'trade_date': str}).set_index('trade_date')
    assert dict(rows=len(common), weeks=len(weekly)) == manifest['common']
    assert weekly.rows.equals(common.groupby('trade_date').size().rename('rows'))
    metrics = pd.read_csv(OUT / 'metrics.csv', dtype={'period': str})
    pairs = pd.read_csv(OUT / 'paired_comparisons.csv', dtype={'period': str})
    columns = metrics.model.unique().tolist()
    for name in columns:
        ranked = common[['trade_date', name, 'target']].dropna().groupby('trade_date')
        scores = ranked.apply(lambda g: g[name].rank().corr(g.target.rank()), include_groups=False)
        close(scores.reindex(weekly.index), weekly[name])
    rng = np.random.default_rng(20261206)
    for period, group in metrics.groupby('period', sort=False):
        w = weekly if period == 'all' else weekly.loc[weekly.index.str.startswith(period)]
        c = common if period == 'all' else common.loc[common.trade_date.str.startswith(period)]
        n = len(w)
        starts = rng.integers(n, size=(10000, (n + 3) // 4))
        indices = np.stack([(starts + i) % n for i in range(4)], axis=-1).reshape(len(starts), -1)[:, :n]
        for row in group.itertuples():
            close(row.rank_ic, w[row.model].mean())
            assert (row.rows, row.weeks) == (c[row.model].count(), w[row.model].count())
            if row.model != 'vrb_v1':
                close(row.mse, ((c[row.model] - c.target)**2).mean())
        for row in pairs[pairs.period == period].itertuples():
            diff = (w[row.model] - w[row.reference]).to_numpy()
            close(row.delta_rank_ic, diff.mean())
            close([row.ci_low, row.ci_high], np.percentile(diff[indices].mean(axis=1), [2.5, 97.5]))
    p = read(OUT / 'portfolio_manifest.json')
    assert digest(OUT.with_name('lgbm-stage3-20261206') / 'manifest.json') == p['stage3_manifest']
    check(ROOT, p['inputs'])
    check(OUT, p['outputs'])
    check(OUT, {'portfolio.py': p['code'], 'predictions.parquet': p['predictions']})
    key = ['model', 'scenario', 'trade_date']
    w = pl.read_parquet(OUT / 'portfolio_weekly.parquet')
    o = pl.read_parquet(OUT / 'portfolio_orders.parquet')
    h = pl.read_parquet(OUT / 'portfolio_holdings.parquet')
    assert w.height == w.n_unique(key) == 9 * p['weeks']
    assert o.height == o.n_unique(key + ['stock_code']) and h.height == h.n_unique(key + ['stock_code'])
    np.testing.assert_allclose(o['cost'], o['slippage'] + o['commission'] + o['tax'], rtol=1e-12, atol=1e-9)
    blocked = o.filter(pl.col('reason').is_in(['suspended', 'missing_quote', 'missing_or_status']))
    assert blocked.filter(pl.col('filled') != 0).is_empty()
    blocked_sells = blocked.filter(pl.col('side') == 'sell').join(h, on=key + ['stock_code'], validate='1:1')
    assert blocked_sells.select(pl.col('units_before').eq(pl.col('units_after')).all()).item()
    agg = o.group_by(key).agg(pl.col('cost', 'requested', 'unfilled').sum())
    holdings = h.group_by(key).agg(pl.col('value_after').sum())
    joined = w.join(agg, on=key, validate='1:1').join(holdings, on=key, validate='1:1')
    assert joined.height == w.height
    for a, b in [('cost', 'trade_cost'), ('requested', 'requested_right'), ('unfilled', 'unfilled_right')]:
        np.testing.assert_allclose(joined[a], joined[b], rtol=1e-12, atol=1e-7)
    np.testing.assert_allclose(joined['cash_after'] + joined['value_after'], joined['post_nav'], rtol=1e-12)
    np.testing.assert_allclose(w['post_nav'], w['start_nav'] - w['trade_cost'] - w['fund_fee'], rtol=1e-12)
    for g in w.partition_by('model', 'scenario'):
        assert g.height == p['weeks']
        close(g['net_return'], g['end_nav'] / g['start_nav'] - 1)
        np.testing.assert_allclose(g['start_nav'][1:], g['end_nav'][:-1], rtol=1e-12)
    reported = pd.read_csv(OUT / 'portfolio_metrics.csv')
    for row in reported.itertuples():
        g = w.filter((pl.col('model') == row.model) & (pl.col('scenario') == row.scenario))
        if row.year != 'all':
            g = g.filter(pl.col('trade_date').str.starts_with(row.year))
        ret, bench, ridge = (g[col].to_numpy() for col in ('net_return', 'benchmark_return', 'ridge_return'))
        relative = np.prod(1 + ret) / np.prod(1 + bench)
        active = ret - bench
        close(row.annual_relative_excess, relative**(52 / len(ret)) - 1)
        close(row.paired_ridge_gain, (np.prod(1 + ret) / np.prod(1 + ridge))**(52 / len(ret)) - 1)
        close(row.ir, active.mean() / active.std(ddof=1) * np.sqrt(52))
        assert row.weeks == len(ret)
    print(f'12 frozen models re-scored; max error {max_score_error:g}. All Rank IC, MSE and paired intervals reconciled.')
    print(f'Portfolio reconciled: {w.height:,} active weeks, {o.height:,} orders, {h.height:,} holding ledger rows, '
          f'{blocked_sells.height:,} blocked sells retained.')


if __name__ == '__main__':
    main()
