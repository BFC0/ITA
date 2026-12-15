"""Train and freeze the weekly ITA neural-feature LightGBM experiment."""
import argparse
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
import torch

from model import design, feature_names, fit_hidden, predict
from train import KEY, ROOT, digest, fit_preprocess, learner, panel, rank_ic, save_json, split, summarize, transform

HERE = Path(__file__).resolve().parent
REFERENCE = ROOT / 'outputs/lgbm-parameter-sensitivity-20261206'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check(folder, hashes):
    for name, expected in hashes.items():
        if digest(folder / name) != expected:
            raise ValueError(f'SHA-256 mismatch: {folder / name}')


def bounds(frame):
    return dict(rows=len(frame), weeks=frame.trade_date.nunique(), securities=frame.stock_code.nunique(),
                first=frame.trade_date.min(), last=frame.trade_date.max(), label_end=frame.exit.max())


def train(x, y, state, width, config):
    weight, bias = fit_hidden(x, y, width, config['network'])
    model = learner(config, config['min_child_samples'], config['rounds']).fit(
        design(x, weight, bias), y, feature_name=feature_names(state, width)).booster_
    return model, weight, bias


def evaluate(fit, val, candidates, config, year, shift):
    assert fit.exit.max() < val.trade_date.min()
    state, audit = fit_preprocess(fit, candidates, config, include_vrb=True)
    x, val_x = transform(fit, state), transform(val, state)
    scores = val[KEY + ['target']].copy()
    results = []
    for width in config['network']['widths']:
        model, weight, bias = train(x, fit.target, state, width, config)
        field = f'width_{width}'
        scores[field] = model.predict(design(val_x, weight, bias), num_threads=config['threads'])
        results.append(dict(year=year, shift=shift, width=width, trees=model.num_trees(),
                            rank_ic=float(rank_ic(scores, [field])[field].mean()),
                            mse=float(((scores[field] - scores.target) ** 2).mean())))
        print('validation', year, shift, width, round(results[-1]['rank_ic'], 5), flush=True)
    selected = min(results, key=lambda row: (-row['rank_ic'], row['mse'], row['width']))
    selected['selected'] = True
    return selected['width'], results, dict(fit=bounds(fit), validation=bounds(val), audit=audit)


def freeze(frozen, name, refit, test, state, width, config):
    model, weight, bias = train(transform(refit, state), refit.target, state, width, config)
    path = frozen / name
    model.save_model(str(path.with_suffix('.txt')))
    np.savez(path.with_suffix('.npz'), weight=weight, bias=bias)
    save_json(path.with_suffix('.json'), state)
    x = transform(test, state)
    expected = model.predict(design(x, weight, bias), num_threads=config['threads'])
    restored = predict(test, path, read(path.with_suffix('.json')))
    np.testing.assert_allclose(expected, restored, rtol=0, atol=1e-12)
    details = dict(width=width, trees=model.num_trees(), files=[f'{name}.{ext}' for ext in ('txt', 'npz', 'json')],
                   hidden_parameters=int(weight.size + bias.size), max_reload_error=float(np.max(abs(expected - restored))),
                   gain=dict(zip(model.feature_name(), model.feature_importance(importance_type='gain').tolist())))
    if 'vrb_v1' in state['features']:
        x[:, state['features'].index('vrb_v1')] = 0
        counterfactual = model.predict(design(x, weight, bias), num_threads=config['threads'])
        details['vrb_abs_prediction_change_at_training_mean'] = float(np.mean(abs(expected - counterfactual)))
    print('frozen', name, width, flush=True)
    return restored, details


def metrics(out, pred, config, expected):
    models = ['nn_lgbm', 'nn_shift13', 'nn_without_vrb', 'base', 'ridge']
    common = pred.loc[pred.eligible & pred.target.notna()]
    assert pred.loc[pred.eligible, models].notna().all().all()
    assert pred.loc[~pred.eligible, models].isna().all().all()
    weekly = rank_ic(common, models + ['vrb_v1'])
    assert dict(rows=len(common), weeks=len(weekly)) == expected
    assert weekly[models].notna().all().all()
    weekly.index.name = 'trade_date'
    weekly['rows'] = common.groupby('trade_date').size()
    summary, pairs = [], []
    boot = config['paired_bootstrap']
    block = boot['weeks_per_block']
    rng = np.random.default_rng(boot['seed'])
    for period in ['all', *map(str, config['oos_years'])]:
        wk = weekly if period == 'all' else weekly[weekly.index.str.startswith(period)]
        rows = common if period == 'all' else common[common.trade_date.str.startswith(period)]
        for name in models + ['vrb_v1']:
            summary.append(dict(period=period, model=name, rows=rows[name].count(), weeks=wk[name].count(),
                                rank_ic=wk[name].mean(), mse=((rows[name] - rows.target) ** 2).mean()
                                if name != 'vrb_v1' else None))
        n = len(wk)
        starts = rng.integers(n, size=(boot['replicates'], (n + block - 1) // block))
        indices = ((starts[..., None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
        for ref in ['base', 'ridge', 'nn_without_vrb', 'nn_shift13']:
            diff = (wk.nn_lgbm - wk[ref]).to_numpy()
            low, high = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
            pairs.append(dict(period=period, model='nn_lgbm', reference=ref, delta_rank_ic=diff.mean(),
                              ci_low=low, ci_high=high))
    pd.DataFrame(summary).to_csv(out / 'metrics.csv', index=False)
    pd.DataFrame(pairs).to_csv(out / 'paired_comparisons.csv', index=False)
    weekly.to_csv(out / 'weekly_rank_ic.csv')
    summarize(common, ['nn_lgbm', 'nn_without_vrb', 'vrb_v1']).to_csv(out / 'weekly_groups.csv')


def load_panel():
    data, candidates = panel(ROOT / 'outputs/lgbm-month-end-20261206',
                             ROOT / 'outputs/lgbm-weekly-excess-20261206/samples.parquet')
    frame = data.with_columns(pl.when(pl.col('eligible')).then(pl.col('target')).alias('target')).to_pandas()
    frame[KEY] = frame[KEY].astype(str)
    return frame, candidates


def main(config_path):
    config = read(config_path)
    version = config['version']
    run_id = f'lgbm-nn-{version}'
    out = ROOT / 'outputs' / run_id
    frozen = ROOT / 'artifacts/models/lgbm_nn' / version
    if out.exists() or frozen.exists():
        raise FileExistsError(f'Use a new version to preserve existing results: {version}')
    reference = read(REFERENCE / 'manifest.json')
    assert reference['dataset_version'] == '2026-12-05'
    check(ROOT, reference['input_hashes'])
    source_code = {p: h for p, h in reference['code'].items() if not p.startswith('outputs/')}
    check(ROOT, source_code)
    check(REFERENCE, {'predictions.parquet': reference['outputs']['predictions.parquet']})
    print('Source package, tables and reference predictions verified', flush=True)
    frame, candidates = load_panel()
    pred = pd.read_parquet(REFERENCE / 'predictions.parquet', columns=[*KEY, 'eligible', 'target', 'base', 'ridge', 'vrb_v1'])
    pred = pred.set_index(KEY, verify_integrity=True)
    out.mkdir(parents=True)
    frozen.mkdir(parents=True)
    save_json(out / 'config.json', config)
    folds, trials = {}, []
    for year in config['oos_years']:
        widths, windows = {}, {}
        for shift in config['validation_shifts']:
            fit, val, refit, future = split(frame, year, shift, config)
            assert val.exit.max() < future.trade_date.min()
            widths[shift], results, windows[shift] = evaluate(fit, val, candidates, config, year, shift)
            trials.extend(results)
        future = future.set_index(KEY, verify_integrity=True)
        pd.testing.assert_frame_equal(future[['eligible', 'target']], pred.loc[future.index, ['eligible', 'target']])
        test = future[future.eligible]
        state, audit = fit_preprocess(refit, candidates, config, include_vrb=True)
        no_vrb, ablation_audit = fit_preprocess(refit, candidates, config, include_vrb=False)
        assert 'vrb_v1' in state['features'] and 'vrb_v1' not in no_vrb['features']
        fold = dict(refit=bounds(refit), validations=windows, audit=audit, ablation_audit=ablation_audit,
                    oos=dict(rows=len(future), eligible=len(test), labeled=int(test.target.notna().sum()),
                             securities=test.index.get_level_values('stock_code').nunique(),
                             weeks=future.index.get_level_values('trade_date').nunique(),
                             first=future.index.get_level_values('trade_date').min(),
                             last=future.index.get_level_values('trade_date').max()), models={})
        variants = {'nn_lgbm': (state, widths[0]), 'nn_shift13': (state, widths[13]),
                    'nn_without_vrb': (no_vrb, widths[0])}
        trained = {}
        for name, (prep, width) in variants.items():
            key = (tuple(prep['features']), width)
            if key not in trained:
                trained[key] = freeze(frozen, f'{year}-{name}', refit, test, prep, width, config)
            pred.loc[test.index, name], fold['models'][name] = trained[key]
        folds[year] = fold
    pred = pred.reset_index()
    metrics(out, pred, config, reference['common'])
    pred.to_parquet(out / 'predictions.parquet', index=False)
    pd.DataFrame(trials).to_csv(out / 'validation.csv', index=False)
    save_json(out / 'folds.json', folds)
    paths = [HERE / 'model.py', HERE / 'run.py', config_path]
    code = source_code | {p.name: digest(p) for p in paths}
    versions = dict(python=sys.version, torch=torch.__version__, lightgbm=lgb.__version__, pandas=pd.__version__,
                    polars=pl.__version__, numpy=np.__version__)
    save_json(frozen / 'manifest.json', dict(model_id=config['model_id'], version=version, run_id=run_id,
              code=code, versions=versions, config=config, folds=folds,
              artifacts={p.name: digest(p) for p in frozen.iterdir()}))
    files = {p.name: digest(p) for p in out.iterdir() if p.suffix in ('.csv', '.json', '.parquet')}
    save_json(out / 'manifest.json', dict(model_id=config['model_id'], version=version, run_id=run_id,
              code=code, versions=versions, dataset_version=reference['dataset_version'],
              input_hashes=reference['input_hashes'], reference_manifest=digest(REFERENCE / 'manifest.json'),
              reference_predictions=reference['outputs']['predictions.parquet'], common=reference['common'],
              data_notes='Monthly membership proxy; refer to the verified weekly panel manifest for source coverage and gaps.',
              frozen=frozen.relative_to(ROOT).as_posix(), frozen_manifest=digest(frozen / 'manifest.json'), outputs=files))
    print('Run and frozen manifests completed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'config.json')
    main(parser.parse_args().config)
