"""Reproduce the recommended stump and measure one-parameter sensitivities."""
import json
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
PRIOR = OUT.with_name('lgbm-phase2-20261206-5000-trees')
FROZEN = ROOT / 'artifacts/models/lgbm/20261206-depth1-leaf2-parameter-review'
sys.path.insert(0, str(ROOT / 'models/lgbm'))
from train import KEY, digest, fit_preprocess, learner, panel, rank_ic, save_json, split, summarize, transform

GRID = {
    'learning_rate': [0.01, 0.02, 0.05, 0.10],
    'min_child_samples': [25, 50, 200, 500],
    'reg_alpha': [0.1, 1, 10],
    'reg_lambda': [0, 0.1, 5, 20],
    'min_split_gain': [0.001, 0.01],
    'colsample_bytree': [0.6, 0.8],
    'subsample': [0.6, 0.8],
    'max_bin': [63, 127, 511],
}
DEFAULTS = dict(learning_rate=0.03, min_child_samples=100, reg_alpha=0.0,
                reg_lambda=1.0, min_split_gain=0.0, colsample_bytree=1.0,
                subsample=1.0, subsample_freq=0, max_bin=255)
TRIALS = {'base': {}}
for param, values in GRID.items():
    for value in values:
        TRIALS[f'{param}={value}'] = {param: value}
        if param == 'subsample':
            TRIALS[f'{param}={value}']['subsample_freq'] = 1


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def check(folder, hashes):
    for file, expected in hashes.items():
        assert digest(folder / file) == expected, file


def fit_model(config, changes, rounds, x, y, state):
    return learner(config, 100, rounds).set_params(**changes).fit(
        x, y, feature_name=state['features']).booster_


def boundary(frame):
    return dict(rows=len(frame), weeks=frame.trade_date.nunique(), first=frame.trade_date.min(),
                last=frame.trade_date.max(), label_end=frame.exit.max())


def freeze(model, state, x, name):
    path = FROZEN / f'{name}.txt'
    model.save_model(str(path))
    save_json(FROZEN / f'{name}-preprocess.json', state)
    loaded = lgb.Booster(model_file=str(path))
    assert loaded.feature_name() == state['features']
    np.testing.assert_allclose(loaded.predict(x), model.predict(x), rtol=0, atol=1e-12)
    return loaded


def main():
    assert not (OUT / 'manifest.json').exists()
    reference = read(PRIOR / 'manifest.json')
    assert reference['dataset_version'] == '2026-12-05'
    check(ROOT, reference['inputs'])
    check(PRIOR, reference['outputs'])
    registered = reference['models']['1x2']
    source = ROOT / registered['path']
    check(source, registered['artifacts'] | {'manifest.json': registered['manifest_sha256']})
    config = read(source / 'manifest.json')['config']
    assert (config['max_depth'], config['num_leaves'], config['min_child_samples']) == (1, 2, 100)
    plan = dict(defaults=DEFAULTS, sensitivity=TRIALS, fixed_rounds=1500,
                validation_rounds=[1000, 1500, 2000], shifts=[0, 13],
                validation_selection='Highest mean weekly Rank IC among the full one-at-a-time grid at 1500 rounds and base at 1000/2000; ties by lower MSE, then fewer rounds, then name.',
                bootstrap=dict(block_weeks=4, replicates=10000, seed=20261206))
    save_json(OUT / 'protocol.json', plan)
    data, candidates = panel(ROOT / 'outputs/lgbm-month-end-20261206',
                             ROOT / 'outputs/lgbm-weekly-excess-20261206/samples.parquet')
    frame = data.with_columns(pl.when(pl.col('eligible')).then(pl.col('target')).alias('target')).to_pandas()
    del data
    frame[KEY] = frame[KEY].astype(str)
    prior = pd.read_parquet(PRIOR / 'predictions.parquet').set_index(KEY, verify_integrity=True)
    pred = prior[['eligible', 'target', 'ridge', '1x2_2000']].copy()
    folds, validation = [], []
    FROZEN.mkdir(parents=True, exist_ok=True)
    for year in (2023, 2024, 2025):
        _, _, refit, future = split(frame, year, 0, config)
        future = future.set_index(KEY, verify_integrity=True)
        pd.testing.assert_frame_equal(future[['eligible', 'target']], pred.loc[future.index, ['eligible', 'target']])
        test = future[future.eligible]
        state = read(source / f'{year}-lgbm-preprocess.json')
        assert 'vrb_v1' in state['features']
        x, test_x = transform(refit, state), transform(test, state)
        fold = dict(year=year, refit=boundary(refit), selections=[], trials={})
        for name, changes in TRIALS.items():
            model = fit_model(config, changes, 1500, x, refit.target, state)
            if name == 'base':
                model = freeze(model, state, test_x, f'{year}-base')
                assert model.num_trees() == 1500
                shap = model.predict(test_x, pred_contrib=True)
                np.testing.assert_allclose(shap.sum(axis=1), model.predict(test_x), rtol=0, atol=1e-12)
                pred.loc[test.index, 'vrb_shap'] = shap[:, state['features'].index('vrb_v1')]
                np.testing.assert_allclose(model.predict(test_x), prior.loc[test.index, '1x2_1500'], rtol=0, atol=1e-12)
                fold['gain'] = dict(zip(state['features'], model.feature_importance(importance_type='gain').tolist()))
            pred.loc[test.index, name] = model.predict(test_x)
            fold['trials'][name] = model.num_trees()
        ablated, audit = fit_preprocess(refit, candidates, config, include_vrb=False)
        assert ablated['features'] == [f for f in state['features'] if f != 'vrb_v1']
        ablated_x = transform(test, ablated)
        model = fit_model(config, {}, 1500, transform(refit, ablated), refit.target, ablated)
        pred.loc[test.index, 'without_vrb'] = freeze(model, ablated, ablated_x, f'{year}-without-vrb').predict(ablated_x)
        fold['ablation_audit'] = audit
        pred.loc[test.index, 'vrb_v1'] = test.vrb_v1
        print(year, 'sensitivity and VRB complete', flush=True)
        for shift in plan['shifts']:
            fit, val, _, _ = split(frame, year, shift, config)
            assert val.exit.max() < future.index.get_level_values('trade_date').min()
            val_state, val_audit = fit_preprocess(fit, candidates, config, include_vrb=True)
            a, b = transform(fit, val_state), transform(val, val_state)
            val_scores = val[KEY + ['target']].copy()
            settings = []
            for name, changes in TRIALS.items():
                rounds = plan['validation_rounds'] if name == 'base' else [1500]
                model = fit_model(config, changes, max(rounds), a, fit.target, val_state)
                for n in rounds:
                    field = f'{name}/{n}'
                    val_scores[field] = model.predict(b, num_iteration=n)
                    settings.append((field, name, n, min(n, model.num_trees())))
            weekly = rank_ic(val_scores, [item[0] for item in settings])
            scores = [dict(year=year, shift=shift, model=name, rounds=n, actual_trees=actual,
                           rank_ic=float(weekly[field].mean()),
                           mse=float(((val_scores[field] - val.target)**2).mean()))
                      for field, name, n, actual in settings]
            selected = min(scores, key=lambda s: (-s['rank_ic'], s['mse'], s['rounds'], s['model']))
            selected['selected'] = True
            validation.extend(scores)
            model = fit_model(config, TRIALS[selected['model']], selected['rounds'], x, refit.target, state)
            name = f'validated_shift{shift}'
            pred.loc[test.index, name] = freeze(model, state, test_x, f'{year}-{name}').predict(test_x)
            fold['selections'].append(dict(shift=shift, fit=boundary(fit), validation=boundary(val),
                                           selected=selected, audit=val_audit, actual_trees=model.num_trees()))
            print(year, 'validation', shift, selected, flush=True)
        folds.append(fold)
    pred = pred.reset_index()
    common = pred[pred.eligible & pred.target.notna()]
    scored = [*TRIALS, 'ridge', '1x2_2000', 'without_vrb', 'validated_shift0', 'validated_shift13']
    assert pred.loc[pred.eligible, scored].notna().all().all()
    assert pred.loc[~pred.eligible, scored].isna().all().all()
    weekly = rank_ic(common, scored + ['vrb_v1'])
    assert dict(rows=len(common), weeks=len(weekly)) == reference['common']
    weekly.index.name = 'trade_date'
    weekly['rows'] = common.groupby('trade_date').size()
    metrics, pairs = [], []
    rng = np.random.default_rng(20261206)
    for period in ('all', '2023', '2024', '2025'):
        wk = weekly if period == 'all' else weekly[weekly.index.str.startswith(period)]
        rows = common if period == 'all' else common[common.trade_date.str.startswith(period)]
        n = len(wk)
        starts = rng.integers(n, size=(10000, (n + 3) // 4))
        indices = ((starts[..., None] + np.arange(4)) % n).reshape(len(starts), -1)[:, :n]
        for name in scored + ['vrb_v1']:
            m = rows[['target', name]].dropna()
            metrics.append(dict(period=period, model=name, rows=len(m), weeks=wk[name].count(),
                                rank_ic=wk[name].mean(), mse=((m[name] - m.target)**2).mean() if name in scored else None))
            if name in ('base', 'vrb_v1'):
                continue
            diff = (wk[name] - wk.base).to_numpy()
            low, high = np.percentile(diff[indices].mean(axis=1), [2.5, 97.5])
            pairs.append(dict(period=period, model=name, reference='base', delta_rank_ic=diff.mean(),
                              ci_low=low, ci_high=high, delta_mse=((m[name] - m.target)**2).mean() -
                              ((rows.base - rows.target)**2).mean()))
    pred.to_parquet(OUT / 'predictions.parquet', index=False)
    weekly.to_csv(OUT / 'weekly_rank_ic.csv')
    pd.DataFrame(metrics).to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(pairs).to_csv(OUT / 'paired_comparisons.csv', index=False)
    pd.DataFrame(validation).to_csv(OUT / 'validation.csv', index=False)
    summarize(common, ['base', 'without_vrb', 'vrb_v1']).to_csv(OUT / 'weekly_groups.csv')
    save_json(OUT / 'folds.json', folds)
    fold_files = {p.name: digest(p) for p in FROZEN.iterdir() if p.suffix in ('.txt', '.json') and p.name != 'manifest.json'}
    save_json(FROZEN / 'manifest.json', dict(run=OUT.relative_to(ROOT).as_posix(), config=config,
                                           protocol=plan, artifacts=fold_files))
    files = ['protocol.json', 'predictions.parquet', 'weekly_rank_ic.csv', 'metrics.csv',
             'paired_comparisons.csv', 'validation.csv', 'weekly_groups.csv', 'folds.json']
    save_json(OUT / 'manifest.json', dict(dataset_version=reference['dataset_version'],
              input_hashes=reference['inputs'], source_manifest=digest(PRIOR / 'manifest.json'),
              source=PRIOR.relative_to(ROOT).as_posix(), common=reference['common'],
              code={p.relative_to(ROOT).as_posix(): digest(p) for p in
                    [Path(__file__).resolve(), ROOT / 'models/lgbm/train.py', ROOT / 'models/lgbm/build_weekly.py',
                     ROOT / 'docs/factors/sftp-low-frequency.json']},
              versions=dict(python=sys.version, lightgbm=lgb.__version__, pandas=pd.__version__,
                            polars=pl.__version__, numpy=np.__version__),
              frozen=FROZEN.relative_to(ROOT).as_posix(), frozen_manifest=digest(FROZEN / 'manifest.json'),
              outputs={name: digest(OUT / name) for name in files}))


if __name__ == '__main__':
    main()
