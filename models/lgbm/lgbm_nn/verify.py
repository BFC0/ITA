"""Recheck package provenance, time boundaries, frozen scores and proxy outputs."""
import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from model import predict
from run import HERE, KEY, REFERENCE, ROOT, check, load_panel, read


def main(out):
    manifest = read(out / 'manifest.json')
    check(ROOT, manifest['input_hashes'])
    check(ROOT, {p: h for p, h in manifest['code'].items() if '/' in p})
    check(HERE, {p: manifest['code'][p] for p in ('model.py', 'run.py')})
    check(out, manifest['outputs'])
    check(REFERENCE, {'manifest.json': manifest['reference_manifest'],
                      'predictions.parquet': manifest['reference_predictions']})
    combined = ROOT / 'outputs/combined-data-20261205'
    registered = read(combined / 'manifest.json')['members']
    tables = {Path(p).name: h for p, h in manifest['input_hashes'].items()
              if '/input/' in p and p.endswith('.parquet')}
    assert len(tables) == 7
    with ZipFile(combined / 'combined.zip') as archive:
        for member in archive.namelist():
            file = Path(member).name
            if file in tables:
                with archive.open(member) as stream:
                    assert hashlib.file_digest(stream, 'sha256').hexdigest() == registered[member]['sha256'] == tables.pop(file)
    assert not tables
    frozen = ROOT / manifest['frozen']
    check(frozen, {'manifest.json': manifest['frozen_manifest']})
    model_manifest = read(frozen / 'manifest.json')
    check(frozen, model_manifest['artifacts'])
    assert model_manifest['config'] == read(out / 'config.json')
    if (out / 'portfolio_manifest.json').exists():
        portfolio = read(out / 'portfolio_manifest.json')
        check(out, portfolio['outputs'])
        check(ROOT, portfolio['inputs'])
        check(HERE, {'portfolio.py': portfolio['code']})
    frame, _ = load_panel()
    frame = frame.set_index(KEY, verify_integrity=True)
    pred = pd.read_parquet(out / 'predictions.parquet').set_index(KEY, verify_integrity=True)
    pd.testing.assert_frame_equal(frame.loc[pred.index, ['eligible', 'target']], pred[['eligible', 'target']])
    eligible = pred[pred.eligible]
    scores = ['nn_lgbm', 'nn_shift13', 'nn_without_vrb', 'base', 'ridge']
    assert np.isfinite(eligible[scores]).all().all() and pred.loc[~pred.eligible, scores].isna().all().all()
    validation = pd.read_csv(out / 'validation.csv')
    worst = 0.0
    for year, fold in model_manifest['folds'].items():
        assert fold['refit']['label_end'] < fold['oos']['first']
        test = eligible.loc[eligible.index.get_level_values('trade_date').str.startswith(year)]
        for shift, windows in fold['validations'].items():
            assert windows['fit']['label_end'] < windows['validation']['first']
            assert windows['validation']['label_end'] < fold['oos']['first']
            rows = validation[(validation.year == int(year)) & (validation['shift'] == int(shift))]
            assert set(rows.width) == set(model_manifest['config']['network']['widths'])
            winner = rows.sort_values(['rank_ic', 'mse', 'width'], ascending=[False, True, True]).iloc[0]
            name = 'nn_lgbm' if shift == '0' else 'nn_shift13'
            assert rows.selected.eq(True).sum() == 1 and winner.selected == True
            assert winner.width == fold['models'][name]['width']
        for name, record in fold['models'].items():
            path = frozen / Path(record['files'][0]).stem
            state = read(path.with_suffix('.json'))
            assert ('vrb_v1' in state['features']) == (name != 'nn_without_vrb')
            actual = predict(frame.loc[test.index], path, state)
            np.testing.assert_allclose(actual, test[name], atol=1e-12, rtol=0)
            worst = max(worst, float(np.max(abs(actual - test[name]))))
    common = eligible.dropna(subset=['target'])
    weekly = pd.read_csv(out / 'weekly_rank_ic.csv', dtype={'trade_date': str}).set_index('trade_date')
    assert dict(rows=len(common), weeks=len(weekly)) == manifest['common']
    for day, group in common.groupby(level='trade_date'):
        actual = [spearmanr(group[name], group.target).statistic for name in scores]
        np.testing.assert_allclose(actual, weekly.loc[day, scores], atol=1e-12, rtol=0)
    print(f"Verified {len(eligible)} eligible rows and {len(weekly)} weeks; max frozen score error {worst:.3g}.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'outputs' / f"lgbm-nn-{read(HERE / 'config.json')['version']}")
    main(parser.parse_args().run)
