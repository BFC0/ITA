"""Score eligible rows of a local feature Parquet with one frozen annual model."""
import argparse
from pathlib import Path

import polars as pl

from model import predict
from run import KEY, check, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('frozen', type=Path)
    parser.add_argument('year')
    parser.add_argument('features', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = read(args.frozen / 'manifest.json')
    record = manifest['folds'][args.year]['models']['nn_lgbm']
    check(args.frozen, {name: manifest['artifacts'][name] for name in record['files']})
    path = args.frozen / f'{args.year}-nn_lgbm'
    state = read(path.with_suffix('.json'))
    query = pl.scan_parquet(args.features).select(*KEY, 'eligible', *state['features'])
    rows = query.filter(pl.col('eligible')).collect()
    if rows.is_empty() or not rows['trade_date'].cast(pl.String).str.starts_with(args.year).all():
        raise ValueError('Feature input must contain eligible rows from the model prediction year')
    if rows.n_unique(KEY) != rows.height:
        raise ValueError('Duplicate prediction keys')
    score = predict(rows.to_pandas(), path, state)
    rows.select(*KEY).with_columns(pl.Series('nn_lgbm', score)).write_parquet(args.output)


if __name__ == '__main__':
    main()
