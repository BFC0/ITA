"""Build the common-period performance and IC delivery from frozen ledgers."""
import numpy as np
import pandas as pd
import polars as pl

from run import OUT, ROOT, check, digest, read, save_json

KEYS = ['model', 'scenario', 'trade_date']
PERIODS = ['all', '2023', '2024', '2025']
LAYERS = {'gross': 'gross_same_fills_return', 'after_trading': 'pre_fund_fee_return', 'net': 'net_return'}
MODEL_NAMES = {'base': 'LightGBM 1/2 · 1,500 棵', 'ridge': 'Ridge', 'validated_shift0': '原验证窗入选',
               'validated_shift13': '前移验证窗入选', 'benchmark': '月末被动代理'}
LAYERS_CN = {'gross': '毛收益', 'after_trading': '扣交易成本', 'net': '扣基金费用', 'benchmark': '代理基准'}
SCENARIOS = {'low': 2, 'base': 5, 'high': 10, 'reference': 0}


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def select_period(frame, period):
    return frame if period == 'all' else frame[frame.trade_date.str.startswith(period)]


def ratio(mean, std):
    return mean / std if np.isfinite(std) and std > 0 else np.nan


def drawdown(nav):
    return nav / nav.cummax().clip(lower=1) - 1


def report_portfolio(source):
    cfg = source['configuration']
    weekly = pd.read_parquet(OUT / 'portfolio_weekly.parquet').sort_values(KEYS)
    costs = (pl.scan_parquet(OUT / 'portfolio_orders.parquet').group_by(KEYS)
             .agg(pl.col('slippage', 'commission', 'tax', 'cost').sum()).collect().to_pandas())
    weekly = weekly.merge(costs, on=KEYS, validate='1:1')
    assert len(weekly) == 9 * source['weeks']
    close(weekly.trade_cost, weekly.cost)
    close(weekly.trade_cost, weekly.slippage + weekly.commission + weekly.tax)
    weekly['management_fee'] = weekly.start_nav * cfg['annual_management_bps'] / 10000 / cfg['weekly_fee_periods']
    weekly['custody_fee'] = weekly.start_nav * cfg['annual_custody_bps'] / 10000 / cfg['weekly_fee_periods']
    weekly['performance_fee'] = 0.0
    weekly['impact_cost'] = np.nan
    close(weekly.fund_fee, weekly.management_fee + weekly.custody_fee + weekly.performance_fee)
    close(weekly.net_return, weekly.end_nav / weekly.start_nav - 1)
    close(weekly.pre_fund_fee_return, weekly.net_return + weekly.fund_fee / weekly.start_nav)
    close(weekly.gross_same_fills_return, weekly.pre_fund_fee_return + weekly.trade_cost / weekly.start_nav)
    groups = weekly.groupby(['model', 'scenario'], sort=False)
    common = set.intersection(*(set(g.dropna(subset=[*LAYERS.values(), 'benchmark_return']).trade_date) for _, g in groups))
    assert len(common) == source['weeks']
    assert weekly.groupby('trade_date')[['entry', 'exit', 'benchmark_return']].nunique().eq(1).all().all()
    weekly['common_valid'] = weekly.trade_date.isin(common)
    weekly['risk_free_return'] = np.nan
    weekly['official_benchmark_return'] = np.nan
    weekly['benchmark_nav'] = groups.benchmark_return.transform(lambda s: (1 + s).cumprod())
    weekly['benchmark_drawdown'] = groups.benchmark_nav.transform(drawdown)
    for layer, col in LAYERS.items():
        weekly[f'{layer}_excess_return'] = weekly[col] - weekly.benchmark_return
        weekly[f'{layer}_nav'] = groups[col].transform(lambda s: (1 + s).cumprod())
        weekly[f'{layer}_relative_nav'] = weekly[f'{layer}_nav'] / weekly.benchmark_nav
        weekly[f'{layer}_drawdown'] = groups[f'{layer}_nav'].transform(drawdown)
        weekly[f'{layer}_relative_drawdown'] = groups[f'{layer}_relative_nav'].transform(drawdown)
    close(weekly.net_nav, weekly.nav)
    close(weekly.net_relative_nav, weekly.relative_nav)
    assert np.isfinite(weekly[[*LAYERS.values(), 'benchmark_return']]).all().all()
    weekly.drop(columns='cost').to_csv(OUT / 'performance_weekly.csv', index=False)
    records = []
    for period in PERIODS:
        sample = select_period(weekly[weekly.common_valid], period)
        grouped = list(sample.groupby(['model', 'scenario'], sort=False))
        reference = sample.drop_duplicates('trade_date').sort_values('trade_date')
        for (model, scenario), frame in [*grouped, (('benchmark', 'reference'), reference)]:
            series = LAYERS if model != 'benchmark' else {'benchmark': 'benchmark_return'}
            n = len(frame)
            b = frame.benchmark_return
            bp = (1 + b).prod()
            for layer, column in series.items():
                ret = frame[column]
                nav = (1 + ret).cumprod()
                relative = (1 + ret).cumprod() / (1 + b).cumprod()
                active = ret - b
                annual = nav.iloc[-1]**(52 / n) - 1
                benchmark_annual = bp**(52 / n) - 1
                records.append(dict(period=period, model=model, scenario=scenario, layer=layer,
                    weeks=n, first_open=frame.entry.iloc[0], last_open=frame.exit.iloc[-1],
                    cumulative_return=nav.iloc[-1] - 1, annual_return=annual,
                    benchmark_cumulative_return=bp - 1, benchmark_annual_return=benchmark_annual,
                    cumulative_relative_excess=relative.iloc[-1] - 1,
                    annual_relative_excess=relative.iloc[-1]**(52 / n) - 1,
                    annual_return_difference=annual - benchmark_annual,
                    annual_volatility=ret.std(ddof=1) * np.sqrt(52), sharpe=np.nan,
                    sharpe_zero_rf=ratio(ret.mean(), ret.std(ddof=1)) * np.sqrt(52),
                    information_ratio=ratio(active.mean(), active.std(ddof=1)) * np.sqrt(52),
                    tracking_error=active.std(ddof=1) * np.sqrt(52), max_drawdown=drawdown(nav).min(),
                    relative_max_drawdown=drawdown(relative).min(), official_benchmark_annual_return=np.nan,
                    official_annual_excess=np.nan, official_information_ratio=np.nan, official_tracking_error=np.nan))
    summary = pd.DataFrame(records)
    archived = pd.read_csv(OUT / 'portfolio_metrics.csv').rename(columns={'year': 'period'})
    compared = summary[summary.layer.eq('net')].merge(archived, on=['period', 'model', 'scenario'], validate='1:1')
    assert len(compared) == len(archived) == 36
    for actual, old in [('annual_return_x', 'annual_return_y'), ('annual_relative_excess_x', 'annual_relative_excess_y'),
                        ('annual_volatility', 'volatility'), ('information_ratio', 'ir'), ('tracking_error', 'te'),
                        ('max_drawdown_x', 'max_drawdown_y'), ('weeks_x', 'weeks_y')]:
        close(compared[actual], compared[old])
    summary.to_csv(OUT / 'performance_summary.csv', index=False)
    return summary


def report_ic():
    pred = pd.read_parquet(OUT / 'predictions.parquet')
    assert not pred.duplicated(['trade_date', 'stock_code']).any()
    rank = pd.read_csv(OUT / 'weekly_rank_ic.csv', dtype={'trade_date': str}).set_index('trade_date')
    models = rank.columns.drop('rows')
    common = pred[pred.eligible & pred.target.notna()]
    assert (len(common), common.trade_date.nunique()) == (76820, 154)
    assert np.isfinite(common[models.drop('vrb_v1')]).all().all()
    rows = []
    for model in models:
        sample = common[['trade_date', model, 'target']].dropna()
        for date, part in sample.groupby('trade_date'):
            x, y = part[model], part.target
            rows.append(dict(model=model, trade_date=date, rows=len(part), ic=x.corr(y),
                             rank_ic=x.rank().corr(y.rank())))
    weekly = pd.DataFrame(rows)
    close(weekly.pivot(index='trade_date', columns='model', values='rank_ic')[models], rank[models])
    summary = []
    for period in PERIODS:
        for model, g in select_period(weekly, period).groupby('model', sort=False):
            record = dict(period=period, model=model, rows=int(g.loc[g.ic.notna(), 'rows'].sum()),
                          weeks=int(g.ic.count()), rank_ic_weeks=int(g.rank_ic.count()))
            for col in ('ic', 'rank_ic'):
                mean, std = g[col].mean(), g[col].std(ddof=1)
                ir = ratio(mean, std)
                record.update({col: mean, f'{col}_std': std, f'{col}ir_weekly': ir,
                               f'{col}ir_annualized': ir * np.sqrt(52)})
            summary.append(record)
    summary = pd.DataFrame(summary)
    weekly.to_csv(OUT / 'ic_weekly.csv', index=False)
    summary.to_csv(OUT / 'ic_summary.csv', index=False)
    return summary


def table(head, rows):
    return '\n'.join('| ' + ' | '.join(map(str, r)) + ' |' for r in [head, ['---'] * len(head), *rows])


def percent(x):
    return f'{x:.2%}' if np.isfinite(x) else '缺输入'


def number(x):
    return f'{x:.2f}' if np.isfinite(x) else '未定义'


def write_report(summary, ic):
    intro = '''# ITA LightGBM 共同有效期绩效与 IC 交付

**共同有效期为 154 个周收益观测**。首个执行开盘为 2023-01-09，最终估值开盘为 2026-01-12。2023、2024、2025 信号年度分别有 50、51、53 周。预测排序使用同一组 76,820 个有标签和预测资格的证券周。

**组合表使用月末权重被动代理。** 本地登记未提供已验收的同频中证 500 全收益指数、无风险利率和 FF3。正式基准、正式超额、正式 IR、正式跟踪误差、正式夏普和 FF3 归因留空。`RF=0` 夏普单列为诊断值。 [训练与交付要求](../../shared/model_training_requirements.md) · [组合原始清单](portfolio_manifest.json) · [完整核验报告](verification-report.md)

## 一、收益分层与逐期净值

- 三层收益基于同一成交、持仓和期初净值。扣基金费用是账本实测净收益，回加当期管理及托管费用得到扣交易成本收益，再回加交易成本得到毛收益。三条净值均将对应周收益从 1 连乘。毛收益与扣交易成本净值用于拆解费用，成交和持仓沿用原模拟。
- 逐期保留三层周收益、与代理基准的周收益差、净值、相对净值及两类回撤。无效收益留空，本次所有组合与三档滑点在 154 周均有效。全期净值峰值沿历史累计，逐年指标用当年首期前的 1 作为初始峰值。年度按预测信号日期划分。
- 费用使用既有情景费率。逐周以调仓前净值为基数计提年管理 50 bp 和托管 10 bp，各除以 52。业绩报酬情景为 0。佣金 3 bp、卖出税情景、双边不利滑点和未估计的冲击均独立列账。金额为 CNY，收益率和相对净值为小数。
- 累计与年化按复利计算，年化指数为 52 ÷ 有效周数。年化相对超额由策略净值除以代理基准净值后年化，另交付两者年化收益的算术差。年化波动、IR 和跟踪误差使用周频样本标准差及 √52。最大回撤以周频净值相对历史峰值计算。代理基准相对自身时跟踪误差为零，IR 未定义。

[逐周净值、回撤与费用明细](performance_weekly.csv) · [全期及逐年完整指标，含全部滑点及收益层](performance_summary.csv) · [运行和输出哈希](performance_manifest.json)

## 二、全期与逐年组合指标

报告主表采用单边 5 bp，2 bp 和 10 bp 分层及逐年指标见完整 CSV。正式夏普全部缺已验收的周无风险收益。
'''
    sections = [intro]
    for period in PERIODS:
        subset = summary[(summary.period == period) & summary.scenario.isin(['base', 'reference'])]
        sections += ['### ' + ('全样本外' if period == 'all' else period), table(
            ['模型', '收益层', '周数', '累计', '年化', '年化相对超额', '年化波动', '夏普 RF=0', 'IR', '跟踪误差', '最大回撤'],
            [[MODEL_NAMES[r.model], LAYERS_CN[r.layer], r.weeks, percent(r.cumulative_return), percent(r.annual_return),
              percent(r.annual_relative_excess), percent(r.annual_volatility), number(r.sharpe_zero_rf),
              number(r.information_ratio), percent(r.tracking_error), percent(r.max_drawdown)] for r in subset.itertuples()])]
    sections += ['''## 三、IC、ICIR 与 Rank IC

逐周 IC 为预测分数与周度个股超额收益标签的横截面 Pearson 相关。Rank IC 为 Spearman 相关。两者分别对有效周等权取平均，使用周度样本标准差。周频 ICIR 为周均 IC 除以周 IC 标准差，年化 ICIR 再乘 √52。Rank ICIR 同理。VRB 单因子用自身覆盖交集，其余模型使用统一评分样本。

[逐周 IC 与 Rank IC](ic_weekly.csv) · [全部模型的全期与逐年 IC、ICIR](ic_summary.csv)''']
    subset = ic[ic.model.isin(['base', 'validated_shift0', 'validated_shift13', 'ridge'])]
    sections.append(table(['期间', '模型', '周数', '证券周', 'IC', '周频 ICIR', '年化 ICIR', 'Rank IC', '年化 Rank ICIR'],
        [[r.period if r.period != 'all' else '全期', MODEL_NAMES[r.model], r.weeks, f'{r.rows:,}', f'{r.ic:.5f}',
          f'{r.icir_weekly:.4f}', f'{r.icir_annualized:.4f}', f'{r.rank_ic:.5f}', f'{r.rank_icir_annualized:.4f}']
         for r in subset.itertuples()]))
    scenarios = pd.read_csv(OUT / 'portfolio_metrics.csv').query('year == "all"').copy()
    scenarios['bps'] = scenarios.scenario.map(SCENARIOS)
    scenarios = scenarios.sort_values(['model', 'bps'])
    sections += ['''## 四、滑点敏感性与正式口径缺失项

下表各项均按费后代理组合计算。未成交金额比例以全部委托金额为分母。三档情景均缺开盘有效涨跌停价，涨停买单及跌停卖单各自的受阻笔数和金额均缺可核验证据。组合容量与冲击缺开盘可成交量及冲击估算。 [全期、逐年滑点指标](portfolio_metrics.csv) · [委托与未成交账本](portfolio_orders.parquet)''',
        table(['模型', '单边滑点 bp', '周数', '年化相对超额', 'IR', '最大回撤', '年化换手', '未成交金额比', '完全未成交笔数比'],
              [[MODEL_NAMES[r.model], r.bps, r.weeks, percent(r.annual_relative_excess), number(r.ir),
                percent(r.max_drawdown), percent(r.annual_turnover), percent(r.unfilled_by_amount),
                percent(r.zero_fill_by_count)] for r in scenarios.itertuples()]),
        'FF3 的周截距、年化 Alpha、三因子暴露、置信区间、标准误、R²、有效样本数和滚动归因缺同频已验收的因子与无风险序列。正式组合的风险和收益评价还需要历史生效成分权重、开盘执行限制与正式全收益基准。']
    (OUT / 'performance-delivery.md').write_text('\n\n'.join(sections) + '\n', encoding='utf-8')


def main():
    portfolio = read(OUT / 'portfolio_manifest.json')
    predictions = read(OUT / 'manifest.json')
    check(ROOT, portfolio['inputs'])
    check(OUT, portfolio['outputs'])
    check(OUT, {name: predictions['outputs'][name] for name in ['predictions.parquet', 'weekly_rank_ic.csv']})
    assert portfolio['predictions'] == predictions['outputs']['predictions.parquet']
    summary = report_portfolio(portfolio)
    ic = report_ic()
    assert (len(summary), len(ic)) == (112, 124)
    write_report(summary, ic)
    outputs = ['performance_weekly.csv', 'performance_summary.csv', 'ic_weekly.csv', 'ic_summary.csv', 'performance-delivery.md']
    save_json(OUT / 'performance_manifest.json', dict(dataset_version=predictions['dataset_version'],
        required_standard=digest(ROOT / 'shared/model_training_requirements.md'),
        portfolio_manifest=digest(OUT / 'portfolio_manifest.json'), prediction_manifest=digest(OUT / 'manifest.json'),
        code=digest(OUT / 'performance.py'), common_weeks=154, common_prediction_rows=76820,
        missing_formal_inputs=['official_total_return_benchmark', 'weekly_risk_free_returns', 'weekly_ff3_factors'],
        outputs={p: digest(OUT / p) for p in outputs}))
    print('Delivered and reconciled 1,386 strategy-period ledger rows, 112 performance summaries and 124 IC summaries.')


if __name__ == '__main__':
    main()
