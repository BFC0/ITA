from evaluate import *
import re
def verify_results():
 m=pd.read_csv('metrics.csv')
 assert len(m)==480 and m.IR.notna().sum()==20
 assert m[m.IR.notna()].series.eq('gross').all()
 s=pd.read_csv('signals.csv')
 assert s[s.period=='all'].labels.eq(794084).all()
 assert s[s.period=='all'].N.eq(795008).all()
 a=pd.read_csv('all-weeks.csv')
 assert len(a)==20*154
 assert np.allclose(a.fee,(a.buy+a.sell)*.001)
 for k,g in a.groupby('model'):
    slip=.00005 if k.endswith('low') else .0002 if k.endswith('high') else .0001
    assert np.allclose(g.slippage,(g.buy+g.sell)*slip)
    assert np.allclose(g.management+g.custody,g.start*.009/52)
    assert np.allclose(g.gross,g.net+(g.fee+g.slippage+g.impact)/g.start)
    assert np.allclose(g.fund,g.net-.009/52)
    assert g.cash.min()>-.01
    assert np.allclose(g.end_assets.iloc[:-1],g.start.iloc[1:])
    t=pd.read_parquet('ledger/'+k+'.parquet')
    assert np.allclose(t.filled.abs()*.001,t.commission)
    assert (t.loc[t.reason.isin(['up','down','no_quote']),'filled'].abs()<1e-6).all()
    assert np.allclose(t.groupby('signal').actual.sum(),g.invested)
    assert np.allclose(t.groupby('signal').filled.sum(),g.buy-g.sell,atol=1e-5)
 for l in leaves:
    p=pd.read_parquet(f'L{l}.parquet')
    assert p.ex.gt(p.ent).all()
    keys=p[['trade_date','stock_code','ret']]
    if l==7:ref=keys
    else:assert keys.equals(ref)
 for fn in re.findall('(?:src|href)="([^"]+)"',Path('report.html').read_text(encoding='utf8')):
    assert Path(fn).exists(),fn
 manifest=read(Path('manifest.json'))
 for n,h in manifest['artifacts'].items():verify(R/n,h)
 print('PASS',len(manifest['artifacts']),'files, 20 scenarios x 154 weeks; fee, exposure, fills, matched sample, IR scope, links')
if __name__=='__main__':verify_results()

