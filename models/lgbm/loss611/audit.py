from queue_runs import *
from report import inference
os.chdir(OUT)
d=pd.read_csv('performance.csv')
base=d.query("not tuned and stage=='continuous' and year==0 and sl==1 and impact_coeff==0").copy()
assert len(base)==150 and base.n.eq(153).all()
assert len(d.query("not tuned"))==25*2*2*12*3*4
w=pd.read_parquet('weekly.parquet')
wk=w.query("stage=='continuous'").copy()
assert np.allclose(wk.fee,(wk.buy+wk.sell)*.001)
assert wk.cash.min()>=-.01
info=wk.groupby(['loss','shift','method']).target_gap.max().rename('target_peak')
base=base.join(info,on=['loss','shift','method'])
base['eligible']=base.risk_ok&(base.target_peak<=.03000001)
g=base.groupby(['loss','method'])
a=g[['annual_excess','IR','MDD','turn','held','unfilled','fund']].mean()
a['worst_excess']=g.annual_excess.min()
a['max_actual_gap']=g.gap.max()
a['max_target_gap']=g.target_peak.max()
a['both_pass']=g.eligible.all()
a.to_csv('paired.csv')
print(a[a.both_pass].nlargest(5,'annual_excess').round(5))
print(base.groupby('method').eligible.sum())
if not Path('return-tests.csv').exists():
    tests=inference(wk.rename(columns={'loss':'method','method':'rule'}).assign(method=lambda x:x.method.replace('B0','B')),'fund',['shift','rule'])
    tests['ref']='B0'
    tests.to_csv('return-tests.csv',index=False)
cap=d.query("not tuned and stage=='continuous' and year==0 and impact_coeff>0")
cap.groupby(['loss','method','size'])[['annual_excess','IR','MDD','turn','unfilled','impact','part','gap']].mean().to_csv('capacity.csv')
# Confirm each optimizer consumes the same unmodified raw scores.
for loss in tasks:
    for s in (0,4):
        for y in years:
            key=f'{y}-{s}-{loss}'
            m=read(ART/(key+'.json'))
            assert m['boundaries']['train'][2]<m['boundaries']['val'][0]
            assert m['boundaries']['val'][2]<m['boundaries']['test'][0]
            if not s:assert len(m['features'])==[339,329,306][y-2023]
            assert hashfile(OUT/(key+'.npy'))==read(ART/'manifest.json')['runs'][key]['hashes'][key+'.npy']
            if loss=='ridge64':
                mu,sd,_=joblib.load(ART/(key+'.joblib'))
                assert np.isfinite(mu).all() and np.isfinite(sd).all()
print('PASS: 150 models, 3600 fixed scenario books, ledger and split checks')

