import numpy as np,pandas as pd
def paired():
    w=pd.read_csv('signal-weekly.csv')
    w['spread']=w.G10-w.G1
    out=[]
    for model in ['L7','L31']:
        for name in ['IC','RankIC','spread','fund']:
            if name=='fund':
                d=pd.read_csv(f'weekly/{model}.csv').set_index('signal').fund-pd.read_csv('weekly/L15.csv').set_index('signal').fund
            else:
                x=w.pivot(index='signal',columns='model',values=name)
                d=x[model]-x.L15
            assert len(d)==154 and d.notna().all()
            u=(d-d.mean()).to_numpy()
            se=np.sqrt(u@u+2*sum((1-j/5)*(u[j:]@u[:-j]) for j in range(1,5)))/len(d)
            out.append([model,name,d.mean(),se,d.mean()-1.96*se,d.mean()+1.96*se])
    pd.DataFrame(out,columns='model metric delta se lower upper'.split()).to_csv('paired.csv',index=False)
if __name__=='__main__':paired()
