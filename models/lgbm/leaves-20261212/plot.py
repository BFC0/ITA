import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
from matplotlib.ticker import PercentFormatter
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':11,'text.color':'#192f45','axes.labelcolor':'#385066','xtick.color':'#385066','ytick.color':'#385066'})
colors=['#007e78','#3055ac','#bf590e']
def plot(s,period='all'):
    fig,axes=plt.subplots(1,3,figsize=(14,5.1),sharey=True)
    fig.subplots_adjust(top=.72,left=.075,right=.986,bottom=.18,wspace=.10)
    fig.text(.046,.89,'预测分数越高，五日收益越高吗？',fontsize=20,weight='bold')
    fig.text(.047,.81,('2023–2025' if period=='all' else period)+'  /  样本外周信号     深度 6 · 1500 棵树     未扣费 · 组内等权 · 各周等权',color='#50667a')
    for ax,l,c in zip(axes,[7,15,31],colors):
        r=s[(s.model=='L'+str(l))&(s.period==period)].iloc[0]
        y=r[[f'G{i}' for i in range(1,11)]].to_numpy(float)*100
        x=np.arange(1,11)
        ax.axhline(0,color='#a1adbb',lw=1)
        ax.plot(x,y,'o-',lw=2.4,c=c,ms=6)
        for i in np.where(np.diff(y)<0)[0]:ax.plot(x[i:i+2],y[i:i+2],'-o',color='#df284d',lw=3)
        for i in [0,9]:ax.annotate(f'{y[i]:.3f}%',(x[i],y[i]),xytext=(0,12 if i else -19),textcoords='offset points',ha='right' if i else 'left',color=c,weight='bold')
        ax.set_title(f'{l} 叶    |    递增 {r.up}/9    |    首尾差 {100*r.spread:.3f} pp',fontsize=11,pad=12,color=c,weight='bold')
        ax.spines[:].set_visible(False)
        ax.set_xticks(x)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='y',color='#dde5ec',lw=.7)
        ax.set_axisbelow(True)
        ax.margins(y=.18)
        ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    fig.text(.046,.038,'横轴为预测分组，1 最低，10 最高。纵轴为平均五日收益。红线标出相邻组倒挂，首尾差为第 10 组减第 1 组（百分点）。',fontsize=10,color='#50667a')
    fig.savefig('deciles-'+period+'.png',dpi=155)
    plt.close(fig)
if __name__=='__main__':
    for period in ['all','2023','2024','2025']:plot(pd.read_csv('signals.csv'),period)
