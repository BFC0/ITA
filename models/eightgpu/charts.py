def charts(w,names):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import pandas as pd
    x=w.query('year>0 and shift==0 and sl==1 and size==10 and impact_coeff==0')
    fig=make_subplots(rows=3,cols=1,shared_xaxes=True,vertical_spacing=.06,subplot_titles=['费后净值','相对净值','费后回撤'])
    colors=['#006f65','#cc4e25','#6245ba','#128ab8','#9a6c11','#ba357a','#394db5','#995043']
    for j,k in enumerate(list(names)[:8]):
        for method,label in [('B','原版'),('off','原版无平滑'),('raw','截图无平滑')]:
            b=x[(x.loss==k)&(x.method==method)]
            dates=pd.to_datetime([b.signal.iloc[0],*b.end],format='%Y%m%d')
            for i,col in enumerate(['fund_nav','relative','drawdown'],1):
                fig.add_trace(go.Scatter(x=dates,y=[0 if i==3 else 1,*b[col]],name=names[k]+' · '+label,showlegend=i==1,legendgroup=k+method,visible=True if k in ['B0','P1','P12'] and method!='raw' else 'legendonly',line=dict(color=colors[j],width=1.9,dash='solid' if method=='B' else 'dash' if method=='off' else 'dot')),row=i,col=1)
    fig.add_trace(go.Scatter(x=dates,y=[1,*b.index_nav],name='中证 500 全收益',line=dict(color='#667788',width=1.4)),row=1,col=1)
    fig.update_layout(height=850,hovermode='x unified',template='plotly_white',margin=dict(t=45,b=40,l=55,r=18),font=dict(family='Microsoft YaHei',size=12))
    fig.update_yaxes(tickformat='.0%',row=3,col=1)
    return '<h2>主窗周度路径</h2><p>实线为原版，虚线为原版无平滑，点线为截图无平滑版。点击图例可切换各损失，双击可单独查看。</p>'+fig.to_html(full_html=False,include_plotlyjs=True,config=dict(displaylogo=False))
