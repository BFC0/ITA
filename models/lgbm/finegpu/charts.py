def sweep(a,names,focus):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    losses=focus
    from disclosure import labels
    fig=make_subplots(rows=1,cols=2,shared_yaxes=True,subplot_titles=['主窗','验证起点提前四周'])
    for col,s in enumerate([0,4],1):
        for m,color in zip(list(labels),['#007666','#d7542b','#584dbb','#2174b9','#af3678']):
            data=a[(a['shift']==s)&(a.year==0)&(a.method==m)].set_index('loss').loc[losses]
            fig.add_trace(go.Scatter(x=[names[k] for k in losses],y=data.annual_excess,mode='lines+markers',name=labels[m],legendgroup=m,showlegend=s==0,line=dict(color=color),hovertemplate='%{x} · %{y:.2%}'),row=1,col=col)
    fig.update_yaxes(tickformat='.0%')
    fig.update_xaxes(tickangle=-45,type='category')
    fig.update_layout(template='plotly_white',height=430,margin=dict(l=52,r=24,b=80,t=65),legend=dict(orientation='h',y=-.28),hovermode='x unified')
    return fig.to_html(full_html=False,include_plotlyjs=True,config=dict(displaylogo=False))
