"""Portable summaries. All comparisons use matched dates and float decimal returns."""
import numpy as np
import pandas as pd
from pathlib import Path
import integrated_eval as ev
import integrated_run as run

OUT=Path('reports/adequacy')

def learning():
    import matplotlib.pyplot as plt
    frames=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('*_curve.csv'))])
    checks=pd.concat([pd.read_csv(f) for f in sorted(OUT.glob('*_checks.csv'))])
    tab=checks.pivot(index='name',columns='test',values='ic')
    tab['tiny_r2']=checks.groupby('name').tiny_r2.first()
    fig,axes=plt.subplots(2,len(tab),figsize=(14,5),sharey='row',layout='constrained')
    for col,name in enumerate(tab.index):
        for row,task in enumerate(['real','planted']):
            ax=axes[row,col]
            d=frames[(frames.name==name)&(frames.test==task)]
            for color,k in zip(['#087c80','#c84e20'],['train','validation']):
                ax.plot(d.epoch,d[k],color=color,label=k)
            epoch=checks[(checks.name==name)&(checks.test==task)].epoch.iloc[0]
            ax.axvline(epoch,color='#444',ls=':',lw=1)
            if col==0:ax.set_ylabel(task.capitalize()+' MSE')
            if not row:ax.set_title(name)
            else:ax.set_xlabel('Epoch')
            ax.spines[['top','right']].set_visible(False)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('First rolling split   /   Dotted line marks minimum validation loss')
    fig.savefig(OUT/'learning.png',dpi=130)
    plt.close(fig)
    tab.to_csv(OUT/'learning.csv')
    print(tab.round(4).to_string())

def paired(x,ref,length=12):
    d=np.asarray(x)-np.asarray(ref)
    w=ev.block_weights(len(d),length)
    a,b=np.quantile(w@d,[.05,.95])
    return dict(**ev.interval(d,w),low90=a,high90=b)

def book(m,c,s):
    w=ev.allocate(s,c,m['common'],m['groups'],.0025)
    return ev.account(w,m['returns'],c)

