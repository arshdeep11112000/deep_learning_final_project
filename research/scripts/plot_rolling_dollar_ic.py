"""Build the paired 52-week rank IC chart from cached development-only forecasts."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import MultipleLocator,FormatStrFormatter

OUT=Path(__file__).resolve().parents[1]/'outputs'/'rolling_dollar_ic'
def calculate():
    hist=pd.read_parquet(OUT/'history.parquet')
    u=pd.read_parquet(OUT/'realized.parquet')
    members=pd.read_parquet(OUT/'membership.parquet').loc[hist.index]
    assert hist.index.equals(u.index) and members.sum(axis=1).eq(100).all()
    dates=hist.index
    assert dates[-1]+pd.Timedelta(days=7)==pd.Timestamp('2018-10-26')
    parts=[pd.read_parquet(OUT/f'forecast_{i:04}.parquet') for i in range(0,len(dates),26)]
    forecasts=pd.concat(parts)
    assert forecasts.index.equals(dates)
    signals={'Historical alpha':hist,'Original ensemble':forecasts['Original'].reindex_like(hist),
             'Corrected alignment':forecasts['Corrected'].reindex_like(hist)}
    common=members & np.isfinite(u)
    for panel in signals.values():
        assert not (panel.notna() & ~members).any().any()
        common=common & np.isfinite(panel)
    def ranks(panel):
        return panel.where(common).rank(axis=1)
    target=ranks(u)
    ic=pd.DataFrame({name:ranks(panel).corrwith(target,axis=1) for name,panel in signals.items()})
    assert ic.notna().all().all() and common.sum(axis=1).min()>50
    ic.index=ic.index+pd.Timedelta(days=7)
    ic.index.name='holding_week_end'
    smooth=ic.rolling(52,min_periods=52).mean().dropna()
    assert len(smooth)==len(ic)-51 and ((ic.index[1:]-ic.index[:-1]).days==7).all()
    # Reproduce several points independently from the unranked data.
    from scipy.stats import spearmanr
    for j in [51,len(ic)//2,len(ic)-1]:
        for name,panel in signals.items():
            values=[spearmanr(panel.loc[t,common.loc[t]],u.loc[t,common.loc[t]]).statistic
                    for t in dates[j-51:j+1]]
            np.testing.assert_allclose(np.mean(values),smooth.loc[ic.index[j],name],atol=1e-12)
    ic.assign(common_stocks=common.sum(axis=1).to_numpy()).to_csv(OUT/'weekly_rank_ic.csv')
    smooth.to_csv(OUT/'rolling_52w_rank_ic.csv')
    print('Coverage',common.sum(axis=1).agg(['min','mean','max']).to_dict())
    print('Holding weeks',len(ic),ic.index[[0,-1]],'rolling dates',len(smooth),smooth.index[[0,-1]])
    print(pd.DataFrame({'mean':ic.mean(),'rolling min':smooth.min(),'rolling max':smooth.max(),
                        'positive windows':(smooth>0).mean()}).round(5))
    print('Correlation of rolling curves',smooth.corr().round(5))
    return ic,smooth

def plot(ic,smooth):
    ink='#162b42'
    mpl.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                         'xtick.color':'#44596d','ytick.color':'#44596d','font.size':11})
    fig,(ax,delta)=plt.subplots(2,1,figsize=(14,8.6),sharex=True,
                               gridspec_kw={'height_ratios':[3.2,1],'hspace':.29})
    fig.subplots_adjust(left=.082,right=.975,top=.785,bottom=.155)
    fig.text(.082,.937,'How well did each signal rank next week’s residual returns?',size=22,weight='bold')
    fig.text(.082,.891,'52-week mean of weekly Spearman rank IC   /   Top 100 by trailing dollar volume, refreshed weekly',size=13,color='#476075')
    colors=['#027c74','#213f89','#d45213']
    for j,name in enumerate(smooth):
        ax.plot(smooth.index,smooth[name],color=colors[j],lw=[1.8,2.4,1.65][j],
                ls=(0,(4,2.5)) if j==2 else '-',label=f'{name}   {ic[name].mean():+.4f}')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.015),frameon=False,ncol=3,
              borderaxespad=0,fontsize=11,handlelength=3.5,columnspacing=2.4)
    fig.text(.976,.812,'Full-sample mean IC',ha='right',color='#52667a',size=10)
    ax.set_ylabel('Rank IC',labelpad=12)
    gap=smooth.iloc[:,2]-smooth.iloc[:,1]
    delta.fill_between(gap.index,0,gap.values,where=gap.values>=0,interpolate=True,color=colors[2])
    delta.fill_between(gap.index,0,gap.values,where=gap.values<=0,interpolate=True,color=colors[1])
    delta.set_title('Corrected alignment minus original ensemble',loc='left',weight='bold',size=12,pad=9)
    delta.set_ylabel('IC difference',labelpad=12)
    for axis in (ax,delta):
        axis.spines[:].set_visible(False)
        axis.grid(axis='y',color='#dce4eb',lw=.75)
        axis.set_axisbelow(True)
        axis.axhline(0,color='#788694',lw=1)
        axis.tick_params(length=0,pad=7)
        axis.margins(x=0,y=.085)
        axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=7 if axis is ax else 4,symmetric=True))
    delta.xaxis.set_major_locator(mdates.YearLocator(2))
    delta.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    fig.text(.082,.068,'Windows end on the holding Friday. Each week uses the same eligible stocks across all three signals.',size=10.5,color='#435970')
    fig.text(.082,.04,f'{len(ic):,} holding weeks from {ic.index.min():%d %b %Y} to {ic.index.max():%d %b %Y}   /   FF5 exposures estimated before each holding week.',size=10.5,color='#435970')
    fig.savefig(OUT/'rolling_rank_ic.png',dpi=160,facecolor='white')
    fig.savefig(OUT/'preview.png',dpi=85,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    plot(*calculate())
