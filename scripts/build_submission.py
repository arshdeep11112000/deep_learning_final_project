"""Generate the one submission notebook. Keep executable code in sync with tested modules."""
import ast
import base64
import os
from pathlib import Path
import textwrap
import nbformat as nb
from nbclient import NotebookClient

root=Path(__file__).resolve().parents[1]
os.chdir(root)
book=nb.v4.new_notebook(metadata={'kernelspec':dict(name='python3',language='python',display_name='Python 3')})

def cell(kind,text):
    make=nb.v4.new_code_cell if kind=='code' else nb.v4.new_markdown_cell
    book.cells.append(make(textwrap.dedent(text).strip(),id=f'strategy-{len(book.cells):02}'))

def md(text):cell('markdown',text)
def code(text):cell('code',text)

def source(file,*names):
    """Include live implementation excerpts without duplicating hand-maintained code."""
    s=Path(file+'.py').read_text(encoding='utf8')
    nodes={node.name:node for node in ast.parse(s).body if hasattr(node,'name')}
    return '\n\n'.join(ast.get_source_segment(s,nodes[n]) for n in names)

def details(title,file,*names):
    md(f'<details><summary>{title} · {file}.py</summary>\n\n```python\n{source(file,*names)}\n```\n</details>')

md("""
# Does deep learning improve a systematic equity strategy?

**Development study · 100 stocks · 104-week main experiment · 616-week robustness check ending October 2018**

We test two ways a neural model could help. Can it rank next week's factor-adjusted returns? Can it estimate risk well enough to change what we own? We compare both replacements separately and together, then remove components to see which ones matter.

Run all cells from the repository root. The default path starts from frozen forecasts and solves the portfolios again. Set **RETRAIN** to True to rebuild from the source panel with resumable fits. Expand the implementation notes for selected training code. The [analysis report](REPORT.md) interprets the results and the [run guide](INTEGRATION.md) lists dependencies. The assignment-window section below replays the recorded team results separately from development.
""")
code("""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import matplotlib.pyplot as plt
from IPython.display import display
from threadpoolctl import threadpool_limits
import integrated_run as run
import integrated_eval as ev

RETRAIN = False
threads = threadpool_limits(1)
dest = run.DEST
plt.rcParams.update({'figure.dpi':110, 'axes.spines.top':False, 'axes.spines.right':False,
                     'axes.titlelocation':'left', 'axes.titleweight':'bold', 'axes.grid':True,
                     'grid.alpha':.18, 'axes.axisbelow':True, 'font.size':10})
colors = ['#243951','#008577','#be5429','#7564a4','#3277af','#ae3977']
""")
md("""
## 1 · One clock for all four contributions

Freeze the 100 highest mean daily share volumes in 2002 among stocks with at least 200 observations. Reinvest distributions on split-adjusted prices, then use the last observed close in each Friday week. The fixed list avoids hindsight ranking over the evaluation period. Supplied membership and industry labels can still reflect survivorship.

For the trade at Friday **t**, all features, factor coefficients, expected market excess and covariance inputs end by **t−1**. Buy at **t**, mark at **t+1**. The training label is the return over that holding week minus cash and the dot product of lagged 52-week FF5 slopes with the holding week's five factors. The intercept stays in the label. Factor realizations are used only for labels. Rank scores are evaluated against residuals, while portfolios earn total returns.
""")
code("""
if RETRAIN:
    from integrated_data import panel, SEEDS
    p = panel()  # Hard development cutoff and independent OLS label checks
    print(p.x.shape, p.key)
    run.pack_risk(p, dest)  # includes aligned market, group and clock arrays

market, covs = run.load_risk()
dates = pd.DatetimeIndex(market['dates'])
clock = pd.DataFrame({key:market[key] for key in ['available','decision','dates']})
display(clock.iloc[[0,1,-2,-1]])
print(len(market['tickers']), 'stocks across', len(market['sectors']), 'sectors')
print(', '.join(market['features']))
""")
details('Panel construction, lagged inputs and independent label audit','integrated_data','panel')
md("""
## 2 · Fit the expected return models

We apply a within-week z-score to each of 16 technical inputs and five slopes, then clip at ±5. Every method needs 12 consecutive valid snapshots. UpdatedML averages Elastic Net, random forest and XGBoost using 104 completed standardized labels per stock, refitting weekly. MatchedML changes the target to residual percentage points and adopts the neural training dates and four-week cadence.

**Cross** attends across stocks without ticker positions. **Temporal** attends across each stock's last 12 snapshots with learned time positions. **Hybrid** applies stock attention to the final temporal tokens. **MLP** removes attention. **GAT** masks stock attention to common-sector or positively correlated training residual neighbors and self. We remove edge types, randomize edges at fixed count, restrict to self or substitute degree-normalized **GCN** aggregation.

Neural fits use 83 training weeks, one purge, 20 validation weeks and another purge before trading. We minimize equal-week MSE with AdamW, learning rate 0.001, weight decay 0.001, dropout 0.15, gradient norm cap 1, batch size eight weeks, width 32 and two layers per attention stack with four heads. Restore the best validation epoch out of at most 60 with patience eight. Equal weight three standardized seed forecasts per model. Never count seeds as extra weeks.
""")
code("""
if RETRAIN:
    import integrated_alpha as alpha
    for seed in SEEDS:
        for name in alpha.MODELS:
            if name != 'UpdatedML' or seed == 42:
                alpha.produce(p, name, seed)
    run.pack_alpha(p, dest, alpha.MODELS, SEEDS)

raw = run.load_alpha(market)
fits = pd.read_csv(dest/'training.csv')
neural = fits.dropna(subset=['best_epoch'])
assert (pd.to_datetime(neural.val_end) + pd.Timedelta(weeks=1) < pd.to_datetime(neural.decision)).all()
eligible = np.isfinite(raw['UpdatedML'][0]).sum(1)
print('Eligible names per week', eligible.min(), 'to', eligible.max())
display(fits.groupby('name').agg(refits=('seed','size'), train_weeks=('n_train','min'),
        parameters=('parameter_count','max'), median_best_epoch=('best_epoch','median'),
        median_edges=('edges','median')))
""")
details('Model selection, training dates and graph construction','integrated_alpha','fit_block')
details('Set and temporal attention architectures','transformer_alpha','StockSetModel','TemporalStockModel')
details('Masked graph attention and graph convolution','gnn_alpha','GraphAttentionModel','GraphConvolutionModel')
md("""
### Does the signal rank stocks?

One vote per model after within-week scaling. Combined includes UpdatedML, Cross, Temporal, Hybrid and GAT. Neural removes UpdatedML. Each No… variant omits the named model from Combined. Weekly rank IC is Spearman correlation with the next residual. Resample dates jointly to compare with UpdatedML.
""")
code(source('integrated_eval','standardize','signals','rank_ic'))
code("""
scores = signals(raw)
ic = pd.DataFrame({name:rank_ic(x, market['labels']) for name,x in scores.items()}, index=dates)
blocks = ev.block_weights(len(ic))
ic_gain = pd.DataFrame({name:ev.interval((ic[name]-ic.UpdatedML).values,blocks)
                        for name in ic}).T
display(ic_gain.assign(mean_ic=ic.mean())[['mean_ic','gain','lo','hi']].round(4))
""")
md("""
## 3 · Can a better covariance forecast stand on its own?

Compare 52-week Ledoit–Wolf covariance with 104-week standardized shrinkage, zero and constant correlation, and a multiscale sector-adjusted FF5 model with **full** shrunk residual correlation. A VAE reconstructs shrinkage correlations from four spectral factors. The deterministic AE drops posterior sampling and KL. Diffusion conditions on the sample correlation to estimate the sector model's correction in matrix-log coordinates. Direct predicts that correction without a reverse chain. Both learn a historical teacher, so improvement over that teacher is a stronger test than improvement over basic shrinkage.

Annual expanding fits use earlier calendar years only. Each correlation model receives trailing 52-week stock volatilities for allocation. We require positive definiteness at every date.
""")
details('VAE and diffusion layers','matrix_layers','MatrixVAE','Denoise','sample')
details('Annual risk fit and paired deterministic objectives','integrated_risk','fit')
code("""
risk_fits = pd.read_csv(dest/'risk_fits.csv')
assert (risk_fits.query("model == 'Direct'").reverse_delta == 0).all()
risk, risk_pairs, risk_weeks = ev.matrix_diagnostics(covs, market['returns'], market['sd'])
display(risk.set_index('model').round(5))
display(risk_pairs.round(5))
""")
md("""
Lower **QLIKE** rewards both appropriate scale and orientation. **Pair** is mean squared error against standardized realized cross-products. Gains above zero favor the neural model. **Standardized** is RMS whitened return. Low, middle and top are predicted divided by realized RMS in the bottom 25, next 74 and leading direction of the same weekly LW104 standardized basis. Calibration targets one. An average near one can coexist with material underprediction in the leading direction.
""")
code("""
cal = risk.set_index('model')[['low','middle','top']]
fig, ax = plt.subplots(figsize=(9,3.4))
for j, label in enumerate(cal):
    ax.scatter(np.arange(len(cal)) + (j-1)*.17, cal[label], label=label, color=colors[j], s=42)
ax.axhline(1, color='black', lw=1, ls='--')
ax.set_xticks(range(len(cal)), cal.index)
ax.set_ylabel('Forecast RMS / realized RMS')
ax.set_title('Calibration by common risk direction')
ax.legend(ncol=3, loc='lower center')
plt.tight_layout()
plt.show()
""")
md("""
## 4 · Matched portfolios

Use trailing 156-week mean market excess plus 25 weekly basis points per score standard deviation. This is a fixed tilt assumption. We constrain long-only weights to sum to one, with 2% per name and 25% per sector. The scaled quadratic program is equivalent to maximizing expected excess divided by forecast volatility. Charge 10 bp per dollar purchased or sold after prior holdings drift, including the first investment. No terminal liquidation.

The two main alpha recipes cross with all nine covariance estimates. Other signals hold LW52 fixed. The cells below rerun allocation and independently reconstruct the accounting from weights.
""")
details('Homogeneous maximum Sharpe program','integrated_eval','weights','allocate')
code(source('integrated_eval','account','metrics'))
code("""
books, positions = run.simulate(market, covs, scores, cache=None)
for name, w in positions.items():
    risk_name = name.split('/')[1]
    b = account(w, market['returns'], covs[risk_name])
    np.testing.assert_allclose(b, books[name])
stats = pd.DataFrame({name:metrics(b, market['rf']) for name,b in books.items()}).T
net = pd.DataFrame({name:b.net.to_numpy() for name,b in books.items()}, index=dates)
primary = [ev.BASE, *ev.PRIMARY]
required = ['CAGR','Sharpe','Sortino','MaxDD','Calmar','WinRate','Turnover']
display(stats.loc[primary, required + ['Vol','FeesBP']].round(4))
""")
md("""
Rates, drawdowns and two-sided turnover are fractions. FeesBP is annualized. Sharpe and Sortino use excess returns over cash. Win rate counts positive net weeks. Drawdown includes the initial dollar. CAGR compounds while subsequent comparisons use annualized arithmetic net differences.
""")
code("""
fig, (ax, dx) = plt.subplots(2,1,figsize=(10,6),sharex=True,
                             gridspec_kw={'height_ratios':[2,1]})
wealth = pd.concat([pd.DataFrame(1.,index=[clock.decision.iloc[0]],columns=primary),net[primary]+1]).cumprod()
for name,color in zip(primary,colors):
    curve = wealth[name]
    ax.plot(curve, label=name, color=color, lw=1.6)
    dx.plot(100*(curve/curve.cummax()-1), color=color, lw=1.3)
ax.set_title('Net wealth of one dollar')
ax.legend(ncol=2,fontsize=8)
dx.set_ylabel('Drawdown (%)')
plt.tight_layout()
plt.show()
""")
md("""
## 5 · Uncertainty and ablations

A circular paired bootstrap resamples the same 12-week blocks for all strategies, 4,000 times. We annualize weekly differences by 52 and convert to basis points. Report percentile intervals, centered two-sided p-values and Holm correction across the five primary comparisons against UpdatedML/LW52. None of the exploratory scans counts as independent replication.
""")
code("""
tests = ev.comparisons(net)
main = tests.query('block == 12 and holm == holm').set_index('model').loc[list(ev.PRIMARY)]
display(main[['gain','lo','hi','p','holm']].round(4))
display(tests.dropna(subset=['holm']).pivot(index='model', columns='block', values='holm').round(4))
fig, ax = plt.subplots(figsize=(9,3))
for j, (name,row) in enumerate(main.iterrows()):
    ax.hlines(j, row.lo, row.hi, color=colors[j+1], lw=3)
    ax.scatter(row.gain,j,color=colors[j+1],s=52)
ax.axvline(0,color='black',lw=1)
ax.set_yticks(range(len(main)), main.index)
ax.invert_yaxis()
ax.set_title('Annualized net change against UpdatedML / LW52')
ax.set_xlabel('Basis points per year, paired 95% intervals')
plt.tight_layout()
plt.show()
""")
md("""
For each ablation, positive gain favors the first model. The interaction is the gain from changing risk with Combined minus the same change with UpdatedML. A negative interaction indicates that the two replacements deliver less together than their separate gains would suggest.
""")
code("""
display(tests.loc[(tests.block==12) & (tests.ref!=ev.BASE),
                  ['model','ref','gain','lo','hi','p']].round(3))
with pd.option_context('display.max_rows',100):
    display(stats[required+['FeesBP','RiskRMS']].round(4))
""")
md("""
## 6 · Costs, exposure and random starts

Separate gross improvement from the trading it requires. Compute how a smaller score tilt changes the comparison using the same predictions. Finally run each alpha seed individually with LW52. Changing the seed cannot generate new market history.

Active share is half the absolute weight difference summed across stocks and averaged over time. Tracking error is annualized volatility of the gross return difference. The Sharpe intervals recompute both ratios in each paired sample and are descriptive.
""")
code("""
effects = ev.implementation_effects(books, positions, market)
display(effects.loc[effects.model.isin(ev.PRIMARY)].round(4))
""")
code("""
# All inputs are frozen. Only positions and fees vary.
subset = {k:scores[k] for k in ['UpdatedML','Combined','Cross','Temporal','Hybrid','GAT']}
small, _ = run.simulate(market, covs, subset, cache=None, tilt=.0003)
rows = []
for tilt, library in [(25, books), (3, small)]:
    for name in primary[1:]:
        b, base = library[name], library[ev.BASE]
        for fee in [0,5,10,20]:
            delta = (b.gross-base.gross) - fee/1e4*(b.turn-base.turn)
            rows.append((name,tilt,fee,52e4*delta.mean()))
fees = pd.DataFrame(rows,columns=['model','tilt','fee','net_gain_bp'])
display(fees.pivot(index=['model','tilt'],columns='fee',values='net_gain_bp').round(1))

starts = {}
for i, seed in enumerate(run.SEEDS):
    one = signals({key:x[[i % len(x)]] for key,x in raw.items()})
    chosen = {k:one[k] for k in ['Combined','Cross','Temporal','Hybrid','GAT','Neural','MLP','MatchedML']}
    single, _ = run.simulate(market, {'LW52':covs['LW52']}, chosen, cache=None)
    starts[seed] = {k:52e4*(b.net-books[ev.BASE].net).mean() for k,b in single.items()}
display(pd.DataFrame(starts).round(1))
""")
md("""
## 7 · Additional control for training frequency

Hybrid and the baseline differ in how frequently they learn new coefficients. After observing lower trading costs for Hybrid, we ran an exploratory comparison that refits UpdatedML every four weeks while continuing to update features and weights weekly. We verify the forecasts on every shared refit date before comparing returns. The primary family above stays unchanged.
""")
code("""
import integrated_cadence as cadence
if RETRAIN:
    cadence.generate(p)
cadence_stats, cadence_deltas = cadence.evaluate(market, covs, raw)
display(cadence_stats[required+['FeesBP']].round(4))
display(cadence_deltas.round(3))  # gain, lo and hi are net basis points per year
""")
md("""
## 8 · What could hide a genuine improvement?

We conducted five exploratory checks after the initial comparison. Their outcomes did not change the original specifications or the multiple-testing family. The default notebook uses the supplementary fit archives and recomputes the matched comparisons. See [ADEQUACY.md](ADEQUACY.md) for the full protocol.

### 8.1 · Can the networks learn a strong signal?

We deliberately overfit a single training week, then train on a known combination of momentum, reversal, a nonlinear interaction and lagged momentum with additive noise. A dotted line marks the best epoch on validation. The table reports Spearman correlation on 26 later weeks against the true planted score or the observed residual. Placebo and shuffled are the respective controls with training and validation labels permuted within dates. Tiny R² measures the one-week fit against predicting zero.
""")
code("""
import audit_summary as study
from IPython.display import Image
audit = study.OUT
display(pd.read_csv(audit/'learning.csv',index_col=0).round(4))
display(Image(filename=str(audit/'learning.png'),width=1100))
""")
md("""
All but the graph convolution model recovered the strong signal almost perfectly. Removing peer links alone restored its ability to learn the planted stock-specific relationship. Graph averaging can obscure that kind of information. This says little about weak, changing patterns in real markets.

### 8.2 · Does optimizing ranks change the result?

Compare raw percentage-point MSE, cross-sectionally standardized MSE and one minus Pearson correlation. Apply each loss in training and validation. Use forward **Spearman** IC and annualized net basis points for comparison. The paired changes below subtract the raw version of the same architecture.
""")
details('Masked and equal-date objective functions','audit_fits','objective')
code("""
with np.load(audit/'stage2.npz') as z:
    np.testing.assert_array_equal(z['dates'],market['dates'])
    objective_scores = signals({k:z[k] for k in z.files if '_' in k})
objective_ic = {k:rank_ic(x,market['labels']) for k,x in objective_scores.items()}
objective_net = {k:study.book(market,covs['LW52'],x).net.values for k,x in objective_scores.items()}
rows = []
for k, values in objective_net.items():
    ref = k.split('_')[0]+'_raw'
    diff = ev.interval((values-objective_net[ref])*52e4,blocks)
    rows.append(dict(model=k,ic=objective_ic[k].mean(),vs_ml=52e4*(values-net[ev.BASE]).mean(),**diff))
results = pd.DataFrame(rows).set_index('model')
np.testing.assert_allclose(results.gain, pd.read_csv(audit/'stage2.csv').bp_gain, atol=.1)
display(results.round(4))
display(pd.read_csv(audit/'cross_effects.csv').query("ref=='UpdatedML'").round(2))
""")
md("""
The correlation-trained Cross ensemble stands out. Its gain is sensitive to the order of combining models. Averaging scores before optimization beats the weekly baseline by 312 bp, versus 21 bp when averaging allocated weights. The portfolio using the score ensemble differs by about 15% of capital from the average of the three portfolios. This was investigated after seeing the result.

### 8.3 · Sensitivity to training settings

Change one training choice at a time for six prespecified four-week blocks. Compare like dates at seed 42. These blocks are separated in time, so we avoid treating them as one continuous trading history. Treat the strongest settings as exploratory.
""")
code("""
screen = pd.read_csv(audit/'stage3.csv')
display(screen.pivot(index='case',columns='name',values='delta_ic').round(4))
display(screen.pivot(index='case',columns='name',values='block_wins'))
""")
md("""
### 8.4 · Can simple smoothing account for turnover?

Each week the filter blends the latest standardized ML score with its past value. Every 13 weeks an adaptive rule picks the filter closest to Hybrid's past turnover, starting at 50%. It stayed at 50%. The table subtracts each alternative from Hybrid. The gain column is annualized net bp.
""")
code("""
import audit_smoothing
smooth = audit_smoothing.evaluate()
assert abs(smooth.query("model=='EMA1'").CAGR.iloc[0]-stats.loc[ev.BASE,'CAGR']) < 1e-6
""")
md("""
### 8.5 · Historical robustness

The frozen comparison extends UpdatedML and raw Hybrid to January 2007. Earlier weeks are retrospective evidence. Use the identical 25 bp tilt, 2% and 25% caps and 10 bp fees. To keep the homogeneous program feasible during the crisis, floor the common weekly premium at 1 bp, then repeat with 10 bp fixed. The original experiment above is unchanged. The pooled path has one initial purchase. Each separate window starts from cash.

We report 95% paired intervals. Equivalence requires the full 90% interval to fit inside ±100 bp per year for returns or ±0.01 for rank IC. These thresholds are illustrative. An inconclusive difference need not imply equivalence.
""")
code("""
# Recompute the pooled comparison directly from the weekly paths.
history = pd.read_csv(audit/'history.csv')
paths = pd.read_csv(audit/'history_weekly.csv',parse_dates=['date'])
assert paths.date.max()==dates[-1] and paths.date.min()==pd.Timestamp('2007-01-12')
for policy, part in paths.groupby('policy'):
    series = part.pivot(index='date',columns='model',values='net')
    assert len(series)==616 and not series.isna().any().any()
    change = study.paired(52e4*series.Hybrid,52e4*series.UpdatedML)
    check = history.query("period=='pooled' and policy==@policy and block==12").iloc[0]
    np.testing.assert_allclose([change[k] for k in ['gain','lo','hi']],check[['gain','lo','hi']].astype(float),atol=1e-6)
display(history.query('block==12')[['policy','period','weeks','gain','lo','hi','net_equiv',
                                    'ic_gain','ic_lo','ic_hi','ic_equiv']].round(4))
display(history.query("block==12 and policy=='floor'").set_index('period')[
    [name+'_'+metric for name in ['UpdatedML','Hybrid'] for metric in required]].T.round(4))
""")
md("""
### 8.6 · Does the historical advantage survive smoothing?

The extended comparison turned positive, so we repeated the same causal filter over all 616 weeks. This post hoc control uses past turnover to target Hybrid's trading intensity. It never chooses a filter by profitability.
""")
code("""
long = pd.read_csv(audit/'long_control.csv')
display(long.query("policy=='floor'")[['model','CAGR','Sharpe','Turnover','gross_bp','fee_saving','gain','lo','hi']].round(4))
weekly_long = pd.read_csv(audit/'long_control_weekly.csv',parse_dates=['date'])
full = weekly_long.query("policy=='floor'").pivot(index='date',columns='model',values='net')
np.testing.assert_array_equal(full.index.values,series.index.values)
costs = pd.read_csv(audit/'long_costs.csv')
fig,(ax,dx) = plt.subplots(1,2,figsize=(11,3.9),layout='constrained')
for name,label,color in [('UpdatedML','Weekly ML',colors[0]),('Adaptive','Smoothed ML',colors[2]),
                         ('Hybrid','Hybrid',colors[1])]:
    ax.plot((1+full[name]).cumprod(),label=label,color=color,lw=1.5)
    if name!='Hybrid':
        points = costs[(costs.policy=='floor') & (costs.model==name)]
        delta = 52e4*(full.Hybrid-full[name])
        np.testing.assert_allclose(delta.mean(),points.loc[points.cost==10,'gain'],atol=1e-6)
        dx.plot(points.cost,points.gain,'o-',color=color,label='Hybrid less '+label)
ax.set_title('Net wealth of one dollar')
dx.set_title('Annualized net advantage of Hybrid')
dx.axhline(0,color='black',lw=.8)
dx.set_ylabel('Basis points per year')
dx.set_xlabel('Trading cost in bp per dollar')
for chart in (ax,dx):
    chart.legend(fontsize=8)
plt.show()
""")
md("""
## 9 · Interpretation

The longer period changes the conclusion for a single comparison. Hybrid gained 171 bp per year against weekly ML, with a paired 95% interval of +10 to +327 bp. Fee savings explain 135 bp. Against smoothed ML the gain was −32 bp [−200, +131]. We cannot establish practical equivalence or a distinct neural advantage. The original five contrasts concern only the 104-week study.

Four-week ML lowers average turnover from 55.3% to 51.0%. Hybrid reaches 30.8%. Its net gain over four-week ML is 128 bp per year, including 105 bp of fee savings, with a paired interval of −296 to +507 bp. Refitting less frequently explains only part of the cost difference.

The baseline compounded at 13.11% per year compared with 12.55% for Combined / LW52 and 12.82% for Combined / Diffusion. None of the five paired net return intervals excludes zero. Hybrid's exploratory 66 bp annual advantage over UpdatedML comprises 127 bp in fee savings and a 61 bp gross shortfall.

Both neural risk models improve QLIKE over LW52. The sector model performs better on that loss than either neural estimate. Neither stochastic method shows a clear QLIKE gain over its matched deterministic control.

Read the point estimates alongside the paired intervals. Industry and position limits can mute changes in covariance. A lower forecast loss need not imply higher returns. Weekly rebalancing can also turn weak ranking differences into large trading costs. The fixed universe, overlapping training histories and repeated use of development years limit generalization.

See [the separate report](REPORT.md) for the development results, failure modes and decision.
""")

md("""
## 10 · Assignment-window results

The team evaluated the Transformer and GNN on 107 holding weeks from November 2018 through November 2020. The covariance follow-up reused that window after review. It replaced Ledoit–Wolf with the original pairwise VAE in the same minimum-variance portfolio. Treat the covariance follow-up as exploratory. The tables below replay the teams' recorded results. Each table has its own baseline and the underlying comparisons report paired uncertainty.
""")
code("""
from IPython.display import display
fields = ['CAGR', 'Volatility', 'Sharpe', 'Sortino', 'Max Drawdown',
          'Calmar', 'Win Rate', 'Avg Turnover']
attention = pd.read_csv('report_assets/mean_metrics.csv')
display(attention[['stage', 'Strategy', *fields]].round(4))
graph = pd.read_csv('reports/gnn/metrics_mean.csv')
display(graph[['Strategy', *fields]].round(4))
display(pd.read_csv('reports/pair_followup/portfolio.csv').round(4))
display(pd.read_csv('reports/pair_followup/portfolio_gains.csv').round(4))
""")
md("""
The [submission report](REPORT.md) links the full Transformer and GNN comparisons, matched controls and paired inference. The [combined slides](presentation/group_presentation.pdf) summarize all three approaches.
""")

if __name__=='__main__':
    import sys
    target=root/'systematic_equity_strategy.ipynb'
    if '--execute' in sys.argv:
        if sys.platform=='win32' and sys.version_info<(3,14):
            import asyncio
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        os.environ.update({k:'1' for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})
        NotebookClient(book,timeout=1200,kernel_name='python3',record_timing=False).execute()
        for c in book.cells:
            if c.cell_type=='code':
                assert c.execution_count and not any(o.output_type=='error' for o in c.outputs)
    else:
        # Keep drafts away from the last executed submission.
        target=root/'outputs/integration/draft.ipynb'
        target.parent.mkdir(exist_ok=True,parents=True)
    for c in book.cells:
        if c.cell_type=='code':compile(c.source,'notebook','exec')
    nb.validate(book)
    if '--execute' in sys.argv:
        charts=[o.data['image/png'] for c in book.cells for o in c.get('outputs',[])
                if 'image/png' in o.get('data',{})]
        for name,data in zip(['calibration','wealth','paired'],charts[:3],strict=True):
            (root/'reports/integration'/f'{name}.png').write_bytes(base64.b64decode(data))
        (root/'reports/adequacy/history.png').write_bytes(base64.b64decode(charts[-1]))
    nb.write(book,target)
    print(target,len(book.cells),'cells')

