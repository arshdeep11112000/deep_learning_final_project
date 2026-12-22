"""Create a local hand-in archive with the executed notebook and its evidence."""
import json
from pathlib import Path
import zipfile
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/submission'
OUT.mkdir(parents=True,exist_ok=True)
TARGET=OUT/'equity_strategy_audited.zip'
# Explicit folder and filename allowlist keeps unrelated historical artifacts out.
FILES=['systematic_equity_strategy.ipynb','REPORT.md','INTEGRATION.md','INTEGRATION_LOG.md',
       'RESEARCH_CHANGES.md','requirements-integration.txt','final_project_assignment.md',
       'scripts/audit_inputs.py','scripts/build_submission.py','scripts/package_submission.py',
       'tests/test_integration.py','tests/test_submission.py']
MODULES=['backtest','equity_speed','gnn_alpha','integrated_alpha','integrated_cadence',
         'integrated_data','integrated_eval','integrated_risk','integrated_run','matrix_layers',
         'models','portfolio','signals','transformer_alpha']
EVIDENCE=[
    'market.npz','risk.npz','predictions.npz','cadence.npz','input_audit.json',
    'calibration.png','wealth.png','paired.png','training.csv','risk_fits.csv',
    'risk_metrics.csv','risk_paired.csv','risk_weekly.csv','metrics.csv','weekly.csv',
    'effects.csv','contrasts.csv','ic.csv','weekly_ic.csv','sensitivity.csv','seeds.csv',
    'cadence_metrics.csv','cadence_effects.csv']
paths=FILES+[name+'.py' for name in MODULES]+['reports/integration/'+name for name in EVIDENCE]
paths+=['ADEQUACY.md','scripts/audit_pipeline.py','tests/test_adequacy.py']
paths+=['audit_'+n+'.py' for n in ('fits','learning','grid','attribution','smoothing','history','summary')]
paths+=['reports/adequacy/'+n for n in (
    'learning.png','learning.csv','stage2.csv','stage2_training.csv','stage2_ic.csv','stage2_weekly.csv','stage2.npz',
    'stage3.csv','stage3_training.csv','stage3_ic.csv','stage3.npz','smoothing.csv','smoothing_weekly.csv',
    'cross_effects.csv','cross_averaging.csv','cross_weekly.csv','history.csv','history.npz','history_years.csv',
    'history_weekly.csv','history.png',
    'long_control_weekly.csv','long_control.csv','long_costs.csv')]
paths.append('audit_long_control.py')
paths+=['reports/adequacy/'+n+'_'+s+'.csv' for n in ('MLP','Cross','Temporal','Hybrid','GCN','SelfGCN','GAT')
        for s in ('checks','curve')]
paths += ['FINAL_PROJECT_REPORT.md','GNN_IMPLEMENTATION.md','IMPLEMENTATION.md',
          'presentation/group_presentation.pdf','presentation/group_presentation.tex',
          'presentation/part_c_narrative.md','final_risk.py','pair_followup.py',
          'pair_constraints.py','pair_headroom.py']
for folder in ('report_assets','reports/gnn','reports/pair_followup','reports/holdout'):
    paths.extend(p.relative_to(ROOT).as_posix() for p in sorted((ROOT/folder).iterdir())
                 if p.is_file())
start="""# Systematic equity strategy

Read [REPORT.md](REPORT.md) and open [the executed notebook](systematic_equity_strategy.ipynb).
Unzip the entire folder before running. All figures and tables are saved in the notebook.
To replay, install requirements-integration.txt under Python 3.12, start Jupyter in this
directory and run all cells with RETRAIN false. The archive includes the cached
development and assignment-window results. Refit instructions in [INTEGRATION.md](INTEGRATION.md) refer to
the original repository's data files. Point EQUITY_DATA at the supplied course data.
The archive includes the integration tests only. The full repository includes the
team's legacy fixtures, notebooks, research notes and additional tests.
"""
tmp=TARGET.with_suffix('.part')
with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.writestr('README.md',start)
    for name in paths:z.write(ROOT/name,name)
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    report=z.read('REPORT.md').decode('utf8')
    for link in re.findall(r'\]\(([^)]+)\)',report):
        assert link in z.namelist(),link
    book=json.loads(z.read(FILES[0]))
    assert all(c.get('execution_count') for c in book['cells'] if c['cell_type']=='code')
    assert sum(s.endswith('.ipynb') for s in z.namelist())==1
tmp.replace(TARGET)
print(TARGET,TARGET.stat().st_size,'bytes')

