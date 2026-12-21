"""Create a local hand-in archive without raw prices, legacy notebooks or holdout results."""
import json
from pathlib import Path
import zipfile
import re

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/submission'
OUT.mkdir(parents=True,exist_ok=True)
TARGET=OUT/'equity_strategy_development.zip'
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
start="""# Systematic equity strategy · development study

Read [REPORT.md](REPORT.md) and open [the executed notebook](systematic_equity_strategy.ipynb).
Unzip the entire folder before running. All figures and tables are saved in the notebook.
To replay, install requirements-integration.txt under Python 3.12, start Jupyter in this
directory and run all cells with RETRAIN false. No raw prices or assignment-window
results are needed. Refit instructions in [INTEGRATION.md](INTEGRATION.md) refer to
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

