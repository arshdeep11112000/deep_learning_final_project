"""Rebuild to an earlier cutoff and check that the common history does not change."""
import sys
from pathlib import Path
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import integrated_data as data
import integrated_risk as risk
import integrated_run as run
from transformer_alpha import history_eligibility

def audit():
    full=data.panel()
    cutoff="2017-10-27"
    # Truncation applies before daily resampling and feature generation.
    with patch.dict(data.WINDOWS,development=(data.WINDOWS['development'][0],cutoff)):
        prefix=data.panel()
    n=len(prefix.returns)
    assert len(prefix.positions)==52
    np.testing.assert_array_equal(prefix.returns.columns,full.returns.columns)
    for field in ('x','eligible','returns','factors','prices'):
        # Prices contain the starting close before the first return.
        before=getattr(prefix,field)
        np.testing.assert_allclose(before,np.asarray(getattr(full,field))[:len(before)],atol=1e-10)
    # Last decision label necessarily needs another week, so it stays missing.
    assert np.isnan(prefix.y[-1]).all()
    np.testing.assert_allclose(prefix.y[:-1],full.y[:n-1],atol=1e-8)
    pos,sector,raw,lw=risk.prepare(full)
    early,teacher,fallback=risk.factor_teacher(prefix,np.arange(
        prefix.returns.index.searchsorted('2005-01-01'),prefix.positions[-1]+1))
    np.testing.assert_array_equal(early,pos[:len(early)])
    np.testing.assert_allclose(teacher,sector[:len(early)],atol=1e-10)
    mask=history_eligibility(full.eligible,12)[full.positions]
    m,c=run.load_risk()
    assert m['key']==full.key
    np.testing.assert_allclose(m['returns'],full.returns.iloc[full.positions+1])
    np.testing.assert_allclose(m['labels'],full.y[full.positions]/100)
    # Independent calculation of weekly aggregation from total-return daily increments.
    agg=(full.daily+1).resample('W-FRI').prod()-1
    np.testing.assert_allclose(agg.loc[full.dates],m['returns'],atol=1e-10)
    summary=dict(panel=full.key,cutoff=cutoff,common_weeks=n,common_teachers=len(early),
                 stocks=len(full.returns.columns),eligible_min=int(mask.sum(1).min()),
                 eligible_mean=float(mask.sum(1).mean()),eligible_max=int(mask.sum(1).max()),
                 teacher_weeks=len(pos),history_start=str(full.returns.index[pos[0]].date()),
                 sector_counts=pd.Series(full.returns.columns.map(full.sectors)).value_counts().to_dict(),
                 max_abs_weekly_return=float(abs(m['returns']).max()),
                 missing_holding_returns=int(np.isnan(m['returns']).sum()))
    result=json.dumps(summary,indent=2)
    print(result)
    (run.DEST/'input_audit.json').write_text(result+'\n',encoding='utf8')

if __name__=='__main__':
    with threadpool_limits(1):audit()

