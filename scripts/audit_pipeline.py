"""Run the supplementary analysis in order. All expensive fits are resumable."""
import os
import sys
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0,str(ROOT))
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
LOG=ROOT/'outputs/adequacy/log'
LOG.mkdir(exist_ok=True,parents=True)

def job(command):
    path=LOG/(command.replace(' ','_')+'.log')
    with path.open('w') as f:
        subprocess.run([sys.executable,'-u',*command.split()],stdout=f,stderr=subprocess.STDOUT,check=True)

def parallel(commands):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(job,commands))

def run(start=1,stop=5):
    import audit_summary as report
    import audit_grid as grid
    import audit_smoothing
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        for stage in range(start,stop+1):
            begin=time.monotonic()
            print('Starting',stage,time.ctime(),flush=True)
            if stage==1:
                parallel(['audit_learning.py MLP Cross GAT GCN SelfGCN',
                          'audit_learning.py Temporal','audit_learning.py Hybrid'])
                report.learning()
            if stage in (2,3):
                cmds=['audit_grid.py Hybrid z','audit_grid.py Hybrid ic','audit_grid.py Cross z ic',
                      'audit_grid.py GAT z ic'] if stage==2 else [
                          'audit_grid.py '+name+' '+' '.join(list(grid.VARIANTS)[2:]) for name in grid.ANCHORS]
                parallel(cmds)
                job('audit_grid.py pack '+str(stage))
                tab=report.grid(stage)
                assert tab.ic.notna().all() and len(tab)==(9 if stage==2 else 21)
            if stage==4:
                tab=audit_smoothing.evaluate()
                assert tab.gain.notna().all()
            if stage==5:
                parallel(['audit_history.py '+str(i)+' 4' for i in range(4)])
                job('audit_history.py pack')
                tab=report.history()
                assert len(tab)==18 and tab.gain.notna().all()
            print('Complete',stage,round(time.monotonic()-begin,1),'seconds',flush=True)

if __name__=='__main__':
    run(*map(int,sys.argv[1:]))

