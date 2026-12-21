"""Monitor an existing split stage-2 run, then resume without duplicate writers.

Use only when all four stage-2 workers have already been launched. For a clean
start run audit_pipeline.py directly. No partial score set can pass the barrier.
"""
from pathlib import Path
import sys
import time
import os
from audit_pipeline import ROOT,run,LOG

def wait_for_fits(folder):
    required=[folder/name/case/str(seed)/f'{i}.npz'
              for name in ('Hybrid','Cross','GAT') for case in ('ic','z')
              for seed in (42,123,2024) for i in range(0,104,4)]
    prev=-1
    while True:
        done=sum(p.is_file() for p in required)
        if done!=prev:
            print(time.ctime(),done,'of',len(required),flush=True)
            changed=time.monotonic()
            prev=done
        if done==len(required):return
        if time.monotonic()-changed>3600:raise TimeoutError('No new checkpoint for an hour')
        time.sleep(45)

if __name__=='__main__':
    wait_for_fits(ROOT/'outputs/adequacy'/sys.argv[1])
    for stage in range(2,6):
        run(stage,stage)

