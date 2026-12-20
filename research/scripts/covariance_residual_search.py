"""Run one full residual search in isolation. Selection ends in 2012."""
from covariance_trial_residual import Residual, threadpool_limits, sys, tune
from covariance_boundary import check
from covariance_expand import expand

if __name__=='__main__':
    mode=sys.argv[2]
    assert mode in ('linear','ae','vae')
    with threadpool_limits(1):
        task=Residual()
        assert not (task.folder/'INVALID.md').exists()
        if not (task.folder/f'{mode}_expansion.json').exists():
            tune(task,[mode])
            check(task,mode)
            if mode!='linear':
                expand(task,mode)
