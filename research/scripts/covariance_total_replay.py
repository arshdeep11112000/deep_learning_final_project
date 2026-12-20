"""Verify total-return labels, then run all matched development comparisons."""
import sys
from covariance_alpha_verify import run as check
from covariance_trial_trade import run as trade,threadpool_limits,log
from covariance_trial_statistics import run as statistics
from covariance_review import run as overlap

if __name__=='__main__':
    assert sys.argv[1:]==['--matched']
    with threadpool_limits(1):
        check()
        log('forward labels verified')
        for stage in ['baseline','residual','old','factor']:
            trade(stage)
        statistics()
        overlap()
        log('matched trading complete')
        from covariance_rotation_report import trade as rotation
        with threadpool_limits(1):
            rotation()
        log('rotation trading complete')
