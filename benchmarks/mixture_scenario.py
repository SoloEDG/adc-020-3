#!/usr/bin/env python3
"""Acceptance benchmark for the feature-dependent mixture model.

Fixed workload from the task specification: seed 22, 800 subjects, 8
enrollment features, 16 time periods.  Five rounds of the same training
update (full solve to convergence) plus all susceptibility diagnostics and
future-window joint predictions are timed for:

  * the real multi-process column-partitioned implementation
    (survival.distributed.DistributedMixtureTrainer);
  * the same-semantics high-precision centralized Newton reference
    (survival.mixture.fit_mixture, analytic Hessian).

All probability outputs are compared against the reference at 1e-8.  The
script also runs the two-population check (same cause-risk process, different
susceptibility proportions) and the owner-failure atomicity self-check
(separate test module tests/test_distributed_mixture.py covers it in detail).

Usage:
  python3 benchmarks/mixture_scenario.py [--rounds 5] [--owners 2]
                                         [--causes 2] [--assert-perf]
"""

import sys
import os
import json
import argparse
import platform

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survival.scenario import run_acceptance  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, default=22)
    p.add_argument('--subjects', type=int, default=800)
    p.add_argument('--features', type=int, default=8)
    p.add_argument('--bins', type=int, default=16)
    p.add_argument('--causes', type=int, default=2)
    p.add_argument('--owners', type=int, default=2)
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--tol', type=float, default=1e-8)
    p.add_argument('--no-two-pop', action='store_true')
    p.add_argument('--assert-perf', action='store_true',
                   help='exit nonzero if the distributed median round time '
                        'exceeds the centralized reference (peak metrics are '
                        'reported for the harness like-for-like comparison)')
    p.add_argument('--quiet', action='store_true')
    args = p.parse_args()

    report = run_acceptance(
        seed=args.seed, n=args.subjects, p=args.features, bins=args.bins,
        causes=args.causes, owners=args.owners, rounds=args.rounds,
        tol=args.tol, two_pop=not args.no_two_pop, assert_perf=args.assert_perf,
        verbose=not args.quiet)
    report['environment'] = dict(python=sys.version, platform=platform.platform(),
                                 executable=sys.executable)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    if not report['ok']:
        print('BENCHMARK FAILED: ' + json.dumps(report['gates'], ensure_ascii=False),
              file=sys.stderr)
        raise SystemExit(1)
    print('BENCHMARK PASS')


if __name__ == '__main__':
    main()
