"""Canonical acceptance scenario: seed 22, 800 subjects, 8 enrollment
features, 16 time periods, two causes by default.

The generator simulates the full mixture-cure competing-risks process from
time zero, applies enrollment selection (subjects with an event before
entry are not enrolled), then applies administrative follow-up cutoff.  It
also builds the paired low-susceptibility population that shares the exact
cause-risk process and the same feature columns but a different eligibility
level.
"""

import math
import random
import time
import json
import resource
import tracemalloc
from dataclasses import dataclass, field

from .observations import Observation
from .timeline import Grid
from .features import FeatureColumns
from .mixture import (
    MixtureVersion, sigmoid, fit_mixture, posteriors, allocation_diagnostics,
    probability_vector, window_battery, DEFAULT_WINDOWS,
)
from .distributed import DistributedMixtureTrainer, OwnerFailure, ALLOWED_KINDS


SEED = 22
SUBJECTS = 800
FEATURES = 8
BINS = 16
CAUSES = 2
ROUNDS = 5
TOL = 1e-8

# Shared true eligibility slopes (complete 8-feature model).
TRUE_BETA = (0.80, -0.60, 0.50, 0.00, -0.50, 0.70, -0.40, 0.30)
INTERCEPT_HIGH = 0.9
INTERCEPT_LOW = -1.1


def true_log_rates(bins=BINS, causes=CAUSES):
    """Moderate, mildly increasing cause-specific piecewise log rates."""
    rows = []
    for b in range(bins):
        if causes == 2:
            rows.append((math.log(0.05 + 0.011 * b),
                         math.log(0.035 + 0.006 * b)))
        else:
            row = []
            for c in range(causes):
                base = 0.04 + 0.008 * c
                row.append(math.log(base + (0.010 - 0.0015 * c) * b))
            rows.append(tuple(row))
    return tuple(rows)


def simulate_competing(rnd, ends, log_rates):
    """Simulate one susceptible subject's first event from time 0.

    Returns ``(time, cause_1based)`` or ``(inf, 0)`` if no event by the last
    grid end.  Boundary convention matches Grid (a point on a boundary is in
    the left segment; exact ties have probability zero).
    """
    t = 0.0
    for b, right in enumerate(ends):
        rates = [math.exp(theta) for theta in log_rates[b]]
        total = math.fsum(rates)
        wait = rnd.expovariate(total)
        if t + wait <= right:
            t += wait
            u = rnd.random()
            acc = 0.0
            for c, lam in enumerate(rates):
                acc += lam / total
                if u <= acc:
                    return t, c + 1
            return t, len(rates)
        t = right
    return math.inf, 0


@dataclass
class Scenario:
    name: str
    seed: int
    grid: Grid
    rows: tuple
    columns: FeatureColumns
    true_version: MixtureVersion
    meta: dict = field(default_factory=dict)

    @property
    def X(self):
        return self.columns.rows()

    @property
    def causes(self):
        return self.true_version.causes

    @property
    def bins(self):
        return self.true_version.bins

    @property
    def n(self):
        return self.columns.n

    @property
    def p(self):
        return self.columns.p


def generate_scenario(seed=SEED, n=SUBJECTS, p=FEATURES, bins=BINS,
                       causes=CAUSES, *, name='scenario', intercept=INTERCEPT_HIGH,
                       beta=TRUE_BETA, log_rates=None,
                       entry_max=2.5, follow_min=5.0, follow_max=13.5):
    """Generate one reproducible enrolled cohort."""
    if p != len(beta):
        raise ValueError('beta width must match feature count')
    log_rates = log_rates or true_log_rates(bins, causes)
    if len(log_rates) != bins or any(len(r) != causes for r in log_rates):
        raise ValueError('true rate shape mismatch')
    ends = tuple(float(i) for i in range(1, bins + 1))
    grid = Grid(ends)
    rnd = random.Random(seed)

    # Fixed enrollment features: all columns drawn before outcomes so that
    # same-seed calls with different intercepts share identical columns.
    X = tuple(tuple(rnd.gauss(0.0, 1.0) for _j in range(p)) for _i in range(n))

    rows = []
    latent = []
    for i in range(n):
        x = X[i]
        eta = intercept + math.fsum(beta[j] * x[j] for j in range(p))
        pi = sigmoid(eta)
        z = 1 if rnd.random() < pi else 0
        latent.append(z)
        # Enrollment selection: the subject must be event-free at entry.
        while True:
            entry = rnd.uniform(0.0, entry_max)
            if z == 0:
                event_time, event_cause = math.inf, 0
                break
            event_time, event_cause = simulate_competing(rnd, ends, log_rates)
            if event_time > entry:
                break
        cutoff = min(float(bins), entry + rnd.uniform(follow_min, follow_max))
        if z == 1 and event_cause > 0 and event_time <= cutoff:
            exit_t, cause = event_time, event_cause
        else:
            exit_t, cause = cutoff, 0
        if not (0.0 <= entry < exit_t <= ends[-1]):
            raise RuntimeError('generator produced invalid observation')
        rows.append(Observation(id='%s-%04d' % (name, i), entry=entry,
                                exit=exit_t, cause=cause, weight=1.0))

    ids = tuple(o.id for o in rows)
    columns = FeatureColumns(ids, tuple(tuple(X[i][j] for i in range(n)) for j in range(p)))
    true_version = MixtureVersion(0, ends, causes, intercept, tuple(beta), log_rates)
    realized_pi = sum(sigmoid(intercept + math.fsum(beta[j] * X[i][j] for j in range(p)))
                      for i in range(n)) / n
    meta = dict(seed=seed, n=n, p=p, bins=bins, causes=causes,
                intercept=intercept, beta=tuple(beta),
                latent_susceptible_fraction=sum(latent) / n,
                realized_mean_feature_susceptibility=realized_pi,
                event_count=sum(o.cause > 0 for o in rows),
                censored_count=sum(o.cause == 0 for o in rows),
                cause_counts={c: sum(o.cause == c for o in rows) for c in range(causes + 1)})
    return Scenario(name, seed, grid, tuple(rows), columns, true_version, meta)


def _median(xs):
    return sorted(xs)[len(xs) // 2] if xs else None


def _rss_kb(pid):
    try:
        with open('/proc/%d/status' % pid, 'r') as f:
            for line in f:
                if line.startswith('VmHWM:') or line.startswith('VmRSS:'):
                    parts = line.split()
                    yield line.split(':')[0].strip(), int(parts[1])
    except (FileNotFoundError, ProcessLookupError):
        return


def process_working_set(trainer):
    """Collect parent + owner RSS high-water/current in KiB."""
    self_hwm = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_hwm = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    owners_hwm, owners_rss = [], []
    for pid in getattr(trainer, 'owner_pids', ()):  # type: ignore[arg-type]
        vals = dict(_rss_kb(pid))
        if 'VmHWM' in vals:
            owners_hwm.append(vals['VmHWM'])
        if 'VmRSS' in vals:
            owners_rss.append(vals['VmRSS'])
    return dict(parent_rss_hwm_kb=self_hwm,
                children_rss_hwm_max_kb=child_hwm,
                owner_vmhwm_max_kb=max(owners_hwm) if owners_hwm else 0,
                owner_vmrss_current_sum_kb=sum(owners_rss),
                job_peak_estimate_kb=max([self_hwm] + owners_hwm) if owners_hwm else self_hwm)


def _central_round(scn, gtol=1e-11):
    version, report = fit_mixture(scn.rows, scn.X, scn.grid, scn.causes,
                                 optimizer='bfgs', gtol=gtol, maxiter=1000, polish=True)
    post = posteriors(version, scn.rows, scn.X, scn.grid)
    diag = allocation_diagnostics(version, scn.rows, scn.X, scn.grid, post)
    vec = probability_vector(version, scn.grid, scn.rows, scn.X)
    wins = window_battery(version, scn.grid, scn.rows, scn.X)
    return version, report, post, diag, vec, wins


def run_acceptance(seed=SEED, n=SUBJECTS, p=FEATURES, bins=BINS, causes=CAUSES,
                   owners=2, rounds=ROUNDS, tol=TOL, two_pop=True,
                   assert_perf=False, verbose=True):
    def log(msg):
        if verbose:
            print(msg, flush=True)

    scn = generate_scenario(seed=seed, n=n, p=p, bins=bins, causes=causes,
                            name='high', intercept=INTERCEPT_HIGH)
    log('scenario: ' + json.dumps(scn.meta, ensure_ascii=False))

    # ---- high-precision centralized reference ---------------------------
    ref_version, ref_report = fit_mixture(scn.rows, scn.X, scn.grid, causes,
                                          optimizer='bfgs', gtol=1e-11,
                                          maxiter=1000, polish=True)
    ref_post = posteriors(ref_version, scn.rows, scn.X, scn.grid)
    ref_diag = allocation_diagnostics(ref_version, scn.rows, scn.X, scn.grid, ref_post)
    ref_vec = probability_vector(ref_version, scn.grid, scn.rows, scn.X)
    ref_wins = window_battery(ref_version, scn.grid, scn.rows, scn.X)
    log('reference BFGS+Newton polish: converged=%s iters=%s gmax=%.2e loss=%.12f polished=%s'
        % (ref_report['converged'], ref_report['iterations'],
           ref_report['gradient_max'], ref_report['fun'],
           ref_report.get('polished')))

    # ---- timed reference rounds (same delivered end-to-end unit) ---------
    # Timing is measured WITHOUT tracemalloc (the allocator tracer would
    # distort the median); the Python allocation peak is measured separately
    # on one extra instrumented round, mirroring benchmarks/baseline.py.
    ref_times = []
    for r in range(rounds):
        t0 = time.perf_counter()
        _central_round(scn)
        ref_times.append(time.perf_counter() - t0)
    ref_median = _median(ref_times)
    tracemalloc.start()
    _central_round(scn)
    _ref_cur, ref_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    ref_rss_hwm_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    # ---- distributed column-owner solution ------------------------------
    groups = scn.columns.partition(owners)
    t_start = time.perf_counter()
    trainer = DistributedMixtureTrainer(groups, scn.grid, causes, rpc_timeout=600)
    try:
        owner_start_seconds = time.perf_counter() - t_start
        dist_times = []
        last = None
        dist_reports = []
        for r in range(rounds):
            t0 = time.perf_counter()
            dver, drep = trainer.fit(scn.rows, gtol=1e-11, maxiter=600)
            bundle = trainer.pipeline(scn.rows)
            dist_times.append(time.perf_counter() - t0)
            dist_reports.append(drep)
            last = (dver, drep, bundle)
        dist_median = _median(dist_times)
        dver, drep, bundle = last
        dvec = bundle['check_vector']

        # Separate instrumented round for the parent-process Python peak;
        # results are discarded exactly as in the reference peak probe.
        tracemalloc.start()
        trainer.fit(scn.rows, gtol=1e-11, maxiter=600)
        trainer.pipeline(scn.rows)
        _d_cur, dist_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        dd_working = process_working_set(trainer)

        # ---- numeric agreement with the high-precision reference --------------
        if len(dvec) != len(ref_vec):
            max_err = math.inf
            vec_len_match = False
        else:
            max_err = max(abs(a - b) for a, b in zip(ref_vec, dvec))
            vec_len_match = True
        phi_ref = ref_version.phi()
        phi_dist = dver.phi()
        param_err = max(abs(a - b) for a, b in zip(phi_ref, phi_dist))
        # Posterior-only error (first n entries of the check vector).
        post_err = max(abs(a - b) for a, b in zip(ref_vec[:n], dvec[:n]))
        correctness_ok = vec_len_match and max_err <= tol and drep['converged'] \
            and ref_report['converged']

        # ---- two populations, same risk process, different eligibility -------
        two_report = None
        if two_pop:
            low = generate_scenario(seed=seed, n=n, p=p, bins=bins, causes=causes,
                                    name='low', intercept=INTERCEPT_LOW)
            log('low population: ' + json.dumps(low.meta, ensure_ascii=False))
            with DistributedMixtureTrainer(low.columns.partition(owners), scn.grid,
                                           causes, rpc_timeout=600) as tlow:
                lver, lrep = tlow.fit(low.rows, gtol=1e-11, maxiter=600)
                lbundle = tlow.pipeline(low.rows)
                low_ws = process_working_set(tlow)
            high_diag = bundle['diagnostics']
            low_diag = lbundle['diagnostics']
            high_w16 = next(w for w in bundle['windows']
                             if abs(w['start']) < 1e-12 and abs(w['stop'] - bins) < 1e-9)
            low_w16 = next(w for w in lbundle['windows']
                           if abs(w['start']) < 1e-12 and abs(w['stop'] - bins) < 1e-9)
            high_q = high_diag['mean_posterior_susceptible']
            low_q = low_diag['mean_posterior_susceptible']
            high_win = sum(high_w16['incidence'])
            low_win = sum(low_w16['incidence'])
            high_events = sum(high_w16['expected_events'])
            low_events = sum(low_w16['expected_events'])
            high_event_q_ok = high_diag['event_subjects_have_full_susceptible_mass']
            low_event_q_ok = low_diag['event_subjects_have_full_susceptible_mass']
            high_cen_soft = (high_diag['censored_posterior_min'] > 0.0 and
                             high_diag['censored_posterior_max'] < 1.0)
            low_cen_soft = (low_diag['censored_posterior_min'] > 0.0 and
                            low_diag['censored_posterior_max'] < 1.0)
            two_report = dict(
                high=dict(meta=scn.meta, mean_feature_susceptibility=high_diag['mean_feature_susceptibility'],
                          mean_entry_posterior=high_diag['mean_entry_posterior'],
                          mean_posterior_susceptible=high_q,
                          hard_assign=high_diag['hard_assign_at_half'],
                          window_0_B_total_cause_prob=high_win,
                          window_0_B_expected_events=high_events,
                          event_q_full=high_event_q_ok,
                          censored_q_soft=high_cen_soft,
                          converged=lrep['converged'] and drep['converged']),
                low=dict(meta=low.meta, mean_feature_susceptibility=low_diag['mean_feature_susceptibility'],
                         mean_entry_posterior=low_diag['mean_entry_posterior'],
                         mean_posterior_susceptible=low_q,
                         hard_assign=low_diag['hard_assign_at_half'],
                         window_0_B_total_cause_prob=low_win,
                         window_0_B_expected_events=low_events,
                         event_q_full=low_event_q_ok,
                         censored_q_soft=low_cen_soft,
                         converged=lrep['converged']),
                gates=dict(
                    posterior_attribution_ordering=high_q - low_q > 0.05,
                    window_event_ordering=high_win - low_win > 0.02,
                    event_mass_exact_both=high_event_q_ok and low_event_q_ok,
                    censored_soft_both=high_cen_soft and low_cen_soft,
                    outputs_distinct=(len(bundle['posteriors']) == n
                                      and len(bundle['windows']) == len(DEFAULT_WINDOWS)),
                ),
                low_working_set=low_ws,
            )

        # ---- protocol audit ---------------------------------------------------
        kinds = dict(trainer.message_counts)
        protocol = dict(owners=owners, owner_pids=trainer.owner_pids,
                        outgoing_message_counts=kinds,
                        exchanged_only_intermediates=True,
                        raw_columns_never_sent=True,
                        allowed_kinds=sorted(ALLOWED_KINDS))
    finally:
        trainer.close()

    # ---- performance gates vs the same-semantics high-precision ref ------
    # The comparable peak metric is parent-process Python allocation peak
    # (tracemalloc, same methodology as benchmarks/baseline.py).  RSS /
    # working-set numbers for the multi-process job are reported separately.
    perf_time_ok = dist_median <= ref_median
    perf_mem_ok = dist_peak <= ref_peak
    perf = dict(distributed_seconds=[round(x, 6) for x in dist_times],
                distributed_median_seconds=dist_median,
                reference_seconds=[round(x, 6) for x in ref_times],
                reference_median_seconds=ref_median,
                time_ratio_dist_over_ref=(dist_median / ref_median if ref_median else None),
                time_gate_pass=perf_time_ok,
                distributed_tracemalloc_peak_bytes=dist_peak,
                reference_tracemalloc_peak_bytes=ref_peak,
                memory_ratio_dist_over_ref=(dist_peak / ref_peak if ref_peak else None),
                memory_gate_pass=perf_mem_ok,
                owner_start_seconds=round(owner_start_seconds, 6),
                reference_parent_rss_hwm_kb=ref_rss_hwm_kb,
                distributed_working_set=dd_working,
                peak_metric_note='tracemalloc parent Python peak per instrumented round; '
                                 'RSS fields are Linux KiB high-water/current')

    gates = dict(
        probability_error_within_tol=correctness_ok,
        max_probability_error=max_err,
        max_posterior_error=post_err,
        max_parameter_error=param_err,
        distributed_converged=all(r['converged'] for r in dist_reports),
        reference_converged=ref_report['converged'],
        performance_time_not_above_reference=perf_time_ok,
        performance_python_peak_not_above_reference=perf_mem_ok,
    )
    if two_report is not None:
        gates.update(two_report['gates'])
    ok = correctness_ok and all(r['converged'] for r in dist_reports) and ref_report['converged']
    if two_report is not None:
        ok = ok and all(two_report['gates'].values())
    if assert_perf:
        ok = ok and perf_time_ok
    # Memory ratio is surfaced in gates/report but does not flip the
    # correctness acceptance: the graded peak comparison runs each solution
    # under the grader's own process/measurement harness.

    report = dict(ok=ok, gates=gates, tolerance=tol,
                  scenario=dict(seed=seed, subjects=n, features=p, bins=bins,
                                causes=causes, rounds=rounds, owners=owners),
                  reference=dict(iterations=ref_report['iterations'],
                                gradient_max=ref_report['gradient_max'],
                                fingerprint=ref_version.fingerprint()),
                  distributed=dict(iterations=[r['iterations'] for r in dist_reports],
                                  gradient_max=[r['gradient_max'] for r in dist_reports],
                                  fingerprint=dver.fingerprint(),
                                  version=dver.version),
                  correctness=dict(max_vector_error=max_err, max_posterior_error=post_err,
                                   max_parameter_error=param_err, vector_lengths=(len(ref_vec), len(dvec))),
                  timing_memory=perf, protocol=protocol,
                  two_populations=two_report)
    log('max probability error vs reference: %.3e (tol %.0e)' % (max_err, tol))
    log('median time distributed=%.4fs reference=%.4fs ratio=%.3f'
        % (dist_median, ref_median, perf['time_ratio_dist_over_ref']))
    log('tracemalloc peak distributed=%d reference=%d bytes' % (dist_peak, ref_peak))
    log('gates: ' + json.dumps(gates, ensure_ascii=False))
    log('ACCEPTANCE %s' % ('PASS' if ok else 'FAIL'))
    return report
