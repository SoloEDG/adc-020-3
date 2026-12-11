"""Feature-dependent susceptibility mixture (cure) competing-risks model.

The legacy :mod:`survival.objective` process assigns every subject to the same
piecewise-exponential multi-cause process.  This module adds the business
allowed non-susceptible mass:

* fixed enrollment features ``x_i`` determine susceptibility through a
  logistic eligibility model  ``pi_i = sigmoid(a + beta . x_i)``;
* susceptible subjects use the same per-bin/per-cause log-hazard process
  ``lambda_bc = exp(theta_bc)`` (16 bins in the acceptance scenario);
* non-susceptible subjects never produce a target event;
* every enrollment is conditioned on being event-free at entry ``e_i``, so
  the pre-enrollment survival selection changes the latent-class mix.

The training likelihood is the left-truncated conditional likelihood given
``T > e_i``.  Let ``L_b(u)`` be the length of ``[0, u]`` inside bin ``b``
(the project convention puts a point exactly on a boundary in the left
segment), ``Lambda_b = sum_c lambda_bc`` and ``H(u) = sum_b L_b(u) Lambda_b``.
For subject i with exit ``t_i``::

    r_i  = exp(-H(e_i))                         susceptible survival to entry
    s_i  = exp(-H(t_i))                         susceptible survival to exit
    qE_i = pi_i r_i / (1-pi_i + pi_i r_i)       posterior susceptible given T>e
    q_i  = 1                          for an observed cause event (forced)
         = pi_i s_i / (1-pi_i + pi_i s_i)      for right censoring at t_i

Scores of the weighted-average negative log-likelihood are::

    d nll_i / d eta_i        = qE_i - q_i
    d nll_i / d theta_bc     = lambda_bc (q_i L_b(t_i) - qE_i L_b(e_i))
                               - 1[event i is (b, c)]

The feature/intercept scores multiply the first expression by ``x_ij`` / 1.
With ``pi = 1`` everywhere the formulas reduce exactly to the legacy
all-susceptible objective (``qE = q = 1`` and ``L(t)-L(e) = exposure``).

Only standard library is used.
"""

import math
import json
import hashlib
import os
import tempfile
from bisect import bisect_left
from dataclasses import dataclass

from .timeline import Grid
from .observations import Observation
from .optim import bfgs_minimize, newton_minimize


# ---------------------------------------------------------------------------
# stable scalar helpers
# ---------------------------------------------------------------------------

def sigmoid(z):
    """Numerically stable logistic."""
    if z >= 0.0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def log_sigmoid(z):
    """log sigma(z), stable for large |z|."""
    if z >= 0.0:
        return -math.log1p(math.exp(-z))
    return z - math.log1p(math.exp(z))


def log_one_minus_sigmoid(z):
    """log(1 - sigma(z)) = -softplus(z)."""
    if z >= 0.0:
        return -z - math.log1p(math.exp(-z))
    return -math.log1p(math.exp(z))


def logaddexp(a, b):
    """Stable log(exp(a) + exp(b))."""
    if a == math.inf:
        return b
    if b == math.inf:
        return a
    m = a if a >= b else b
    d = a - b if a >= b else b - a
    return m + math.log1p(math.exp(-d))


def safe_exp(x):
    # The fitted domain is small; the clamp only protects line-search trials
    # from overflow so the backtracking logic can reject them cleanly.
    if x >= 700.0:
        return math.exp(700.0)
    if x <= -745.0:
        return 0.0
    return math.exp(x)


def cumulative_exposures(ends, u):
    """Bin lengths of the interval ``[0, u]`` under the (left, right] rule."""
    if u < 0.0:
        raise ValueError('negative time')
    out = []
    left = 0.0
    for right in ends:
        out.append(max(0.0, min(u, right) - max(0.0, left)))
        left = right
    return tuple(out)


# ---------------------------------------------------------------------------
# immutable model version: susceptibility and cause risk share one object
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MixtureVersion:
    """One complete, atomically published model.

    ``intercept`` + ``slopes`` define the feature-dependent susceptibility
    probability; ``log_rates`` (J bins x K causes) defines the susceptible
    multi-cause process.  Both prediction paths must receive the same
    ``MixtureVersion`` instance/fingerprint.
    """

    version: int
    grid_ends: tuple
    causes: int
    intercept: float
    slopes: tuple
    log_rates: tuple

    def __post_init__(self):
        ends = tuple(float(t) for t in self.grid_ends)
        slopes = tuple(float(v) for v in self.slopes)
        rates = tuple(tuple(float(v) for v in row) for row in self.log_rates)
        object.__setattr__(self, 'grid_ends', ends)
        object.__setattr__(self, 'slopes', slopes)
        object.__setattr__(self, 'log_rates', rates)
        if type(self.version) is not int or self.version < 0:
            raise ValueError('version must be a non-negative int')
        if self.causes < 1 or type(self.causes) is not int:
            raise ValueError('causes must be a positive int')
        if not ends or any(not math.isfinite(t) or t <= 0 for t in ends) or \
                any(a >= b for a, b in zip(ends, ends[1:])):
            raise ValueError('strict positive finite grid required')
        if not slopes or any(not math.isfinite(v) for v in slopes):
            raise ValueError('slopes must be finite and non-empty')
        j = len(ends)
        if len(rates) != j or any(len(row) != self.causes for row in rates):
            raise ValueError('log_rates shape must be (bins, causes)')
        if not math.isfinite(self.intercept) or any(not math.isfinite(v) for row in rates for v in row):
            raise ValueError('model parameters must be finite')

    @property
    def features(self):
        return len(self.slopes)

    @property
    def bins(self):
        return len(self.grid_ends)

    def fingerprint(self):
        canonical = json.dumps(
            [self.grid_ends, self.intercept, self.slopes, self.log_rates],
            separators=(',', ':'), allow_nan=False).encode()
        return hashlib.sha256(canonical).hexdigest()

    def eta(self, x):
        if len(x) != len(self.slopes):
            raise ValueError('feature width mismatch')
        return self.intercept + math.fsum(b * float(v) for b, v in zip(self.slopes, x))

    def susceptibility(self, x):
        """P(susceptible | complete enrollment features x)."""
        return sigmoid(self.eta(x))

    def rate_table(self):
        return tuple(tuple(safe_exp(v) for v in row) for row in self.log_rates)

    def theta_flat(self):
        return tuple(v for row in self.log_rates for v in row)

    def phi(self):
        """Flat optimizer layout: [intercept, slopes..., theta row-major]."""
        return (self.intercept,) + self.slopes + self.theta_flat()

    @classmethod
    def from_phi(cls, version, grid, causes, p, phi):
        a = float(phi[0])
        beta = tuple(float(v) for v in phi[1:1 + p])
        theta = phi[1 + p:]
        j = len(grid.ends)
        if len(theta) != j * causes:
            raise ValueError('phi shape mismatch')
        log_rates = tuple(tuple(float(theta[b * causes + c]) for c in range(causes))
                          for b in range(j))
        return cls(version, grid.ends, causes, a, beta, log_rates)


@dataclass(frozen=True)
class Subject:
    """Per-subject static timeline compilation (features optional)."""
    id: str
    weight: float
    x: tuple
    le: tuple          # cumulative exposure [0, entry] per bin
    lt: tuple          # cumulative exposure [0, exit] per bin
    segment: tuple     # exposure [entry, exit] per bin
    event_bin: int     # bin of the event exit, -1 for censored
    event_cause: int   # zero-based cause index, -1 for censored


def static_subjects(rows, grid):
    """Compile timeline terms for observations; no feature columns needed."""
    ends = grid.ends
    out = []
    for o in rows:
        if not isinstance(o, Observation):
            raise ValueError('Observation required')
        le = cumulative_exposures(ends, o.entry)
        lt = cumulative_exposures(ends, o.exit)
        seg = tuple(lt[b] - le[b] for b in range(len(ends)))
        eb = bisect_left(ends, o.exit) if o.cause > 0 else -1
        ec = o.cause - 1 if o.cause > 0 else -1
        out.append(Subject(o.id, float(o.weight), (), le, lt, seg, eb, ec))
    ids = [s.id for s in out]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate subject ids')
    return tuple(out)


def build_subjects(rows, features, grid):
    """Align rows with feature rows (same order) and compile everything."""
    if len(features) != len(rows):
        raise ValueError('features/rows length mismatch')
    base = static_subjects(rows, grid)
    p = None
    out = []
    for s, x in zip(base, features):
        x = tuple(float(v) for v in x)
        if p is None:
            p = len(x)
            if p == 0:
                raise ValueError('at least one feature required')
        elif len(x) != p:
            raise ValueError('feature width mismatch')
        out.append(Subject(s.id, s.weight, x, s.le, s.lt, s.segment,
                           s.event_bin, s.event_cause))
    return tuple(out)


def weight_mass(subjects):
    return math.fsum(s.weight for s in subjects)


def initial_phi(subjects, p, j, k):
    """Warm start: rates from segment exposure MLE with smoothing, zero
    slopes and intercept zero (pi = 1/2)."""
    ev = [[0.0] * k for _ in range(j)]
    ex = [0.0] * j
    for s in subjects:
        for b in range(j):
            ex[b] += s.weight * s.segment[b]
        if s.event_cause >= 0:
            ev[s.event_bin][s.event_cause] += s.weight
    theta = []
    for b in range(j):
        for c in range(k):
            rate = (ev[b][c] + 0.5) / (ex[b] + 1.0)
            rate = min(5.0, max(1e-4, rate))
            theta.append(math.log(rate))
    return [0.0] + [0.0] * p + theta


# ---------------------------------------------------------------------------
# likelihood / scores / Hessian
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Eval:
    loss: float
    grad: tuple
    hessian: object
    eta: tuple
    q_entry: tuple
    q_exit: tuple
    score_eta: tuple   # qE - q per subject (unweighted)


def _subject_terms(s, lam, lam_total, theta, eta_i):
    """All per-subject scalar quantities shared by gradient/Hessian paths."""
    j = len(lam)
    h_entry = math.fsum(s.le[b] * lam_total[b] for b in range(j))
    h_exit = math.fsum(s.lt[b] * lam_total[b] for b in range(j))
    qe = sigmoid(eta_i - h_entry)
    if s.event_cause >= 0:
        q = 1.0
    else:
        q = sigmoid(eta_i - h_exit)
    log_pi = log_sigmoid(eta_i)
    log_1mpi = log_one_minus_sigmoid(eta_i)
    log_d = logaddexp(log_1mpi, log_pi - h_entry)
    if s.event_cause >= 0:
        bc = s.event_bin * len(lam[0]) + s.event_cause
        nll = -log_pi - theta[bc] + h_exit + log_d
    else:
        log_q = logaddexp(log_1mpi, log_pi - h_exit)
        nll = log_d - log_q
    score = qe - q
    return nll, score, qe, q, h_entry, h_exit


def evaluate(subjects, phi, p, j, k, *, hessian=False):
    """Weighted-average negative log-likelihood, analytic gradient and
    optional dense Hessian in the flat ``[a, beta, theta]`` layout."""
    wmass = weight_mass(subjects)
    if wmass <= 0:
        raise ValueError('empty weighted cohort')
    a = float(phi[0])
    beta = tuple(float(v) for v in phi[1:1 + p])
    theta = tuple(float(v) for v in phi[1 + p:])
    if len(theta) != j * k:
        raise ValueError('parameter shape mismatch')
    lam = [[safe_exp(theta[b * k + c]) for c in range(k)] for b in range(j)]
    lam_total = [math.fsum(row) for row in lam]
    qs_e = []
    qs_q = []
    etas = []
    scores = []
    loss_sum = 0.0
    P = 1 + p + j * k
    g = [0.0] * P
    H = [[0.0] * P for _ in range(P)] if hessian else None

    for idx, s in enumerate(subjects):
        eta_i = a + math.fsum(beta[xc] * s.x[xc] for xc in range(p))
        etas.append(eta_i)
        nll, score, qe, q, _he, _ht = _subject_terms(s, lam, lam_total, theta, eta_i)
        qs_e.append(qe)
        qs_q.append(q)
        scores.append(score)
        w = s.weight
        loss_sum += w * nll

        # feature-block scores: z = [1, x...]
        z = [1.0] + list(s.x)
        for r in range(1 + p):
            zr = z[r]
            g[r] += w * zr * score
        # cause-rate scores
        a_b = [0.0] * j
        for b in range(j):
            ab = q * s.lt[b] - qe * s.le[b]
            a_b[b] = ab
            for c in range(k):
                bc = j * 0 + b * k + c
                gi = lam[b][c] * ab - (1.0 if s.event_bin == b and s.event_cause == c else 0.0)
                g[1 + p + bc] += w * gi

        if hessian:
            qe1 = qe * (1.0 - qe)
            q1 = q * (1.0 - q)
            d_eta = qe1 - q1  # d(score)/d eta
            # feature-feature block
            for r in range(1 + p):
                zr = z[r]
                Hr = H[r]
                for rr in range(r, 1 + p):
                    val = w * zr * z[rr] * d_eta
                    Hr[rr] += val
                    if rr != r:
                        H[rr][r] += val
            # feature-theta cross block: d score / d theta_bc
            for b in range(j):
                for c in range(k):
                    bc = b * k + c
                    kt = -lam[b][c] * (qe1 * s.le[b] - q1 * s.lt[b])
                    for r in range(1 + p):
                        val = w * z[r] * kt
                        H[r][1 + p + bc] += val
                        H[1 + p + bc][r] += val
            # theta-theta block
            for b in range(j):
                for c in range(k):
                    bc = b * k + c
                    gbc_diag = lam[b][c] * a_b[b]  # derivative of lam*A wrt its own theta
                    for d in range(j):
                        c_bd = qe1 * s.le[b] * s.le[d] - q1 * s.lt[b] * s.lt[d]
                        for e in range(k):
                            de = d * k + e
                            val = (w * (
                                (gbc_diag if (b == d and c == e) else 0.0)
                                + lam[b][c] * lam[d][e] * c_bd))
                            H[1 + p + bc][1 + p + de] += val

    loss = loss_sum / wmass
    grad = tuple(v / wmass for v in g)
    if hessian:
        H = tuple(tuple(v / wmass for v in row) for row in H)
    return Eval(loss, grad, H, tuple(etas), tuple(qs_e), tuple(qs_q), tuple(scores))


def distributed_core(subjects, theta, eta):
    """Coordinator-side kernel for the column-partitioned trainer.

    The coordinator never sees raw feature columns: ``eta`` is assembled
    from per-owner partial linear predictors.  Returns the loss, intercept
    and theta gradients (weighted means) plus the unweighted per-subject
    score vector ``qE - q`` that owners turn into local slope gradients.
    """
    j = len(subjects[0].le) if subjects else 0
    k = len(theta) // j if j else 0
    wmass = weight_mass(subjects)
    lam = [[safe_exp(theta[b * k + c]) for c in range(k)] for b in range(j)]
    lam_total = [math.fsum(row) for row in lam]
    loss_sum = 0.0
    g_a_sum = 0.0
    g_theta = [0.0] * (j * k)
    scores = []
    q_entry = []
    q_exit = []
    for i, s in enumerate(subjects):
        nll, score, qe, q, _he, _ht = _subject_terms(s, lam, lam_total, theta, eta[i])
        w = s.weight
        loss_sum += w * nll
        g_a_sum += w * score
        scores.append(score)
        q_entry.append(qe)
        q_exit.append(q)
        for b in range(j):
            ab = q * s.lt[b] - qe * s.le[b]
            for c in range(k):
                bc = b * k + c
                g_theta[bc] += w * (lam[b][c] * ab -
                                    (1.0 if s.event_bin == b and s.event_cause == c else 0.0))
    return dict(loss=loss_sum / wmass,
                g_intercept=g_a_sum / wmass,
                g_theta=tuple(v / wmass for v in g_theta),
                score=tuple(scores),
                q_entry=tuple(q_entry),
                q_exit=tuple(q_exit),
                weight_mass=wmass)


# ---------------------------------------------------------------------------
# central fitting (high-precision reference path / simple API)
# ---------------------------------------------------------------------------

def fit_mixture(rows, features, grid, causes=2, *, version=1,
                optimizer='bfgs', gtol=1e-11, maxiter=1000, polish=True,
                callback=None):
    """Fit the complete mixture MLE centrally (all feature columns visible).

    Default path is BFGS with analytic gradient (robust to the mixture
    likelihood's non-convex regions); ``polish=True`` finishes with a few
    damped-Newton steps using the exact analytic Hessian for a tight
    high-precision solution.  ``optimizer='newton'`` uses the damped Newton
    solver directly.  Raises ``OptimizationNotConverged`` if the budget is
    exhausted; in that case no version is returned.
    """
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    subjects = build_subjects(rows, features, grid)
    p = len(subjects[0].x)
    j = len(grid.ends)
    k = causes
    if any(len(s.le) != j for s in subjects):
        raise ValueError('grid/observation shape mismatch')
    phi0 = initial_phi(subjects, p, j, k)

    def fg(x):
        ev = evaluate(subjects, x, p, j, k, hessian=False)
        return ev.loss, ev.grad

    def fgH(x):
        ev = evaluate(subjects, x, p, j, k, hessian=True)
        return ev.loss, ev.grad, ev.hessian

    if optimizer == 'newton':
        report = newton_minimize(fgH, phi0, gtol=gtol, maxiter=maxiter,
                                 fun_grad=fg, callback=callback)
    elif optimizer == 'bfgs':
        report = bfgs_minimize(fg, phi0, gtol=gtol,
                              maxiter=maxiter if maxiter > 10 else 1000,
                              callback=callback)
        # Polish from the BFGS endpoint with exact Hessian Newton steps; this
        # reaches machine precision whenever BFGS is in the convergence basin.
        if polish and math.isfinite(report['fun']) and report['gradient_max'] < 1e-5:
            polished = newton_minimize(fgH, report['x'], gtol=1e-12,
                                        tol=1e-11, maxiter=60, fun_grad=fg)
            if polished['converged'] and polished['fun'] <= report['fun'] + 1e-12:
                report = polished
                report['polished'] = True
            else:
                report['polished'] = False
        else:
            report['polished'] = False
    else:
        raise ValueError('unknown optimizer')
    if not report['converged']:
        from .optim import OptimizationNotConverged
        raise OptimizationNotConverged(report)
    version_obj = MixtureVersion.from_phi(version, grid, k, p, report['x'])
    report = dict(report)
    report['causes'] = k
    report['features'] = p
    report['bins'] = j
    report['fingerprint'] = version_obj.fingerprint()
    return version_obj, report


# ---------------------------------------------------------------------------
# per-person posterior and allocation diagnostics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Posterior:
    id: str
    pi_feature: float      # P(susceptible | x) from the complete feature model
    q_entry: float         # P(susceptible | event-free at entry)
    q: float               # P(susceptible | full observed record)
    non_susceptible: float
    cause: int


def posteriors(version, rows, features, grid):
    """Per-person susceptibility posterior from one complete model version."""
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    subjects = build_subjects(rows, features, grid)
    phi = version.phi()
    ev = evaluate(subjects, phi, version.features, version.bins, version.causes)
    out = []
    for s, pi, qe, q in zip(subjects,
                            (version.susceptibility(s.x) for s in subjects),
                            ev.q_entry, ev.q_exit):
        if s.event_cause >= 0:
            q = 1.0  # a confirmed event is impossible for non-susceptibles
        out.append(Posterior(s.id, pi, qe, q, 1.0 - q, _cause_of(rows, s.id)))
    return tuple(out)


def _cause_of(rows, sid):
    for o in rows:
        if o.id == sid:
            return o.cause
    raise KeyError(sid)


def posteriors_from_eta(version, rows, grid, eta, core=None):
    """Posterior table when eta was assembled from column-owner intermediates."""
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    subjects = static_subjects(rows, grid)
    theta = version.theta_flat()
    res = core or distributed_core(subjects, theta, eta)
    out = []
    for s, pi_eta, qe, q in zip(subjects, eta, res['q_entry'], res['q_exit']):
        pi = sigmoid(pi_eta)
        if s.event_cause >= 0:
            q = 1.0
        out.append(Posterior(s.id, pi, qe, q, 1.0 - q, _cause_of(rows, s.id)))
    return tuple(out)


def allocation_diagnostics(version, rows, features, grid, post=None):
    """Training diagnostics for the susceptibility allocation.

    These are soft model quantities -- censoring is never a hard
    non-susceptible label.  Hard 0.5 assignments are reported only as a
    diagnostic histogram, never as training targets.
    """
    if post is None:
        post = posteriors(version, rows, features, grid)
    w_by_id = {o.id: o.weight for o in rows}
    wmass = math.fsum(w_by_id[p.id] for p in post)
    sum_pi = math.fsum(w_by_id[p.id] * p.pi_feature for p in post)
    sum_qe = math.fsum(w_by_id[p.id] * p.q_entry for p in post)
    sum_q = math.fsum(w_by_id[p.id] * p.q for p in post)
    event_rows = [o for o in rows if o.cause > 0]
    cause_counts = {c: 0 for c in range(0, version.causes + 1)}
    for o in rows:
        cause_counts[o.cause] = cause_counts.get(o.cause, 0) + 1
    bins_hist = [0] * 10
    hard_s = hard_n = 0
    for p in post:
        b = min(9, int(p.q * 10))
        bins_hist[b] += 1
        if p.q >= 0.5:
            hard_s += 1
        else:
            hard_n += 1
    event_q_ok = all(p.q == 1.0 for p in post if p.cause > 0)
    censored_soft = [p.q for p in post if p.cause == 0]
    return dict(
        version=version.version,
        fingerprint=version.fingerprint(),
        subjects=len(post),
        weight_mass=wmass,
        observed_events=len(event_rows),
        observed_censored=len(rows) - len(event_rows),
        cause_counts=cause_counts,
        mean_feature_susceptibility=sum_pi / wmass,
        mean_entry_posterior=sum_qe / wmass,
        mean_posterior_susceptible=sum_q / wmass,
        expected_susceptible_mass=sum_q,
        expected_non_susceptible_mass=wmass - sum_q,
        hard_assign_at_half=dict(susceptible=hard_s, non_susceptible=hard_n),
        posterior_histogram_deciles=tuple(bins_hist),
        event_subjects_have_full_susceptible_mass=event_q_ok,
        censored_posterior_min=min(censored_soft) if censored_soft else None,
        censored_posterior_max=max(censored_soft) if censored_soft else None,
        note='soft posteriors; follow-up cutoff is not a non-susceptible label',
    )


# ---------------------------------------------------------------------------
# future-window joint probabilities
# ---------------------------------------------------------------------------

def window_for_gate(version, grid, start, stop, q0, *, rates=None, duration=None):
    """Joint probabilities for one profile/window conditional on no event at
    ``start``.  ``q0`` is the susceptible mass at the window start (the
    posterior eligibility after conditioning on event-free survival to it).

    Returns survival (no target event through ``stop``) and per-cause
    incidence; the vector always sums to one.
    """
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    if not (0.0 <= start < stop <= grid.ends[-1]):
        raise ValueError('window outside grid domain or empty')
    dur = grid.duration(start, stop) if duration is None else duration
    k = version.causes
    rt = version.rate_table() if rates is None else rates
    susc_surv = 1.0
    incidence = [0.0] * k
    for b, dt in enumerate(dur):
        if dt <= 0.0:
            continue
        row = rt[b]
        total = math.fsum(row)
        if not math.isfinite(total) or total <= 0:
            raise ValueError('unrepresentable rates')
        event_mass = susc_surv * (-math.expm1(-total * dt))
        for c in range(k):
            incidence[c] += event_mass * (row[c] / total)
        susc_surv *= math.exp(-total * dt)
    q0 = min(1.0, max(0.0, float(q0)))
    return dict(
        start=start, stop=stop,
        susceptible_mass=q0,
        non_susceptible_mass=1.0 - q0,
        survival=(1.0 - q0) + q0 * susc_surv,
        incidence=tuple(q0 * v for v in incidence),
        model=version.fingerprint(),
        version=version.version,
    )


def predict_window(version, grid, start, stop, *, x=None, posterior=None):
    """Public window prediction.

    Provide either ``x`` (fixed enrollment features; the eligibility and
    the event-free-at-start selection are both applied) or ``posterior`` (a
    per-person susceptible mass already conditioned on their history at
    ``start``).  With neither, the legacy all-susceptible conditional window
    is returned.
    """
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    if posterior is not None:
        q0 = float(posterior)
    elif x is not None:
        eta = version.eta(x)
        h_start = math.fsum(cumulative_exposures(grid.ends, start)[b] *
                            math.fsum(version.rate_table()[b]) for b in range(version.bins))
        q0 = sigmoid(eta - h_start)
    else:
        q0 = 1.0
    return window_for_gate(version, grid, start, stop, q0)


def _h_at(grid, rates, u):
    ends = grid.ends
    return math.fsum(cumulative_exposures(ends, u)[b] * math.fsum(rates[b])
                     for b in range(len(ends)))


def cohort_window_from_eta(version, grid, subjects, eta, start, stop, *,
                           rates=None, duration=None):
    """Cohort-averaged window quantities given per-subject linear predictors
    ``eta`` (which may have been assembled from column-owner intermediates)."""
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    dur = grid.duration(start, stop) if duration is None else duration
    rates = version.rate_table() if rates is None else rates
    k = version.causes
    agg_inc = [0.0] * k
    agg_surv = 0.0
    agg_q = 0.0
    wmass = weight_mass(subjects)
    for s, eta_i in zip(subjects, eta):
        q0 = sigmoid(eta_i - _h_at(grid, rates, start))
        r = window_for_gate(version, grid, start, stop, q0, rates=rates, duration=dur)
        for c in range(k):
            agg_inc[c] += s.weight * r['incidence'][c]
        agg_surv += s.weight * r['survival']
        agg_q += s.weight * q0
    return dict(start=start, stop=stop, subjects=len(subjects),
                weight_mass=wmass,
                mean_susceptible_mass=agg_q / wmass,
                survival=agg_surv / wmass,
                incidence=tuple(v / wmass for v in agg_inc),
                expected_events=tuple(v for v in agg_inc),
                expected_survival_mass=agg_surv)


def cohort_window(version, grid, rows, features, start, stop):
    """Average window probabilities over the cohort's fixed features and
    expected event counts (window event quantities)."""
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    subjects = build_subjects(rows, features, grid)
    eta = tuple(version.eta(s.x) for s in subjects)
    return cohort_window_from_eta(version, grid, subjects, eta, start, stop)


# Canonical window battery used by diagnostics/benchmark acceptance (16 bins,
# domain [0, 16]).
DEFAULT_WINDOWS = (
    (0.0, 4.0), (0.0, 8.0), (0.0, 16.0),
    (4.0, 12.0), (8.0, 16.0), (2.0, 10.0), (6.0, 16.0), (0.0, 12.0),
)


def windows_for_grid(grid):
    """A window battery strictly inside the grid domain.

    Returns the canonical battery unchanged for the acceptance grid
    ``ends == (1..16,)``; otherwise builds proportional windows so the
    pipeline never queries outside the supported timeline.
    """
    ends = tuple(grid.ends) if hasattr(grid, 'ends') else tuple(grid)
    g = ends[-1]
    if len(ends) == 16 and all(abs(t - float(i + 1)) < 1e-12 for i, t in enumerate(ends)):
        return DEFAULT_WINDOWS
    q = (0.25 * g, 0.5 * g, 0.75 * g)
    return ((0.0, q[0]), (0.0, q[1]), (0.0, g),
            (q[1], g), (q[2], g), (0.125 * g, 0.625 * g),
            (q[2] * 0.5, g), (0.0, q[2]))


def window_battery(version, grid, rows, features, windows=DEFAULT_WINDOWS):
    return tuple(cohort_window(version, grid, rows, features, a, b) for a, b in windows)


def check_vector_from_eta(version, grid, subjects, eta, windows=DEFAULT_WINDOWS,
                          q_exit=None):
    """Flat high-precision check vector: all observed-end posteriors then
    every per-person (survival, incidence...) value for each battery window."""
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    rates = version.rate_table()
    k = version.causes
    if q_exit is None:
        res = distributed_core(subjects, version.theta_flat(), eta)
        q_exit = res['q_exit']
    vec = []
    for s, q in zip(subjects, q_exit):
        vec.append(1.0 if s.event_cause >= 0 else q)
    for a, b in windows:
        dur = grid.duration(a, b)
        h_start = _h_at(grid, rates, a)
        for s, eta_i in zip(subjects, eta):
            q0 = sigmoid(eta_i - h_start)
            r = window_for_gate(version, grid, a, b, q0, rates=rates, duration=dur)
            vec.append(r['survival'])
            vec.extend(r['incidence'])
    return tuple(vec)


def probability_vector(version, grid, rows, features, windows=DEFAULT_WINDOWS):
    """Flat check vector using the centralized feature matrix."""
    grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
    subjects = build_subjects(rows, features, grid)
    eta = tuple(version.eta(s.x) for s in subjects)
    ev = evaluate(subjects, version.phi(), version.features, version.bins, version.causes)
    return check_vector_from_eta(version, grid, subjects, eta, windows, ev.q_exit)


# ---------------------------------------------------------------------------
# integrity-checked checkpoint
# ---------------------------------------------------------------------------

MIXTURE_FORMAT = 'adc020-mixture-v1'


def save_mixture(path, version):
    if len(version.log_rates) != len(version.grid_ends):
        raise ValueError('model/grid shape')
    payload = dict(format=MIXTURE_FORMAT, version=version.version,
                   ends=version.grid_ends, causes=version.causes,
                   intercept=version.intercept, slopes=version.slopes,
                   log_rates=version.log_rates)
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'),
                           allow_nan=False).encode()
    envelope = dict(payload=payload, sha256=hashlib.sha256(canonical).hexdigest())
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix='.mixture-checkpoint-')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(envelope, f, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def load_mixture(path):
    with open(path) as f:
        envelope = json.load(f)
    p = envelope['payload']
    canonical = json.dumps(p, sort_keys=True, separators=(',', ':'),
                           allow_nan=False).encode()
    if (hashlib.sha256(canonical).hexdigest() != envelope.get('sha256')
            or p.get('format') != MIXTURE_FORMAT):
        raise ValueError('mixture checkpoint integrity/format')
    version = MixtureVersion(p['version'], tuple(p['ends']), int(p['causes']),
                             float(p['intercept']), tuple(p['slopes']),
                             tuple(tuple(r) for r in p['log_rates']))
    return version


def main(argv=None):
    import argparse
    from .scenario import run_acceptance
    parser = argparse.ArgumentParser(description='Feature mixture competing-risks trainer')
    parser.add_argument('--seed', type=int, default=22)
    parser.add_argument('--subjects', type=int, default=800)
    parser.add_argument('--features', type=int, default=8)
    parser.add_argument('--bins', type=int, default=16)
    parser.add_argument('--causes', type=int, default=2)
    parser.add_argument('--owners', type=int, default=2)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--tol', type=float, default=1e-8)
    parser.add_argument('--no-two-pop', action='store_true')
    parser.add_argument('--assert-perf', action='store_true')
    args = parser.parse_args(argv)
    report = run_acceptance(seed=args.seed, n=args.subjects, p=args.features,
                           bins=args.bins, causes=args.causes,
                           owners=args.owners, rounds=args.rounds,
                           tol=args.tol, two_pop=not args.no_two_pop,
                           assert_perf=args.assert_perf)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    if not report.get('ok', False):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
