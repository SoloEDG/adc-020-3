"""Column-partitioned distributed mixture training.

The eight fixed enrollment features are split into disjoint :class:`ColumnGroup`
objects, each held in its own real OS process (a spawned ``multiprocessing``
actor).  The coordinator never receives raw feature columns back.  The only
messages exchanged for training/inference are the intermediates of the
vertical protocol:

* coordinator -> owner: a beta slice of the *single current model version*;
* owner -> coordinator: per-subject partial linear predictors
  ``u_i = sum_{local j} beta_j x_ij``;
* coordinator -> owner: the per-subject weighted score ``w_i (qE_i - q_i)``;
* owner -> coordinator: local slope gradients ``X_local^T wh``;
* commit: the complete version fingerprint + beta slice, acknowledged by
  every owner before the coordinator publishes the new version.

Susceptibility eligibility is therefore always computed from the complete
linear predictor (sum of all owners' partials plus the intercept), never from
any owner's local judgement.  A failure of any owner during a fit or commit
aborts the round and leaves the last published version intact: no half update
is ever released.
"""

import os
import math
import multiprocessing as mp

from .timeline import Grid
from .features import ColumnGroup
from .mixture import (
    MixtureVersion, static_subjects, initial_phi, distributed_core,
    posteriors_from_eta, allocation_diagnostics, check_vector_from_eta,
    cohort_window_from_eta, DEFAULT_WINDOWS, windows_for_grid,
)
from .optim import bfgs_minimize, OptimizationNotConverged


class OwnerFailure(RuntimeError):
    """An owner process failed, timed out or rejected a protocol message."""


class DistributedTrainerError(RuntimeError):
    pass


# Message kinds that may cross the owner boundary.  Anything carrying raw
# feature columns is forbidden by construction; this tuple is also asserted by
# the protocol audit tests.
ALLOWED_KINDS = frozenset({'ping', 'pong', 'partial', 'partial_result',
                           'scores', 'local_grad', 'commit', 'committed',
                           'rollback', 'stop', 'stopped', 'error'})


def _owner_loop(conn, indices, columns, fault):
    """Top-level actor target (spawn-compatible).  Owns its columns for life."""
    group = ColumnGroup(indices, columns)
    committed = None
    served = 0
    commit_count = 0
    try:
        while True:
            msg = conn.recv()
            kind = msg[0]
            req = msg[1] if len(msg) > 1 else None
            if kind == 'stop':
                try:
                    conn.send(('stopped', req))
                except OSError:
                    pass
                return
            served += 1
            if fault and fault.get('kill_after') == served:
                # Simulate a hard owner crash with no reply.
                os._exit(int(fault.get('exit_code', 1)))
            if kind == 'ping':
                conn.send(('pong', req))
            elif kind == 'partial':
                beta_slice = msg[2]
                if fault and fault.get('fail_partial'):
                    raise RuntimeError('injected partial failure')
                u = group.partial_linear(beta_slice)
                conn.send(('partial_result', req, u))
            elif kind == 'scores':
                weighted_score = msg[2]
                if fault and fault.get('fail_scores'):
                    raise RuntimeError('injected score failure')
                gb = group.local_gradient(weighted_score)
                conn.send(('local_grad', req, gb))
            elif kind == 'commit':
                fingerprint = msg[2]
                beta_slice = msg[3]
                commit_count += 1
                if fault and fault.get('fail_commit') and \
                        commit_count >= int(fault.get('commit_fail_at', 1)):
                    conn.send(('error', req,
                               'injected commit failure at commit %d' % commit_count))
                    os._exit(2)
                # The owner only stores the committed version's fingerprint and
                # its own beta slice; it never sees cause-risk parameters.
                committed = (fingerprint, tuple(beta_slice))
                conn.send(('committed', req, fingerprint))
            elif kind == 'rollback':
                # Best-effort return to the previous committed fingerprint.
                committed = None
                conn.send(('rolled_back', req))
            else:
                conn.send(('error', req, 'unknown message kind %r' % kind))
    except EOFError:
        return
    except Exception as exc:  # noqa: BLE001 - report any owner-side fault
        try:
            conn.send(('error', msg[1] if isinstance(msg, tuple) and len(msg) > 1 else -1,
                       'owner exception: %r' % exc))
        except OSError:
            pass
        if fault and fault.get('die_on_error', True):
            os._exit(3)


class DistributedMixtureTrainer:
    """Coordinator for the column-partitioned mixture trainer.

    The coordinator receives disjoint :class:`ColumnGroup` slices only to
    dispatch them to their owner processes at startup; afterwards it keeps
    only the global column indices and the pipes.  Raw feature columns never
    cross the protocol again and the coordinator's training path only sees
    assembled per-subject linear predictors and score intermediates.
    """

    def __init__(self, column_groups, grid, causes=2, *, faults=None,
                 rpc_timeout=180.0, start=True, start_method='fork', audit=False):
        self.grid = Grid(grid.ends) if not isinstance(grid, Grid) else grid
        self.causes = int(causes)
        groups = tuple(column_groups)
        if not groups:
            raise ValueError('at least one column owner required')
        n = groups[0].n
        seen = {}
        owner_specs = []
        for o, g in enumerate(groups):
            if g.n != n:
                raise ValueError('owner column groups must cover the same subjects')
            for j in g.indices:
                if j in seen:
                    raise ValueError('feature column %d held by two owners' % j)
                seen[j] = o
            owner_specs.append(dict(indices=tuple(g.indices), width=g.width,
                                    columns=tuple(g.columns)))
        if set(seen) != set(range(len(seen))):
            raise ValueError('column partition must cover features 0..p-1')
        self.p = len(seen)
        self.n = n
        self._owner_specs = owner_specs
        self.default_windows = windows_for_grid(self.grid)
        self.faults = dict(faults or {})
        self.rpc_timeout = rpc_timeout
        if start_method not in ('fork', 'spawn'):
            raise ValueError('start_method must be fork or spawn')
        self._ctx = mp.get_context(start_method)
        self._conns = []
        self._procs = []
        self._req = 0
        self.audit = bool(audit)
        self.message_log = []      # bounded/optional protocol audit records
        self.message_counts = {}   # outgoing message kind -> count
        self.published = None      # MixtureVersion of the last atomic commit
        self._closed = False
        if start:
            self.start()

    # -- process lifecycle -------------------------------------------------

    def start(self):
        if self._procs:
            return
        for o, spec in enumerate(self._owner_specs):
            parent_conn, child_conn = self._ctx.Pipe(duplex=True)
            fault = self.faults.get(o)
            proc = self._ctx.Process(
                target=_owner_loop,
                args=(child_conn, spec['indices'], spec['columns'], fault),
                name='adc020-owner-%d' % o, daemon=True)
            proc.start()
            child_conn.close()
            # The coordinator no longer needs the raw columns in its own
            # address space; the owner process is their sole runtime holder.
            spec['columns'] = None
            self._conns.append(parent_conn)
            self._procs.append(proc)
        self.ping_all()

    def close(self):
        if self._closed:
            return
        self._closed = True
        for o, conn in enumerate(self._conns):
            try:
                conn.send(('stop', -1))
            except OSError:
                pass
        for proc in self._procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    @property
    def owner_pids(self):
        return tuple(p.pid for p in self._procs)

    def _log(self, direction, kind, shape=''):
        if direction == 'out':
            self.message_counts[kind] = self.message_counts.get(kind, 0) + 1
        if self.audit:
            self.message_log.append((len(self.message_log), direction, kind, shape))

    def _next_req(self):
        self._req += 1
        return self._req

    def _send(self, o, msg, shape=''):
        kind = msg[0]
        if kind not in ALLOWED_KINDS and kind not in ('partial_result', 'local_grad',
                                                      'committed', 'pong', 'stopped',
                                                      'rolled_back'):
            raise DistributedTrainerError('protocol forbids message kind %r' % kind)
        self._log('out', kind, shape)
        try:
            self._conns[o].send(msg)
        except (BrokenPipeError, OSError) as exc:
            raise OwnerFailure('owner %d send failed: %r' % (o, exc))

    def _recv(self, o, req):
        conn = self._conns[o]
        if not conn.poll(self.rpc_timeout):
            if not self._procs[o].is_alive():
                raise OwnerFailure('owner %d exited while waiting for req %d' % (o, req))
            raise OwnerFailure('owner %d rpc timeout for req %d' % (o, req))
        try:
            reply = conn.recv()
        except EOFError as exc:
            raise OwnerFailure('owner %d closed the pipe (crash?) for req %d' % (o, req)) from exc
        self._log('in', reply[0], 'n=%d' % len(reply[2]) if len(reply) > 2 and hasattr(reply[2], '__len__') else '')
        if not isinstance(reply, tuple) or len(reply) < 2 or reply[1] != req:
            raise OwnerFailure('owner %d protocol mismatch: %r' % (o, reply[:2] if isinstance(reply, tuple) else reply))
        if reply[0] == 'error':
            raise OwnerFailure('owner %d reported failure: %s' % (o, reply[2] if len(reply) > 2 else ''))
        return reply

    def ping_all(self):
        reqs = []
        for o in range(len(self._owner_specs)):
            req = self._next_req()
            reqs.append(req)
            self._send(o, ('ping', req), shape='')
        for o, req in enumerate(reqs):
            self._recv(o, req)

    # -- the vertical protocol ---------------------------------------------

    def _partial_eta(self, version, subjects):
        """Assemble eta = a + sum_o X_o beta_o via owner intermediates."""
        beta = version.slopes
        reqs = []
        for o, spec in enumerate(self._owner_specs):
            req = self._next_req()
            reqs.append(req)
            beta_slice = tuple(beta[j] for j in spec['indices'])
            self._send(o, ('partial', req, beta_slice), shape='width=%d' % spec['width'])
        partials = []
        for o, req in enumerate(reqs):
            reply = self._recv(o, req)
            u = reply[2]
            if len(u) != self.n:
                raise OwnerFailure('owner %d returned partial of length %d' % (o, len(u)))
            partials.append(u)
        eta = [version.intercept] * self.n
        for u in partials:
            for i in range(self.n):
                eta[i] += u[i]
        return tuple(eta)

    def _distributed_gradient(self, phi, subjects, wmass):
        """BFGS callback: full flat gradient assembled across owners."""
        p = self.p
        a = float(phi[0])
        beta = tuple(float(v) for v in phi[1:1 + p])
        theta = tuple(float(v) for v in phi[1 + p:])
        # 1) partial linear predictors at the trial beta slices
        reqs = []
        partials = []
        for o, spec in enumerate(self._owner_specs):
            req = self._next_req()
            reqs.append(req)
            beta_slice = tuple(beta[j] for j in spec['indices'])
            self._send(o, ('partial', req, beta_slice), shape='width=%d' % spec['width'])
        for o, req in enumerate(reqs):
            reply = self._recv(o, req)
            u = reply[2]
            if len(u) != self.n:
                raise OwnerFailure('owner %d partial length mismatch' % o)
            partials.append(u)
        eta = [a] * self.n
        for u in partials:
            for i in range(self.n):
                eta[i] += u[i]
        eta = tuple(eta)
        core = distributed_core(subjects, theta, eta)
        score = core['score']
        # 2) weighted scores go to owners; they return local X^T wh sums
        wh = tuple(s.weight * score[i] for i, s in enumerate(subjects))
        greqs = []
        for o in range(len(self._owner_specs)):
            req = self._next_req()
            greqs.append(req)
            self._send(o, ('scores', req, wh), shape='n=%d' % self.n)
        local_grads = []
        for o, req in enumerate(greqs):
            reply = self._recv(o, req)
            gb = reply[2]
            if len(gb) != self._owner_specs[o]['width']:
                raise OwnerFailure('owner %d gradient width mismatch' % o)
            local_grads.append(gb)
        grad = [0.0] * (1 + p + len(theta))
        grad[0] = core['g_intercept']
        for o, spec in enumerate(self._owner_specs):
            for loc, j in enumerate(spec['indices']):
                grad[1 + j] = local_grads[o][loc] / wmass
        for bc, v in enumerate(core['g_theta']):
            grad[1 + p + bc] = v
        return core['loss'], tuple(grad)

    def _commit(self, version):
        """Atomically publish one complete version across every owner.

        All owners must acknowledge the same fingerprint.  Any failure raises
        and leaves the coordinator's previously published version untouched.
        """
        fp = version.fingerprint()
        reqs = []
        for o, spec in enumerate(self._owner_specs):
            req = self._next_req()
            reqs.append(req)
            beta_slice = tuple(version.slopes[j] for j in spec['indices'])
            self._send(o, ('commit', req, fp, beta_slice), shape='version=%d' % version.version)
        acks = []
        try:
            for o, req in enumerate(reqs):
                reply = self._recv(o, req)
                if reply[2] != fp:
                    raise OwnerFailure('owner %d committed fingerprint mismatch' % o)
                acks.append(o)
        except OwnerFailure:
            # Best-effort rollback so a failed candidate is never applied
            # anywhere; then surface the failure.
            self._best_effort_rollback()
            raise
        return acks

    def _best_effort_rollback(self):
        for o, conn in enumerate(self._conns):
            try:
                req = self._next_req()
                conn.send(('rollback', req))
            except OSError:
                pass

    # -- public training ---------------------------------------------------

    def fit(self, rows, *, maxiter=400, gtol=1e-11, callback=None):
        """Solve the mixture MLE from the canonical init and atomically publish.

        Returns ``(version, report)``.  Raises
        :class:`OptimizationNotConverged` without publishing when the solver
        does not converge, and :class:`OwnerFailure` if any owner fails.
        """
        if self._closed:
            raise DistributedTrainerError('trainer is closed')
        grid = self.grid
        subjects = static_subjects(rows, grid)
        j = len(grid.ends)
        k = self.causes
        if any(len(s.le) != j for s in subjects):
            raise ValueError('grid/observation shape mismatch')
        wmass = math.fsum(s.weight for s in subjects)
        phi0 = initial_phi(subjects, self.p, j, k)
        baseline = MixtureVersion.from_phi(self.published.version + 1 if self.published else 0,
                                           grid, k, self.p, phi0)
        # Establish the baseline complete version on all owners first.
        self._commit(baseline)
        self.published = baseline

        def fg(phi):
            return self._distributed_gradient(phi, subjects, wmass)

        report = bfgs_minimize(fg, phi0, gtol=gtol, maxiter=maxiter, callback=callback)
        report = dict(report)
        report['causes'] = k
        report['features'] = self.p
        report['bins'] = j
        if not report['converged']:
            raise OptimizationNotConverged(report)
        new_version_no = self.published.version + 1
        candidate = MixtureVersion.from_phi(new_version_no, grid, k, self.p, report['x'])
        report['fingerprint'] = candidate.fingerprint()
        # Atomic all-owner commit; only after every ACK do we publish locally.
        self._commit(candidate)
        self.published = candidate
        return candidate, report

    # -- diagnostics and predictions through the same protocol -------------

    def eta(self, rows):
        if self.published is None:
            raise DistributedTrainerError('no published model version')
        subjects = static_subjects(rows, self.grid)
        if len(subjects) != self.n:
            raise ValueError('row count does not match owned feature rows')
        return self._partial_eta(self.published, subjects)

    def posteriors(self, rows):
        eta = self.eta(rows)
        return posteriors_from_eta(self.published, rows, self.grid, eta)

    def allocation(self, rows, post=None):
        if post is None:
            post = self.posteriors(rows)
        return allocation_diagnostics(self.published, rows, (), self.grid, post=post)

    def cohort_windows(self, rows, windows=None):
        if windows is None:
            windows = self.default_windows
        subjects = static_subjects(rows, self.grid)
        eta = self._partial_eta(self.published, subjects)
        out = []
        for a, b in windows:
            out.append(cohort_window_from_eta(self.published, self.grid, subjects, eta, a, b))
        return tuple(out)

    def check_vector(self, rows, windows=None):
        if windows is None:
            windows = self.default_windows
        subjects = static_subjects(rows, self.grid)
        eta = self._partial_eta(self.published, subjects)
        return check_vector_from_eta(self.published, self.grid, subjects, eta, windows)

    def pipeline(self, rows, windows=None, *, do_windows=True):
        """All diagnostics and window predictions for the published version.

        The complete linear predictor is assembled from the owners exactly
        once and reused by posteriors, the check vector and the cohort
        windows, so raw columns never leave the owner processes.
        """
        from .mixture import (
            posteriors_from_eta, allocation_diagnostics, check_vector_from_eta,
            cohort_window_from_eta,
        )
        if windows is None:
            windows = self.default_windows
        subjects = static_subjects(rows, self.grid)
        eta = self._partial_eta(self.published, subjects)
        post = posteriors_from_eta(self.published, rows, self.grid, eta)
        diag = allocation_diagnostics(self.published, rows, (), self.grid, post=post)
        vec = check_vector_from_eta(self.published, self.grid, subjects, eta, windows) \
            if do_windows else None
        wins = tuple(cohort_window_from_eta(self.published, self.grid, subjects, eta, a, b)
                     for a, b in windows) if do_windows else ()
        return dict(posteriors=post, diagnostics=diag, check_vector=vec, windows=wins)
