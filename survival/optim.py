"""Small, dependency-free optimizers used by the mixture model.

The project stays standard-library only.  ``bfgs_minimize`` is used by the
distributed column-owner coordinator (its gradient is assembled from
intermediate quantities exchanged with real owner processes);
``newton_minimize`` with an analytic Hessian is the tight high-precision
reference path used by the centralized trainer and the acceptance benchmark.
"""

import math


class OptimizationNotConverged(RuntimeError):
    """Raised when an optimizer exhausts its budget without meeting the
    convergence contract.  Callers must not publish new parameters."""

    def __init__(self, report):
        self.report = report
        super().__init__('optimization did not converge: %r' % {
            k: report.get(k) for k in ('iterations', 'gradient_max', 'reason')})


def _finite(xs):
    return all(math.isfinite(v) for v in xs)


def bfgs_minimize(fun_grad, x0, *, gtol=1e-11, maxiter=400, max_backtrack=60,
                  c1=1e-4, reset_on_failure=True, stall_g=None, callback=None):
    """Dense BFGS with Armijo backtracking.

    ``fun_grad(x)`` returns ``(loss, gradient)``; it may raise ``ValueError``
    for an unrepresentable trial point, in which case the line search simply
    shortens the step.  Convergence is declared when ``max|g| <= gtol`` or
    when the objective has stalled at ``max|g| <= stall_g`` (a pragmatic
    "close enough to polish" threshold).  Returns a report dict.
    """
    if stall_g is None:
        stall_g = max(1e-9, gtol * 100.0)
    x = [float(v) for v in x0]
    f, g = fun_grad(tuple(x))
    if not (math.isfinite(f) and _finite(g)):
        raise ValueError('non-finite initial objective')
    p = len(x)
    h_inv = [[0.0] * p for _ in range(p)]
    for i in range(p):
        h_inv[i][i] = 1.0
    history = [f]
    resets = 0
    reason = 'maxiter'
    for it in range(1, maxiter + 1):
        gnorm = max(abs(v) for v in g)
        if gnorm <= gtol:
            reason = 'gradient'
            break
        # direction d = -H g
        d = [0.0] * p
        for i in range(p):
            row = h_inv[i]
            d[i] = -math.fsum(row[j] * g[j] for j in range(p))
        gdotd = math.fsum(g[i] * d[i] for i in range(p))
        if gdotd >= 0.0 or not _finite(d):
            # Lost positive-definiteness / bad direction: restart from steepest descent.
            resets += 1
            h_inv = [[0.0] * p for _ in range(p)]
            for i in range(p):
                h_inv[i][i] = 1.0
            d = [-v for v in g]
            gdotd = math.fsum(g[i] * d[i] for i in range(p))
            if gdotd >= 0.0:
                reason = 'descent-direction'
                break
        alpha = 1.0
        accepted = None
        for _bt in range(max_backtrack):
            trial = [x[i] + alpha * d[i] for i in range(p)]
            try:
                ft, gt = fun_grad(tuple(trial))
            except (ValueError, OverflowError, ZeroDivisionError):
                ft, gt = math.inf, None
            if math.isfinite(ft) and gt is not None and _finite(gt):
                if ft <= f + c1 * alpha * gdotd + 1e-15 * (1.0 + abs(f)):
                    accepted = (trial, ft, gt, alpha)
                    break
            alpha *= 0.5
        if accepted is None:
            if reset_on_failure and resets < 3:
                resets += 1
                h_inv = [[0.0] * p for _ in range(p)]
                for i in range(p):
                    h_inv[i][i] = 1.0
                continue
            reason = 'line-search'
            break
        x_new, f_new, g_new, alpha = accepted
        s = [x_new[i] - x[i] for i in range(p)]
        y = [g_new[i] - g[i] for i in range(p)]
        ys = math.fsum(y[i] * s[i] for i in range(p))
        x, f, g = x_new, f_new, g_new
        history.append(f)
        if callback is not None:
            callback(it, tuple(x), f, max(abs(v) for v in g))
        if ys > 1e-14 * math.fsum(v * v for v in s) and _finite(y):
            # BFGS inverse-Hessian update: H+ = (I - rho s y^T) H (I - rho y s^T) + rho s s^T
            rho = 1.0 / ys
            # V = I - rho y s^T  (and V^T = I - rho s y^T)
            # First compute H V^T?  Use the standard symmetric sequence:
            # Hnew = H - rho (H y s^T + s y^T H) + rho^2 (y^T H y) s s^T + rho s s^T
            hy = [math.fsum(h_inv[i][j] * y[j] for j in range(p)) for i in range(p)]
            yhy = math.fsum(y[i] * hy[i] for i in range(p))
            for i in range(p):
                si = s[i]
                hyi = hy[i]
                for j in range(p):
                    h_inv[i][j] = (h_inv[i][j]
                                   - rho * (hyi * s[j] + s[i] * hy[j])
                                   + (rho * rho * yhy + rho) * s[i] * s[j])
        # Tight parameter stall check.
        if len(history) >= 2 and abs(history[-2] - f) <= 1e-15 * (1.0 + abs(f)) \
                and max(abs(v) for v in g) <= stall_g:
            reason = 'stall'
            break
    else:
        reason = 'maxiter'
    gnorm = max(abs(v) for v in g) if g else math.inf
    converged = reason == 'gradient' or (reason == 'stall' and gnorm <= stall_g)
    return dict(x=tuple(x), fun=f, grad=tuple(g), gradient_max=gnorm,
                iterations=it, reason=reason,
                converged=bool(converged),
                history=tuple(history), resets=resets)


def _cholesky_solve(matrix, rhs, jitter=0.0):
    """Solve (A + jitter I) x = b via Cholesky; return None if not PD."""
    n = len(rhs)
    a = [list(matrix[i]) for i in range(n)]
    for i in range(n):
        a[i][i] += jitter
    l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = math.fsum(l[i][k] * l[j][k] for k in range(j))
            if i == j:
                v = a[i][i] - s
                if not math.isfinite(v) or v <= 1e-14:
                    return None
                l[i][j] = math.sqrt(v)
            else:
                l[i][j] = (a[i][j] - s) / l[j][j]
    y = [0.0] * n
    for i in range(n):
        y[i] = (rhs[i] - math.fsum(l[i][k] * y[k] for k in range(i))) / l[i][i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - math.fsum(l[k][i] * x[k] for k in range(i + 1, n))) / l[i][i]
    return x


def newton_minimize(fun_grad_hess, x0, *, tol=1e-11, gtol=1e-12, maxiter=100,
                    ridge=1e-10, fun_grad=None, callback=None):
    """Damped Newton-Raphson with an analytic dense Hessian.

    The Hessian of a mixture-cure marginal likelihood can be indefinite away
    from the optimum, so the Newton system is solved with adaptive Cholesky
    diagonal damping (Levenberg-Marquardt style): the damping is increased
    until the matrix is positive definite and the direction descends.  Line
    searches use the cheap gradient-only callback when supplied (the Hessian
    is only evaluated at accepted iterate points).
    """
    x = [float(v) for v in x0]
    f, g, h = fun_grad_hess(tuple(x))
    if not (math.isfinite(f) and _finite(g)):
        raise ValueError('non-finite initial objective')
    p = len(x)
    history = [f]
    it = 0
    for it in range(1, maxiter + 1):
        gnorm = max(abs(v) for v in g)
        if gnorm <= gtol:
            return dict(x=tuple(x), fun=f, grad=tuple(g), gradient_max=gnorm,
                        iterations=it - 1, reason='gradient', converged=True,
                        history=tuple(history))
        # Adaptive modified-Cholesky Newton direction.
        delta = None
        lam = ridge
        for _try in range(40):
            cand = _cholesky_solve(h, [-v for v in g], jitter=lam)
            if cand is not None and _finite(cand):
                gdotd = math.fsum(g[i] * cand[i] for i in range(p))
                if gdotd < 0.0:
                    delta = cand
                    break
            lam *= 10.0
        if delta is None:
            delta = [-v for v in g]
        step_norm = max(abs(v) for v in delta)
        line_eval = fun_grad if fun_grad is not None else (lambda xx: fun_grad_hess(xx)[:2])
        gdotd = math.fsum(g[i] * delta[i] for i in range(p))
        alpha = 1.0
        accepted = None
        for _bt in range(60):
            trial = [x[i] + alpha * delta[i] for i in range(p)]
            try:
                ft, gt = line_eval(tuple(trial))
            except (ValueError, OverflowError, ZeroDivisionError):
                ft = math.inf
                gt = None
            if math.isfinite(ft) and gt is not None and _finite(gt) and \
                    ft <= f + 1e-4 * alpha * gdotd + 1e-15 * (1.0 + abs(f)):
                accepted = (trial, ft, gt, alpha)
                break
            alpha *= 0.5
        if accepted is None:
            return dict(x=tuple(x), fun=f, grad=tuple(g), gradient_max=gnorm,
                        iterations=it - 1, reason='line-search', converged=False,
                        history=tuple(history))
        x, f, g, alpha = accepted
        history.append(f)
        # Refresh Hessian at the accepted point for the next iteration.
        f2, g2, h = fun_grad_hess(tuple(x))
        if math.isfinite(f2):
            f, g = f2, g2
        if callback is not None:
            callback(it, tuple(x), f, max(abs(v) for v in g))
        if step_norm * alpha <= tol and max(abs(v) for v in g) <= max(gtol, 1e-10):
            return dict(x=tuple(x), fun=f, grad=tuple(g), gradient_max=max(abs(v) for v in g),
                        iterations=it, reason='step', converged=True,
                        history=tuple(history))
    final_g = max(abs(v) for v in g)
    # Budget exhausted but the gradient is already at the precision required
    # for 1e-8 probability agreement: treat as converged.
    tight = final_g <= max(gtol, 1e-10)
    return dict(x=tuple(x), fun=f, grad=tuple(g), gradient_max=final_g,
                iterations=maxiter, reason='maxiter-tight' if tight else 'maxiter',
                converged=bool(tight), history=tuple(history))


def _solve_linear(matrix, rhs):
    """Solve A x = b in place via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    a = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-14:
            return None
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
        pv = a[col][col]
        for r in range(col + 1, n):
            factor = a[r][col] / pv
            if factor == 0.0:
                continue
            row_r = a[r]
            row_c = a[col]
            for c in range(col, n + 1):
                row_r[c] -= factor * row_c[c]
    sol = [0.0] * n
    for i in range(n - 1, -1, -1):
        sol[i] = (a[i][n] - math.fsum(a[i][j] * sol[j] for j in range(i + 1, n))) / a[i][i]
    return sol
