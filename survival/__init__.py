"""adc-020 competing-risks survival training platform.

The original all-susceptible pipeline (:mod:`survival.training`,
:mod:`survival.prediction`, ...) is unchanged.  The feature-dependent
susceptibility mixture extension adds:

* :class:`survival.mixture.MixtureVersion` -- one immutable model version
  holding both the feature logistic eligibility coefficients and the
  bins x K-cause piecewise log hazards (single fingerprint).
* :func:`survival.mixture.fit_mixture` -- converged centralized MLE fit
  (BFGS + analytic-Hessian Newton polish); raises
  :class:`survival.optim.OptimizationNotConverged` without a result.
* :func:`survival.mixture.posteriors` /
  :func:`survival.mixture.allocation_diagnostics` -- per-person
  susceptibility posteriors and soft allocation diagnostics.
* :func:`survival.mixture.predict_window` /
  :func:`survival.mixture.cohort_window` -- future-window joint cause
  probabilities.
* :class:`survival.distributed.DistributedMixtureTrainer` -- real
  multi-process column-owner vertical protocol with atomic version commit.

Exports are lazy (PEP 562) so that ``python -m survival.mixture`` does not
pre-import the submodule during package initialization.
"""

_LAZY_EXPORTS = {
    'MixtureVersion': ('survival.mixture', 'MixtureVersion'),
    'Posterior': ('survival.mixture', 'Posterior'),
    'fit_mixture': ('survival.mixture', 'fit_mixture'),
    'posteriors': ('survival.mixture', 'posteriors'),
    'allocation_diagnostics': ('survival.mixture', 'allocation_diagnostics'),
    'predict_window': ('survival.mixture', 'predict_window'),
    'cohort_window': ('survival.mixture', 'cohort_window'),
    'window_battery': ('survival.mixture', 'window_battery'),
    'probability_vector': ('survival.mixture', 'probability_vector'),
    'save_mixture': ('survival.mixture', 'save_mixture'),
    'load_mixture': ('survival.mixture', 'load_mixture'),
    'sigmoid': ('survival.mixture', 'sigmoid'),
    'DEFAULT_WINDOWS': ('survival.mixture', 'DEFAULT_WINDOWS'),
    'FeatureColumns': ('survival.features', 'FeatureColumns'),
    'ColumnGroup': ('survival.features', 'ColumnGroup'),
    'DistributedMixtureTrainer': ('survival.distributed', 'DistributedMixtureTrainer'),
    'OwnerFailure': ('survival.distributed', 'OwnerFailure'),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name):
    if name in _LAZY_EXPORTS:
        module_name, attr = _LAZY_EXPORTS[name]
        import importlib
        module = importlib.import_module(module_name)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError('module %r has no attribute %r' % (__name__, name))


def __dir__():
    return sorted(list(globals()) + __all__)
