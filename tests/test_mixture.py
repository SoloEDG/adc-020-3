import unittest
import math
import os
import tempfile

from survival.timeline import Grid
from survival.observations import Observation
from survival.objective import evaluate as legacy_evaluate
from survival.training import State as LegacyState
from survival.prediction import predict as legacy_predict
from survival.mixture import (
    sigmoid, MixtureVersion, Subject, build_subjects, static_subjects,
    initial_phi, evaluate, fit_mixture, posteriors, allocation_diagnostics,
    predict_window, window_for_gate, probability_vector, window_battery,
    save_mixture, load_mixture, cumulative_exposures, DEFAULT_WINDOWS,
)
from survival.scenario import generate_scenario, TRUE_BETA


def small_scenario(seed=7, n=140, p=6, bins=8, causes=2, intercept=0.35):
    beta = tuple((0.7, -0.6, 0.4, 0.0, -0.5, 0.35)[:p])
    return generate_scenario(seed=seed, n=n, p=p, bins=bins, causes=causes,
                             intercept=intercept, beta=beta,
                             entry_max=2.0, follow_min=3.0, follow_max=8.0)


class StableHelpers(unittest.TestCase):
    def test_sigmoid_bounds_and_stability(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5, places=15)
        self.assertEqual(sigmoid(1000.0), 1.0)
        self.assertEqual(sigmoid(-1000.0), 0.0)
        for z in (-30, -3, 0, 3, 30):
            self.assertGreater(sigmoid(z), 0.0)
            self.assertLess(sigmoid(z), 1.0)


class GradientAndHessian(unittest.TestCase):
    def test_gradient_matches_finite_differences(self):
        scn = small_scenario(seed=11, n=90, p=5, bins=6, causes=2)
        subs = build_subjects(scn.rows, scn.X, scn.grid)
        p, j, k = 5, 6, 2
        phi = initial_phi(subs, p, j, k)
        # move off the init point
        import random
        rnd = random.Random(3)
        phi = [v + rnd.uniform(-0.15, 0.15) for v in phi]
        ev = evaluate(subs, tuple(phi), p, j, k)
        h = 1e-6
        for i in range(len(phi)):
            up = list(phi); up[i] += h
            dn = list(phi); dn[i] -= h
            fp = evaluate(subs, tuple(up), p, j, k).loss
            fm = evaluate(subs, tuple(dn), p, j, k).loss
            fd = (fp - fm) / (2 * h)
            self.assertAlmostEqual(ev.grad[i], fd, places=6,
                                   msg='gradient param %d: analytic %.10f fd %.10f'
                                       % (i, ev.grad[i], fd))

    def test_hessian_matches_gradient_jacobian(self):
        scn = small_scenario(seed=12, n=70, p=4, bins=5, causes=2)
        subs = build_subjects(scn.rows, scn.X, scn.grid)
        p, j, k = 4, 5, 2
        phi = list(initial_phi(subs, p, j, k))
        ev = evaluate(subs, tuple(phi), p, j, k, hessian=True)
        h = 1e-6
        worst = 0.0
        for i in range(len(phi)):
            up = list(phi); up[i] += h
            dn = list(phi); dn[i] -= h
            gp = evaluate(subs, tuple(up), p, j, k).grad
            gm = evaluate(subs, tuple(dn), p, j, k).grad
            for q in range(len(phi)):
                fd = (gp[q] - gm[q]) / (2 * h)
                ana = ev.hessian[q][i]
                scale = max(1.0, abs(fd), abs(ana))
                worst = max(worst, abs(fd - ana) / scale)
        self.assertLess(worst, 1e-6)

    def test_reduces_to_legacy_all_susceptible_objective(self):
        """With susceptibility mass saturated at 1 the mixture score/loss
        must equal the original piecewise-exponential competing-risks
        objective (weighted sums vs weighted means handled explicitly)."""
        grid = Grid((1.0, 3.0, 8.0))
        rows = (Observation('x', 0.5, 2.0, 1),
                Observation('y', 1.0, 5.0, 0, 2.0),
                Observation('z', 0.0, 3.0, 2))
        log_rates = ((math.log(0.2), math.log(0.3)),
                     (math.log(0.25), math.log(0.35)),
                     (math.log(0.15), math.log(0.2)))
        p = 3
        X = ((0.1, 0.2, -0.1), (0.0, 0.3, 0.1), (-0.2, 0.0, 0.2))
        version = MixtureVersion(1, grid.ends, 2, 40.0, (0.0, 0.0, 0.0), log_rates)
        subs = build_subjects(rows, X, grid)
        ev = evaluate(subs, version.phi(), p, 3, 2)
        compiled = grid.compile(rows)
        legacy = legacy_evaluate(compiled, log_rates)
        wmass = 1.0 + 2.0 + 1.0  # weights of x, y, z
        self.assertAlmostEqual(ev.loss * wmass, legacy.loss, places=9)
        for b in range(3):
            for c in range(2):
                idx = 1 + p + b * 2 + c
                self.assertAlmostEqual(ev.grad[idx] * wmass,
                                       legacy.gradient[b][c], places=9)
        # feature scores vanish when every subject is a confirmed susceptible
        for j in range(p):
            self.assertLess(abs(ev.grad[1 + j]), 1e-9)
        self.assertLess(abs(ev.grad[0]), 1e-9)


class PosteriorAndDiagnostics(unittest.TestCase):
    def test_event_forces_full_susceptible_mass(self):
        scn = generate_scenario(seed=22, n=400, p=8, bins=16, causes=2)
        ver, rep = fit_mixture(scn.rows, scn.X, scn.grid, 2)
        self.assertTrue(rep['converged'])
        post = posteriors(ver, scn.rows, scn.X, scn.grid)
        by_id = {p.id: p for p in post}
        censor_q = []
        for o in scn.rows:
            p = by_id[o.id]
            if o.cause > 0:
                self.assertEqual(p.q, 1.0)
                self.assertEqual(p.non_susceptible, 0.0)
                self.assertGreaterEqual(p.q_entry, 0.0)
                self.assertLessEqual(p.q_entry, 1.0)
            else:
                censor_q.append(p.q)
                self.assertGreaterEqual(p.q, 0.0)
                self.assertLessEqual(p.q, 1.0)
                self.assertGreaterEqual(p.non_susceptible, 0.0)
        # The well-populated seed-22/400 fit stays away from saturation for
        # censored subjects: cutoff is never turned into a hard label.
        self.assertLess(max(censor_q), 1.0)
        self.assertGreater(min(censor_q), 0.0)

    def test_soft_posterior_uses_exit_not_cutoff_label(self):
        grid = Grid((1.0, 2.0, 4.0, 8.0))
        rows = (Observation('e', 0.0, 3.0, 1),
                Observation('c1', 0.0, 2.0, 0),
                Observation('c2', 0.0, 7.0, 0))
        X = ((0.0,) * 6,) * 3
        ver = MixtureVersion(0, grid.ends, 2, 0.0, (0.0,) * 6,
                             ((math.log(0.2), math.log(0.2)),) * 4)
        post = posteriors(ver, rows, X, grid)
        c1 = next(p for p in post if p.id == 'c1')
        c2 = next(p for p in post if p.id == 'c2')
        # Longer event-free follow-up lowers the susceptible posterior but
        # never hard-assigns non-susceptible.
        self.assertGreater(c1.q, c2.q)
        self.assertGreater(c2.q, 0.0)
        self.assertLess(c2.q, 1.0)
        self.assertAlmostEqual(c1.pi_feature, 0.5, places=12)

    def test_entry_selection_changes_composition(self):
        # Same exit/outcome, later entry means less pre-entry hazard observed
        # in the likelihood denominator; qE is the entry-conditioned mix.
        grid = Grid((1.0, 4.0, 8.0))
        rows_e0 = (Observation('a', 0.0, 5.0, 0),)
        rows_e2 = (Observation('a', 2.0, 5.0, 0),)
        X = ((0.0, 0.0, 0.0),)
        ver = MixtureVersion(0, grid.ends, 2, 0.0, (0.0,) * 3,
                             ((math.log(0.3), math.log(0.2)),) * 3)
        p0 = posteriors(ver, rows_e0, X, grid)[0]
        p2 = posteriors(ver, rows_e2, X, grid)[0]
        # entry at 0: qE = pi = 0.5; entry at 2 after positive hazard: qE < .5
        self.assertAlmostEqual(p0.q_entry, 0.5, places=12)
        self.assertLess(p2.q_entry, 0.5)
        # Finite-difference check of the intercept score at the delayed entry.
        subs = build_subjects(rows_e2, X, grid)
        phi = list(ver.phi())
        ev = evaluate(subs, tuple(phi), 3, 3, 2)
        h = 1e-6
        phi[0] += h
        lp = evaluate(subs, tuple(phi), 3, 3, 2).loss
        phi[0] -= 2 * h
        lm = evaluate(subs, tuple(phi), 3, 3, 2).loss
        self.assertAlmostEqual(ev.grad[0], (lp - lm) / (2 * h), places=6)

    def test_allocation_diagnostics_are_consistent(self):
        scn = small_scenario(seed=31, n=200)
        ver, _ = fit_mixture(scn.rows, scn.X, scn.grid, 2)
        post = posteriors(ver, scn.rows, scn.X, scn.grid)
        diag = allocation_diagnostics(ver, scn.rows, scn.X, scn.grid, post)
        self.assertEqual(diag['subjects'], 200)
        self.assertAlmostEqual(diag['expected_susceptible_mass'] +
                               diag['expected_non_susceptible_mass'],
                               diag['weight_mass'], places=12)
        self.assertEqual(sum(diag['posterior_histogram_deciles']), 200)
        self.assertEqual(diag['hard_assign_at_half']['susceptible'] +
                         diag['hard_assign_at_half']['non_susceptible'], 200)
        self.assertTrue(diag['event_subjects_have_full_susceptible_mass'])
        self.assertGreater(diag['mean_feature_susceptibility'], 0.0)
        self.assertLess(diag['mean_feature_susceptibility'], 1.0)


class WindowPrediction(unittest.TestCase):
    def test_mass_conservation_and_legacy_equivalence(self):
        scn = small_scenario(seed=41, n=60, p=6, bins=8)
        ver, _ = fit_mixture(scn.rows, scn.X, scn.grid, 2)
        local_windows = ((0.0, 2.0), (0.0, 4.0), (2.0, 6.0),
                         (4.0, 8.0), (0.0, 8.0), (1.0, 5.0))
        for a, b in local_windows:
            for x in (scn.X[0], scn.X[1], tuple(0.0 for _ in range(6))):
                r = predict_window(ver, scn.grid, a, b, x=x)
                total = r['survival'] + sum(r['incidence'])
                self.assertAlmostEqual(total, 1.0, places=12)
                self.assertGreaterEqual(r['survival'], 0.0)
                for v in r['incidence']:
                    self.assertGreaterEqual(v, 0.0)
        # saturated-susceptibility version must reproduce the legacy predictor
        grid = scn.grid
        log_rates = ver.log_rates
        sat = MixtureVersion(ver.version, grid.ends, 2, 40.0,
                             tuple(0.0 for _ in range(6)), log_rates)
        legacy_state = LegacyState(log_rates, ((0.0, 0.0),) * len(grid.ends))
        for a, b in ((0.0, 4.0), (2.0, 8.0), (0.0, 8.0)):
            new = predict_window(sat, grid, a, b, x=tuple(0.0 for _ in range(6)))
            old = legacy_predict(legacy_state, grid, a, b)
            self.assertAlmostEqual(new['survival'], old['survival'], places=10)
            for c in range(2):
                self.assertAlmostEqual(new['incidence'][c], old['incidence'][c], places=10)

    def test_lower_susceptibility_means_lower_window_events(self):
        grid = Grid(tuple(float(i) for i in range(1, 9)))
        rates = ((math.log(0.12), math.log(0.08)),) * 8
        hi = MixtureVersion(1, grid.ends, 2, 1.2, (0.0,) * 6, rates)
        lo = MixtureVersion(1, grid.ends, 2, -1.4, (0.0,) * 6, rates)
        x = tuple(0.0 for _ in range(6))
        rh = predict_window(hi, grid, 0.0, 8.0, x=x)
        rl = predict_window(lo, grid, 0.0, 8.0, x=x)
        self.assertGreater(sum(rh['incidence']), sum(rl['incidence']) + 0.05)
        self.assertLess(rh['survival'], rl['survival'])
        # conditional window starting after some event-free time also conserves
        r = predict_window(hi, grid, 3.0, 8.0, x=x)
        self.assertAlmostEqual(r['survival'] + sum(r['incidence']), 1.0, places=12)

    def test_posterior_gate_window(self):
        grid = Grid((1.0, 2.0, 4.0))
        ver = MixtureVersion(1, grid.ends, 2, 0.0, (0.0,) * 3,
                             ((math.log(0.2), math.log(0.1)),) * 3)
        r = predict_window(ver, grid, 1.0, 4.0, posterior=0.3)
        self.assertAlmostEqual(r['susceptible_mass'], 0.3, places=15)
        self.assertAlmostEqual(r['non_susceptible_mass'], 0.7, places=15)
        self.assertAlmostEqual(r['survival'] + sum(r['incidence']), 1.0, places=12)


class Checkpoint(unittest.TestCase):
    def test_roundtrip_and_tamper_detection(self):
        scn = small_scenario(seed=51, n=80)
        ver, _ = fit_mixture(scn.rows, scn.X, scn.grid, 2)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'mix.json')
            save_mixture(path, ver)
            restored = load_mixture(path)
            self.assertEqual(restored.fingerprint(), ver.fingerprint())
            self.assertEqual(restored.grid_ends, ver.grid_ends)
            self.assertEqual(restored.slopes, ver.slopes)
            self.assertEqual(restored.log_rates, ver.log_rates)
            import json
            with open(path) as f:
                env = json.load(f)
            env['payload']['intercept'] += 0.01
            with open(path, 'w') as f:
                json.dump(env, f)
            with self.assertRaises(ValueError):
                load_mixture(path)


class Seed22GeneratorContract(unittest.TestCase):
    def test_canonical_scenario_fixed(self):
        scn = generate_scenario(seed=22, n=800, p=8, bins=16, causes=2)
        self.assertEqual((scn.n, scn.p, scn.bins, scn.causes), (800, 8, 16, 2))
        self.assertEqual(scn.meta['event_count'], 388)
        self.assertEqual(scn.meta['censored_count'], 412)
        self.assertEqual(scn.meta['cause_counts'][1], 238)
        self.assertEqual(scn.meta['cause_counts'][2], 150)
        self.assertAlmostEqual(scn.meta['realized_mean_feature_susceptibility'],
                               0.674089429186953, places=12)
        # same seed + different eligibility intercept shares the feature columns
        low = generate_scenario(seed=22, n=800, p=8, bins=16, causes=2,
                               name='low', intercept=-1.1)
        self.assertEqual(low.columns.columns, scn.columns.columns)
        self.assertLess(low.meta['realized_mean_feature_susceptibility'],
                        scn.meta['realized_mean_feature_susceptibility'] - 0.3)


if __name__ == '__main__':
    unittest.main()
