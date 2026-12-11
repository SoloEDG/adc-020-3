import unittest
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from survival.mixture import (
    build_subjects, initial_phi, evaluate, fit_mixture, probability_vector,
    posteriors, save_mixture, load_mixture,
)
from survival.features import FeatureColumns
from survival.distributed import (
    DistributedMixtureTrainer, OwnerFailure, ALLOWED_KINDS,
)
from survival.scenario import generate_scenario


class PartitionContract(unittest.TestCase):
    def test_partition_covers_columns_without_overlap(self):
        scn = generate_scenario(seed=5, n=40, p=8, bins=6, causes=2)
        for owners in (1, 2, 3, 4, 8):
            groups = scn.columns.partition(owners)
            self.assertEqual(len(groups), owners)
            indices = [j for g in groups for j in g.indices]
            self.assertEqual(sorted(indices), list(range(8)))
            for g in groups:
                self.assertEqual(g.n, 40)
                self.assertEqual(g.width, len(g.indices))

    def test_owner_local_partial_is_linear(self):
        cols = FeatureColumns(('s0', 's1'),
                              ((1.0, 2.0), (3.0, 4.0), (5.0, 6.0)))
        g = cols.group((0, 2))
        u = g.partial_linear((0.5, -1.0))
        # 0.5*x0 - 1.0*x2 per subject
        self.assertAlmostEqual(u[0], 0.5 * 1.0 - 1.0 * 5.0, places=12)
        self.assertAlmostEqual(u[1], 0.5 * 2.0 - 1.0 * 6.0, places=12)
        gb = g.local_gradient((1.0, 1.0))
        self.assertAlmostEqual(gb[0], 1.0 + 2.0, places=12)
        self.assertAlmostEqual(gb[1], 5.0 + 6.0, places=12)


class DistributedProtocol(unittest.TestCase):
    def test_distributed_gradient_matches_central(self):
        scn = generate_scenario(seed=77, n=120, p=8, bins=16, causes=2)
        rows, X, grid = scn.rows, scn.X, scn.grid
        subs = build_subjects(rows, X, grid)
        p, j, k = 8, 16, 2
        phi = initial_phi(subs, p, j, k)
        # perturb so beta slices are non-zero
        phi[1:1 + p] = [0.1 * (i - 3.5) for i in range(p)]
        wmass = math.fsum(s.weight for s in subs)
        central = evaluate(subs, tuple(phi), p, j, k)
        groups = scn.columns.partition(2)
        with DistributedMixtureTrainer(groups, grid, 2, start_method='fork',
                                      audit=True, rpc_timeout=120) as tr:
            loss, grad = tr._distributed_gradient(tuple(phi), subs, wmass)
            self.assertAlmostEqual(loss, central.loss, places=11)
            self.assertEqual(len(grad), len(central.grad))
            worst = max(abs(a - b) for a, b in zip(grad, central.grad))
            self.assertLess(worst, 1e-10)
            # only the allowed intermediate protocol kinds were sent
            sent = {k for _s, d, k, _sh in tr.message_log if d == 'out'}
            self.assertTrue(sent <= ALLOWED_KINDS, sent - ALLOWED_KINDS)
            self.assertIn('partial', sent)
            self.assertIn('scores', sent)

    def test_spawn_context_also_runs(self):
        scn = generate_scenario(seed=78, n=60, p=8, bins=8, causes=2)
        groups = scn.columns.partition(4)
        with DistributedMixtureTrainer(groups, scn.grid, 2, start_method='spawn',
                                      rpc_timeout=180) as tr:
            self.assertEqual(len(tr.owner_pids), 4)
            ver, rep = tr.fit(scn.rows, gtol=1e-7, maxiter=300)
            self.assertTrue(rep['converged'], rep['reason'])
            bundle = tr.pipeline(scn.rows)
            self.assertEqual(len(bundle['posteriors']), 60)
            self.assertTrue(all(p.q == 1.0 for p in bundle['posteriors'] if p.cause > 0))


class Seed22DistributedAgreement(unittest.TestCase):
    def test_distributed_matches_high_precision_reference_within_1e8(self):
        scn = generate_scenario(seed=22, n=800, p=8, bins=16, causes=2)
        rows, X, grid = scn.rows, scn.X, scn.grid
        ref_ver, ref_rep = fit_mixture(rows, X, grid, 2, optimizer='bfgs',
                                      gtol=1e-11, maxiter=1000, polish=True)
        self.assertTrue(ref_rep['converged'])
        ref_vec = probability_vector(ref_ver, grid, rows, X)
        groups = scn.columns.partition(2)
        with DistributedMixtureTrainer(groups, grid, 2, start_method='fork',
                                      rpc_timeout=300) as tr:
            dver, drep = tr.fit(rows, gtol=1e-11, maxiter=600)
            self.assertTrue(drep['converged'], drep.get('reason'))
            bundle = tr.pipeline(rows)
            dvec = bundle['check_vector']
            published_fp = tr.published.fingerprint()
        self.assertEqual(len(dvec), len(ref_vec))
        err = max(abs(a - b) for a, b in zip(ref_vec, dvec))
        self.assertLessEqual(err, 1e-8, 'probability error %.3e exceeds 1e-8' % err)
        diag = bundle['diagnostics']
        self.assertTrue(diag['event_subjects_have_full_susceptible_mass'])
        self.assertEqual(diag['subjects'], 800)
        # the returned version is exactly the atomically published complete
        # model that both susceptibility and cause-risk outputs use
        self.assertEqual(dver.fingerprint(), published_fp)


class TwoPopulations(unittest.TestCase):
    def test_same_risk_process_different_susceptibility(self):
        hi = generate_scenario(seed=22, n=320, p=8, bins=16, causes=2,
                              name='hi', intercept=0.9)
        lo = generate_scenario(seed=22, n=320, p=8, bins=16, causes=2,
                              name='lo', intercept=-1.1)
        # same seed/n => identical fixed feature columns
        self.assertEqual(hi.columns.columns, lo.columns.columns)
        with DistributedMixtureTrainer(hi.columns.partition(2), hi.grid, 2,
                                      start_method='fork', rpc_timeout=300) as tr:
            hv, hr = tr.fit(hi.rows, gtol=1e-9, maxiter=600)
            hb = tr.pipeline(hi.rows)
            lv, lr = tr.fit(lo.rows, gtol=1e-9, maxiter=600)
            lb = tr.pipeline(lo.rows)
            self.assertTrue(hr['converged'] and lr['converged'])
        hd, ld = hb['diagnostics'], lb['diagnostics']
        self.assertGreater(hd['mean_posterior_susceptible'] -
                           ld['mean_posterior_susceptible'], 0.05)
        hw = next(w for w in hb['windows'] if w['start'] == 0.0 and w['stop'] == 16.0)
        lw = next(w for w in lb['windows'] if w['start'] == 0.0 and w['stop'] == 16.0)
        h_evt = sum(hw['incidence'])
        l_evt = sum(lw['incidence'])
        self.assertGreater(h_evt - l_evt, 0.02)
        self.assertGreater(sum(hw['expected_events']) - sum(lw['expected_events']), 5)
        # event subjects are exactly susceptible in both groups
        self.assertTrue(hd['event_subjects_have_full_susceptible_mass'])
        self.assertTrue(ld['event_subjects_have_full_susceptible_mass'])
        # posterior output and window output are distinct artifacts
        self.assertIsNot(hb['posteriors'], hb['windows'])
        self.assertEqual(len(hb['posteriors']), 320)
        self.assertEqual(len(hb['windows']), 8)
        # substituting the posterior mean for the window event quantity must
        # not be treated as the same number
        self.assertNotAlmostEqual(hd['mean_posterior_susceptible'], h_evt, places=3)


class FailureAtomicity(unittest.TestCase):
    def _small(self):
        return generate_scenario(seed=91, n=120, p=8, bins=12, causes=2)

    def test_commit_failure_keeps_previous_version(self):
        scn = self._small()
        groups = scn.columns.partition(2)
        with DistributedMixtureTrainer(groups, scn.grid, 2, start_method='fork',
                                      rpc_timeout=120) as good:
            v1, rep = good.fit(scn.rows, gtol=1e-7, maxiter=300)
            self.assertTrue(rep['converged'])
            good_fp = good.published.fingerprint()
        # Second trainer: owner 0 injects failure on its 2nd commit, i.e. the
        # candidate commit after the baseline commit has succeeded.
        faults = {0: {'fail_commit': True, 'commit_fail_at': 2}}
        tr = DistributedMixtureTrainer(scn.columns.partition(2), scn.grid, 2,
                                      start_method='fork', faults=faults,
                                      rpc_timeout=120)
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, 'must-not-exist.json')
            with self.assertRaises(OwnerFailure):
                try:
                    tr.fit(scn.rows, gtol=1e-6, maxiter=300)
                    # A correct orchestration only checkpoints after a
                    # successful publish; reaching here means the gate failed.
                    save_mixture(ckpt, tr.published)
                finally:
                    tr.close()
            self.assertFalse(os.path.exists(ckpt))
        # The coordinator still holds the baseline (version 0, canonical init,
        # zero slopes) -- the converged candidate was never published.
        self.assertIsNotNone(tr.published)
        self.assertEqual(tr.published.version, 0)
        self.assertTrue(all(b == 0.0 for b in tr.published.slopes))
        self.assertNotEqual(tr.published.fingerprint(), good_fp)

    def test_owner_failure_during_fit_aborts_without_publish(self):
        scn = self._small()
        faults = {1: {'fail_partial': True}}
        tr = DistributedMixtureTrainer(scn.columns.partition(2), scn.grid, 2,
                                      start_method='fork', faults=faults,
                                      rpc_timeout=120)
        try:
            with self.assertRaises(OwnerFailure):
                tr.fit(scn.rows, gtol=1e-6, maxiter=300)
            # baseline was committed before optimization; it remains the
            # complete published version and no candidate replaced it.
            self.assertIsNotNone(tr.published)
            self.assertEqual(tr.published.version, 0)
        finally:
            tr.close()

    def test_owner_crash_detected(self):
        scn = self._small()
        # kill the first owner process externally after startup
        tr = DistributedMixtureTrainer(scn.columns.partition(2), scn.grid, 2,
                                      start_method='fork', rpc_timeout=120)
        try:
            tr._procs[0].kill()
            tr._procs[0].join(timeout=10)
            with self.assertRaises(OwnerFailure):
                tr.ping_all()
        finally:
            tr.close()

    def test_nonconvergence_publishes_nothing_new(self):
        from survival.optim import OptimizationNotConverged
        scn = self._small()
        tr = DistributedMixtureTrainer(scn.columns.partition(2), scn.grid, 2,
                                      start_method='fork', rpc_timeout=120)
        try:
            # One BFGS iteration cannot meet the tight contract: the solve
            # must refuse to publish a candidate.
            with self.assertRaises(OptimizationNotConverged):
                tr.fit(scn.rows, gtol=1e-12, maxiter=1)
            # Only the canonical baseline version (zero slopes) is published.
            self.assertIsNotNone(tr.published)
            self.assertEqual(tr.published.version, 0)
            self.assertTrue(all(b == 0.0 for b in tr.published.slopes))
        finally:
            tr.close()


if __name__ == '__main__':
    unittest.main()
