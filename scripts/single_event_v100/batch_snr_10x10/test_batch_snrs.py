"""Numerical checks without GWFAST, Bilby, GWF files or model inference."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run_batch_snrs as batch


class BatchChecks(unittest.TestCase):
    def test_replenish_candidates_with_same_hyperparameters_and_cache(self):
        from types import SimpleNamespace
        calls = []
        def sample(**kwargs):
            calls.append(kwargs)
            folder = Path(kwargs['output_dir'])
            folder.mkdir(parents=True)
            data = {k: np.ones(2) for k in batch.select.FIELDS}
            data.update(tc=np.array([100., 200.]), m1=np.array([20., 30.]),
                        m2=np.array([10., 15.]), z=np.zeros(2), dL=np.full(2, 500.))
            np.savez(folder/'CBC_params_example00000.npz', **data)
        with tempfile.TemporaryDirectory() as temp, patch.object(batch, 'EVENTS_PER_POPULATION', 3), \
                patch.object(batch, 'physical_bounds', return_value=(100, 200)), \
                patch.object(batch.select, 'frequency_domain_snrs',
                             side_effect=lambda network, p: {'snr_network': p['mass_1']/10}):
            folder = Path(temp)
            cbc = SimpleNamespace(run_parameter_sampling_seconds_no_snr_cut=sample)
            ranked = batch.rank_population(0, {'alpha_z': 2.1}, folder, None, cbc)
            self.assertEqual(len(calls), 2)
            self.assertTrue(all(c['alpha_z'] == 2.1 for c in calls))
            self.assertNotEqual(calls[0]['seed'], calls[1]['seed'])
            self.assertEqual([c['selection_snr'] for c in ranked], [3., 3., 2., 2.])
            self.assertEqual(batch.rank_population(0, {'alpha_z': 2.1}, folder, None, cbc), ranked)
            self.assertEqual(len(calls), 2)

    def test_candidates_cap_ties_and_exclusions(self):
        def c(snr, index, status='ok'):
            return dict(selection_snr=snr, pool=0, event_index=index, status=status)
        candidates = [c(12.01, 0), c(12., 1), c(4., 2), c(12., 3), c(None, 4, 'error')]
        self.assertEqual([r['event_index'] for r in batch.eligible_candidates(candidates)], [1, 3, 2])

    def test_detector_masses_and_absolute_time(self):
        p = batch.parameters_from_event(dict(m1=20., m2=10., z=1., dL=500., psi=.1,
            phi_c=.2, tc=300., ra=1., dec=.3, iota=.4))
        self.assertEqual(p['mass_1'], 40.)
        self.assertEqual(p['mass_2'], 20.)
        self.assertEqual(p['geocent_time'], batch.START_TIME + 300.)

    def test_manual_output_matches_identical_model_output(self):
        fs, n = 256., 65536
        t = np.arange(n) / fs - 120.
        h = np.exp(-(t/.3)**2) * np.cos(2*np.pi*50*t)
        signal = np.stack([h, np.roll(.7*h, 2)])
        noise = np.random.default_rng(42).normal(size=signal.shape)
        result, diagnostics = batch.measure_snrs(signal, noise, signal+.1*noise, fs,
                                               [int(116*fs), int(124*fs)], 20., 100.)
        self.assertAlmostEqual(result['snr_manual'], result['snr_model'], places=10)
        self.assertGreater(result['snr_manual'], result['snr_original'])
        self.assertAlmostEqual(diagnostics['manual_H1']['template_norm'] /
                               diagnostics['original_H1']['template_norm'], 10., delta=.3)
        self.assertEqual(result['lag_manual_seconds'], result['lag_model_seconds'])

    def test_tables_partial_complete_and_atomic_json(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(batch, 'RUN_ROOT', Path(temp)):
            row = dict(population=0, event_rank=1, snr_original=3., snr_manual=30., snr_model=2.,
                model_over_original=2/3, manual_over_original=10., selection_snr_gwfast=3.1,
                pool=0, event_index=4, noise_seed=42,
                lag_original_seconds=0., lag_manual_seconds=0., lag_model_seconds=0.)
            batch.update_tables([row], 2)
            import json
            summary = json.loads((Path(temp)/'summary.json').read_text())
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['model_snr_above_original_count'], 0)
            batch.update_tables([row], 1)
            self.assertTrue(json.loads((Path(temp)/'summary.json').read_text())['complete'])
            self.assertTrue((Path(temp)/'snr_results.csv').read_text(encoding='utf-8-sig').startswith('population,event_rank,snr_original,snr_manual,snr_model'))
            self.assertFalse(list(Path(temp).glob('*.tmp')))


if __name__ == '__main__':
    unittest.main()
