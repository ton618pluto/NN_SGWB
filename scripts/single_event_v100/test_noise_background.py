"""Numerical background checks; no GWpy or trained checkpoint required."""
import unittest
import numpy as np
import compare_noise_background as bg


class BackgroundChecks(unittest.TestCase):
    def test_shifted_windows_stay_in_heldout_data_and_avoid_event(self):
        for start in (300, 1300, 1800):
            end, train_end, half, edge, pad = start + 80, 700, 5, 30, 20
            centers = bg.background_windows(2048, start, end, train_end, half, edge, pad, 91)
            supports = [(start + c - half, end + c + half) for c in centers]
            for a, b in supports:
                self.assertGreaterEqual(a, train_end)
                self.assertLessEqual(b, 2048 - edge)
                self.assertTrue(b <= start - pad or a >= end + pad)
            self.assertTrue(all(a2 > b1 for (_, b1), (a2, _) in zip(supports, supports[1:])))
        with self.assertRaises(ValueError):
            bg.background_windows(2048, 300, 380, 700, 5, 30, 20, 20)

    def test_circular_lags_and_same_width_event_peak(self):
        network = np.zeros(100)
        network[99], network[41] = 6, 9
        peaks, offsets = bg.window_peaks(network, [0, 40], 2)
        np.testing.assert_array_equal(peaks, [6, 9])
        np.testing.assert_array_equal(offsets, [-1, 1])

    def test_exceedances_ties_and_zero_count(self):
        r = bg.summarize_background(3., [1., 2., 3., 4.], .25)
        self.assertEqual(r['background_ge_event'], 2)
        self.assertEqual(r['empirical_exceedance_fraction'], .5)
        self.assertEqual(r['background_threshold'], 4.)
        r = bg.summarize_background(10., [1., 2., 3., 4.], .25)
        self.assertEqual(r['empirical_exceedance_fraction'], 0.)
        self.assertEqual(r['plus_one_rank_fraction'], .2)
        self.assertTrue(r['event_above_threshold'])

    def test_two_detector_background_scaling_and_event_gain(self):
        fs, n = 256., 65536
        t = np.arange(n) / fs - 120.
        h = np.exp(-(t / .25) ** 2) * np.cos(2 * np.pi * 50 * t)
        rng = np.random.default_rng(62)
        net = {case: [np.zeros(n), np.zeros(n)] for case in ('original', 'reduced_noise')}
        for detector in range(2):
            template = np.roll(h, detector * 2)
            noise = rng.normal(size=n)
            pf, psd, _ = bg.snr.estimate_psd(noise, fs, [(4096, 24576)])
            for case, alpha in [('original', 1.), ('reduced_noise', .1)]:
                for j, data in enumerate([alpha * noise, template + alpha * noise]):
                    rho, _ = bg.snr.matched_filter(template, data, fs, pf, psd * alpha**2, 20, 100)
                    net[case][j] += abs(rho)**2
        np.testing.assert_allclose(net['original'][0], net['reduced_noise'][0], atol=1e-10)
        self.assertGreater(net['reduced_noise'][1][0], net['original'][1][0])


if __name__ == '__main__':
    unittest.main()
