"""Numerical checks without GWpy, model weights or scientific data files."""
import unittest
import numpy as np
import compare_event_snrs as snr


class MatchedFilterChecks(unittest.TestCase):
    def setUp(self):
        self.fs = 256.
        self.n = 65536
        self.t = np.arange(self.n)/self.fs
        center = self.n/(2*self.fs)
        self.h = np.exp(-((self.t-center)/.3)**2)*np.cos(2*np.pi*50*(self.t-center))
        self.f = np.fft.rfftfreq(self.n, 1/self.fs)
        self.psd = np.full(len(self.f), 2/self.fs)

    def test_exact_injection_and_time_shift(self):
        rho, norm = snr.matched_filter(self.h, self.h, self.fs, self.f, self.psd, 20., 100.)
        self.assertAlmostEqual(rho[0].real, norm, places=10)
        self.assertAlmostEqual(rho[0].imag, 0., places=10)
        shifted, _ = snr.matched_filter(self.h, np.roll(self.h, 7), self.fs,
                                         self.f, self.psd, 20., 100.)
        self.assertEqual(int(np.argmax(abs(shifted))), 7)

    def test_noise_scaling_and_template_normalization(self):
        noise = np.random.default_rng(12).normal(size=self.n)
        rho, norm = snr.matched_filter(self.h, self.h+noise, self.fs,
                                      self.f, self.psd, 20., 100.)
        reduced, reduced_norm = snr.matched_filter(self.h, self.h+.1*noise, self.fs,
                                                   self.f, .01*self.psd, 20., 100.)
        self.assertAlmostEqual(reduced_norm/norm, 10., places=10)
        self.assertAlmostEqual(abs((reduced[0]-rho[0])-9*norm), 0., places=9)
        scaled_template, _ = snr.matched_filter(3*self.h, self.h+noise, self.fs,
                                               self.f, self.psd, 20., 100.)
        np.testing.assert_allclose(scaled_template, rho, atol=1e-12)

    def test_offsource_psd(self):
        noise = np.random.default_rng(42).normal(size=self.n)
        a, b = int(120*self.fs), int(136*self.fs)
        regions = snr.offsource_regions(self.n, self.fs, a, b)
        self.assertTrue(all(end <= a or start >= b for start, end in regions))
        f, psd, count = snr.estimate_psd(noise, self.fs, regions)
        _, reduced, count2 = snr.estimate_psd(.1*noise, self.fs, regions)
        self.assertGreaterEqual(count, 8)
        self.assertEqual(count, count2)
        np.testing.assert_allclose(reduced, .01*psd, rtol=1e-12)
        self.assertLess(abs(np.trapz(psd, f)-1.), .05)


if __name__ == '__main__':
    unittest.main()
