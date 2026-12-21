from math import sqrt
from unittest import TestCase

import numpy as np
from scipy.stats import gstd

from matminer.featurizers.utils.stats import PropertyStats


class TestPropertyStats(TestCase):
    def setUp(self):
        self.sample_1 = [1] * 3
        self.sample_1_weights = [1] * 3
        self.sample_2 = [0.5, 1.5, 0]
        self.sample_2_weights = [2, 1, 0.5]

    def _run_test(self, statistic, sample_1, sample_1_weighted, sample_2, sample_2_weighted):
        """Run a test for a certain statistic against the two sample datasets

        Args:
            statistic: name of statistic
            sample_1: float, expected value for statistic of sample 1 without weights
            sample_1_weighted: float, expected value for statistic of sample 1 with weights
            sample_2: float, expected value for statistic of sample 2 without weights
            sample_2_weighted: float, expected value for statistic of sample 2 with weights
        """

        np.testing.assert_almost_equal(sample_1, PropertyStats.calc_stat(self.sample_1, statistic))
        np.testing.assert_almost_equal(
            sample_1_weighted,
            PropertyStats.calc_stat(self.sample_1, statistic, self.sample_1_weights),
        )
        np.testing.assert_almost_equal(sample_2, PropertyStats.calc_stat(self.sample_2, statistic))
        np.testing.assert_almost_equal(
            sample_2_weighted,
            PropertyStats.calc_stat(self.sample_2, statistic, self.sample_2_weights),
        )

    def test_minimum(self):
        self._run_test("minimum", 1, 1, 0, 0)

    def test_maximum(self):
        self._run_test("maximum", 1, 1, 1.5, 1.5)

    def test_range(self):
        self._run_test("range", 0, 0, 1.5, 1.5)

    def test_mean(self):
        self._run_test("mean", 1, 1, 2.0 / 3, 5.0 / 7)

    def test_avg_dev(self):
        self._run_test("avg_dev", 0, 0, 5.0 / 9, 0.448979592)

    def test_std_dev(self):
        self._run_test("std_dev", 0, 0, 0.623609564, 0.694365075)

    def test_std_dev_unequal_weights(self):
        # With two positive weights the corrected variance is (x - y)^2 / 2.
        for weights in ([1, 1e-18], [1e-18, 1], [1e200, 2e200], [1e-200, 2e-200]):
            with self.subTest(weights=weights):
                self.assertAlmostEqual(PropertyStats.std_dev([1, 3], weights), sqrt(2))

    def test_std_dev_large_integer_weights(self):
        weights = [1, 2, 3]
        expected = PropertyStats.std_dev([1, 4, 8], weights)
        scaled = np.array(weights, dtype=np.int64) * 10**10
        self.assertAlmostEqual(PropertyStats.std_dev([1, 4, 8], scaled), expected)

    def test_skewness(self):
        self._run_test("skewness", np.nan, 0, 0.38180177, 0.559451361)

    def test_kurtosis(self):
        self._run_test("kurtosis", np.nan, 0, 1.5, 1.9403292181)

    def test_mode(self):
        self._run_test("mode", 1, 1, 0, 0.5)

        # Additional tests
        self.assertAlmostEqual(0, PropertyStats.mode([0, 1, 2], [1, 1, 1]))

    def test_holder_mean(self):
        self._run_test("holder_mean::0", 1, 1, np.prod(self.sample_2), 0)

        self._run_test("holder_mean::1", 1, 1, 2.0 / 3, 5.0 / 7)
        self._run_test("holder_mean::2", 1, 1, sqrt(5.0 / 6), 0.88640526)

        # can't use run_test since it uses a sample with zero, which is not
        # allowed for Holder mean with -1
        self.assertAlmostEqual(PropertyStats.holder_mean([1, 1, 2], power=-1), 1.2, places=3)

        self.assertAlmostEqual(PropertyStats.holder_mean([1, 2], [2, 1], power=-1), 1.2, places=3)

    def test_geom_std_dev(self):
        # This is right. Yes, a list without variation has a geom_std_dev of 1
        self.assertAlmostEqual(1, PropertyStats.geom_std_dev([1, 1, 1]))

        # Harder case
        self.assertAlmostEqual(1.742896470, PropertyStats.geom_std_dev([0.5, 1.5, 1]))
        self.assertAlmostEqual(2.174581428, PropertyStats.geom_std_dev([0.5, 1.5, 1], weights=[2, 1, 0]))

    def test_geom_std_dev_reference(self):
        for data in ([0.5, 1.5, 1], np.exp([-1, 1])):
            for scale in (0.1, 1, 10):
                values = np.multiply(data, scale)
                with self.subTest(data=data, scale=scale):
                    self.assertAlmostEqual(PropertyStats.geom_std_dev(values), gstd(values, ddof=1))
                    self.assertAlmostEqual(
                        PropertyStats.geom_std_dev(values, np.ones(len(values))), gstd(values, ddof=1)
                    )

        for weights in ([2, 1, 0], [0.2, 0.1, 0], [1, 2, 3]):
            with self.subTest(weights=weights):
                values = np.array([0.5, 1.5, 1])
                expected = np.exp(np.sqrt(np.cov(np.log(values), aweights=weights, ddof=1)))
                self.assertAlmostEqual(PropertyStats.geom_std_dev(values, weights), expected)

    def test_quantile(self):
        self._run_test("quantile::0.5", 1, 1, 0.5, 0.5)
        self._run_test("quantile::0.3", 1, 1, 0.3, 0.3)
