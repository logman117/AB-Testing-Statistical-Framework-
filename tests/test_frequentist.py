"""Tests for frequentist statistical tests module."""

import pytest
import numpy as np
from scipy import stats
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.frequentist import (
    two_sample_ttest,
    chi_squared_test,
    z_test_proportions,
    mann_whitney_test,
)


class TestTwoSampleTTest:
    """Tests for two-sample t-test."""

    def test_ttest_returns_correct_structure(self):
        """Test that t-test returns all required fields."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = np.random.normal(105, 15, 100)

        result = two_sample_ttest(group_a, group_b)

        assert 't_statistic' in result
        assert 'p_value' in result
        assert 'significant' in result
        assert 'mean_a' in result
        assert 'mean_b' in result
        assert 'effect_size' in result

    def test_ttest_identical_groups_not_significant(self):
        """Test that identical groups show no significant difference."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = group_a.copy()

        result = two_sample_ttest(group_a, group_b)

        # Identical data should give NaN or very high p-value
        assert result['p_value'] >= 0.99 or np.isnan(result['p_value'])
        assert bool(result['significant']) == False or np.isnan(result['p_value'])

    def test_ttest_different_groups_significant(self):
        """Test that clearly different groups show significant difference."""
        np.random.seed(42)
        group_a = np.random.normal(100, 10, 500)
        group_b = np.random.normal(120, 10, 500)

        result = two_sample_ttest(group_a, group_b)

        assert result['p_value'] < 0.001  # Very clearly different
        assert bool(result['significant']) == True

    def test_ttest_matches_scipy_welch(self):
        """Test that results match scipy Welch's t-test."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = np.random.normal(105, 15, 100)

        result = two_sample_ttest(group_a, group_b, equal_var=False)
        scipy_result = stats.ttest_ind(group_a, group_b, equal_var=False)

        assert np.isclose(result['t_statistic'], scipy_result.statistic, rtol=1e-5)
        assert np.isclose(result['p_value'], scipy_result.pvalue, rtol=1e-5)

    def test_ttest_custom_alpha(self):
        """Test t-test with custom significance level."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = np.random.normal(103, 15, 100)

        result_05 = two_sample_ttest(group_a, group_b, alpha=0.05)
        result_01 = two_sample_ttest(group_a, group_b, alpha=0.01)

        # With stricter alpha, might not be significant
        assert result_05['p_value'] == result_01['p_value']


class TestChiSquaredTest:
    """Tests for chi-squared test."""

    def test_chi_squared_returns_correct_structure(self):
        """Test that chi-squared returns all required fields."""
        result = chi_squared_test(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        assert 'chi2_statistic' in result
        assert 'p_value' in result
        assert 'significant' in result
        assert 'conversion_rate_a' in result
        assert 'conversion_rate_b' in result
        assert 'relative_lift' in result

    def test_chi_squared_identical_rates_not_significant(self):
        """Test that identical conversion rates are not significant."""
        result = chi_squared_test(
            conversions_a=100, visitors_a=1000,
            conversions_b=100, visitors_b=1000
        )

        # With identical rates, p-value should be 1.0 or very high
        assert result['p_value'] >= 0.99
        assert bool(result['significant']) == False
        assert np.isclose(result['relative_lift'], 0.0, atol=1e-10)

    def test_chi_squared_large_difference_significant(self):
        """Test that large difference in rates is significant."""
        result = chi_squared_test(
            conversions_a=100, visitors_a=1000,
            conversions_b=200, visitors_b=1000
        )

        assert result['p_value'] < 0.001
        assert bool(result['significant']) == True
        assert np.isclose(result['relative_lift'], 100.0, rtol=1e-5)

    def test_chi_squared_conversion_rates_correct(self):
        """Test that conversion rates are calculated correctly."""
        result = chi_squared_test(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        assert result['conversion_rate_a'] == 0.12
        assert result['conversion_rate_b'] == 0.145

    def test_chi_squared_example_from_spec(self):
        """Test the example from the project specification."""
        # Control: 1000 visitors, 120 conversions (12%)
        # Treatment: 1000 visitors, 145 conversions (14.5%)
        result = chi_squared_test(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        assert result['conversion_rate_a'] == 0.12
        assert result['conversion_rate_b'] == 0.145
        # The 2.5% lift may or may not be significant with n=1000


class TestZTestProportions:
    """Tests for z-test for proportions."""

    def test_ztest_returns_correct_structure(self):
        """Test that z-test returns all required fields."""
        result = z_test_proportions(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        assert 'z_statistic' in result
        assert 'p_value' in result
        assert 'significant' in result
        assert 'confidence_interval' in result

    def test_ztest_identical_proportions_not_significant(self):
        """Test that identical proportions are not significant."""
        result = z_test_proportions(
            conversions_a=100, visitors_a=1000,
            conversions_b=100, visitors_b=1000
        )

        # Identical proportions should give p-value of 1.0
        assert result['p_value'] >= 0.99
        assert bool(result['significant']) == False

    def test_ztest_large_difference_significant(self):
        """Test that large difference in proportions is significant."""
        result = z_test_proportions(
            conversions_a=100, visitors_a=1000,
            conversions_b=200, visitors_b=1000
        )

        assert result['p_value'] < 0.001
        assert bool(result['significant']) == True

    def test_ztest_confidence_interval_contains_zero_for_no_difference(self):
        """Test that CI contains zero when no difference exists."""
        result = z_test_proportions(
            conversions_a=100, visitors_a=1000,
            conversions_b=100, visitors_b=1000
        )

        ci_lower, ci_upper = result['confidence_interval']
        # For identical proportions, CI should be symmetric around 0
        assert ci_lower <= 0 <= ci_upper


class TestMannWhitneyTest:
    """Tests for Mann-Whitney U test."""

    def test_mannwhitney_returns_correct_structure(self):
        """Test that Mann-Whitney returns all required fields."""
        np.random.seed(42)
        group_a = np.random.exponential(10, 100)
        group_b = np.random.exponential(12, 100)

        result = mann_whitney_test(group_a, group_b)

        assert 'u_statistic' in result
        assert 'p_value' in result
        assert 'significant' in result
        assert 'median_a' in result
        assert 'median_b' in result

    def test_mannwhitney_identical_groups_not_significant(self):
        """Test that identical groups show no significant difference."""
        np.random.seed(42)
        group_a = np.random.exponential(10, 100)
        group_b = group_a.copy()

        result = mann_whitney_test(group_a, group_b)

        # For identical data, p-value should be 1.0
        assert result['p_value'] >= 0.99
        assert bool(result['significant']) == False

    def test_mannwhitney_different_groups_significant(self):
        """Test that clearly different groups show significant difference."""
        np.random.seed(42)
        group_a = np.random.exponential(10, 500)
        group_b = np.random.exponential(25, 500)  # Larger difference

        result = mann_whitney_test(group_a, group_b)

        assert result['p_value'] < 0.001
        assert bool(result['significant']) == True

    def test_mannwhitney_matches_scipy(self):
        """Test that results match scipy implementation."""
        np.random.seed(42)
        group_a = np.random.exponential(10, 100)
        group_b = np.random.exponential(12, 100)

        result = mann_whitney_test(group_a, group_b)
        scipy_result = stats.mannwhitneyu(group_a, group_b, alternative='two-sided')

        assert np.isclose(result['u_statistic'], scipy_result.statistic, rtol=1e-5)
        assert np.isclose(result['p_value'], scipy_result.pvalue, rtol=1e-5)
