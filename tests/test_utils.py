"""Tests for utility functions module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils import (
    cohens_d,
    relative_lift,
    confidence_interval,
    ABTestResult,
    recommendation_engine,
)


class TestCohensD:
    """Tests for Cohen's d effect size."""

    def test_cohens_d_identical_groups_zero(self):
        """Test that identical groups have Cohen's d of 0."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = group_a.copy()

        d = cohens_d(group_a, group_b)

        assert d == 0.0

    def test_cohens_d_returns_float(self):
        """Test that Cohen's d returns a float."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = np.random.normal(105, 15, 100)

        d = cohens_d(group_a, group_b)

        assert isinstance(d, float)

    def test_cohens_d_magnitude(self):
        """Test Cohen's d interpretation thresholds."""
        np.random.seed(42)

        # Small effect (d ~ 0.2)
        group_a = np.random.normal(100, 15, 1000)
        group_b = np.random.normal(103, 15, 1000)  # 3 unit difference, sd=15

        d_small = cohens_d(group_a, group_b)
        assert 0.1 < abs(d_small) < 0.4  # Small effect range

        # Large effect (d ~ 0.8+)
        group_c = np.random.normal(100, 15, 1000)
        group_d = np.random.normal(115, 15, 1000)  # 15 unit difference

        d_large = cohens_d(group_c, group_d)
        assert abs(d_large) > 0.6  # Large effect

    def test_cohens_d_symmetric(self):
        """Test that Cohen's d is symmetric (up to sign)."""
        np.random.seed(42)
        group_a = np.random.normal(100, 15, 100)
        group_b = np.random.normal(105, 15, 100)

        d_ab = cohens_d(group_a, group_b)
        d_ba = cohens_d(group_b, group_a)

        assert np.isclose(d_ab, -d_ba, rtol=1e-5)


class TestRelativeLift:
    """Tests for relative lift calculation."""

    def test_relative_lift_zero_for_equal(self):
        """Test that equal values have 0% lift."""
        lift = relative_lift(baseline=0.10, treatment=0.10)

        assert np.isclose(lift, 0.0, atol=1e-10)

    def test_relative_lift_positive(self):
        """Test positive lift calculation."""
        # 10% -> 12% is a 20% relative lift
        lift = relative_lift(baseline=0.10, treatment=0.12)

        assert np.isclose(lift, 20.0, rtol=1e-5)

    def test_relative_lift_negative(self):
        """Test negative lift calculation."""
        # 10% -> 8% is a -20% relative lift
        lift = relative_lift(baseline=0.10, treatment=0.08)

        assert np.isclose(lift, -20.0, rtol=1e-5)

    def test_relative_lift_large_improvement(self):
        """Test large improvement lift."""
        # 10% -> 20% is a 100% relative lift
        lift = relative_lift(baseline=0.10, treatment=0.20)

        assert np.isclose(lift, 100.0, rtol=1e-5)

    def test_relative_lift_handles_zero_baseline(self):
        """Test lift calculation with zero baseline."""
        lift = relative_lift(baseline=0.0, treatment=0.10)

        # Should return infinity or a large number
        assert lift == float('inf') or lift > 1000


class TestConfidenceInterval:
    """Tests for confidence interval calculation."""

    def test_confidence_interval_returns_tuple(self):
        """Test that CI returns lower and upper bounds."""
        ci = confidence_interval(
            conversions=100, visitors=1000, confidence=0.95
        )

        assert isinstance(ci, tuple)
        assert len(ci) == 2
        assert ci[0] < ci[1]

    def test_confidence_interval_contains_point_estimate(self):
        """Test that CI contains the point estimate."""
        conversions = 100
        visitors = 1000
        point_estimate = conversions / visitors

        ci = confidence_interval(conversions=conversions, visitors=visitors)

        assert ci[0] <= point_estimate <= ci[1]

    def test_confidence_interval_wider_with_less_data(self):
        """Test that CI is wider with less data."""
        ci_small = confidence_interval(conversions=10, visitors=100)
        ci_large = confidence_interval(conversions=100, visitors=1000)

        width_small = ci_small[1] - ci_small[0]
        width_large = ci_large[1] - ci_large[0]

        assert width_small > width_large

    def test_confidence_interval_99_wider_than_95(self):
        """Test that 99% CI is wider than 95% CI."""
        ci_95 = confidence_interval(conversions=100, visitors=1000, confidence=0.95)
        ci_99 = confidence_interval(conversions=100, visitors=1000, confidence=0.99)

        width_95 = ci_95[1] - ci_95[0]
        width_99 = ci_99[1] - ci_99[0]

        assert width_99 > width_95

    def test_confidence_interval_bounds_valid(self):
        """Test that CI bounds are within [0, 1]."""
        ci = confidence_interval(conversions=100, visitors=1000)

        assert ci[0] >= 0
        assert ci[1] <= 1


class TestABTestResult:
    """Tests for ABTestResult dataclass."""

    def test_abtest_result_creation(self):
        """Test that ABTestResult can be created."""
        result = ABTestResult(
            conversion_rate_a=0.10,
            conversion_rate_b=0.12,
            relative_lift=20.0,
            p_value=0.03,
            confidence_interval_a=(0.08, 0.12),
            confidence_interval_b=(0.10, 0.14),
            is_significant=True,
            recommendation="Choose B",
            bayesian_probability=0.95
        )

        assert result.conversion_rate_a == 0.10
        assert result.is_significant is True
        assert result.recommendation == "Choose B"

    def test_abtest_result_has_all_fields(self):
        """Test that ABTestResult has all expected fields."""
        result = ABTestResult(
            conversion_rate_a=0.10,
            conversion_rate_b=0.12,
            relative_lift=20.0,
            p_value=0.03,
            confidence_interval_a=(0.08, 0.12),
            confidence_interval_b=(0.10, 0.14),
            is_significant=True,
            recommendation="Choose B",
            bayesian_probability=0.95
        )

        assert hasattr(result, 'conversion_rate_a')
        assert hasattr(result, 'conversion_rate_b')
        assert hasattr(result, 'relative_lift')
        assert hasattr(result, 'p_value')
        assert hasattr(result, 'confidence_interval_a')
        assert hasattr(result, 'confidence_interval_b')
        assert hasattr(result, 'is_significant')
        assert hasattr(result, 'recommendation')
        assert hasattr(result, 'bayesian_probability')


class TestRecommendationEngine:
    """Tests for recommendation engine."""

    def test_recommendation_choose_b_significant(self):
        """Test recommendation when B is significantly better."""
        recommendation = recommendation_engine(
            p_value=0.01,
            bayesian_prob=0.98,
            relative_lift=25.0,
            sample_size=2000,
            min_sample_size=1000
        )

        # Check that recommendation contains "B" and indicates positive action
        assert "B" in recommendation or "b" in recommendation.lower()
        assert "significant" in recommendation.lower() or "choose" in recommendation.lower()

    def test_recommendation_choose_a_significant(self):
        """Test recommendation when A is significantly better."""
        recommendation = recommendation_engine(
            p_value=0.01,
            bayesian_prob=0.02,  # Low prob means A is better
            relative_lift=-25.0,
            sample_size=2000,
            min_sample_size=1000
        )

        # Check that recommendation mentions A or indicates B is worse
        assert "A" in recommendation or "worse" in recommendation.lower()

    def test_recommendation_need_more_data(self):
        """Test recommendation when more data is needed."""
        recommendation = recommendation_engine(
            p_value=0.15,
            bayesian_prob=0.60,
            relative_lift=5.0,
            sample_size=500,
            min_sample_size=1000
        )

        assert "more data" in recommendation.lower() or "insufficient" in recommendation.lower()

    def test_recommendation_inconclusive(self):
        """Test recommendation when results are inconclusive."""
        recommendation = recommendation_engine(
            p_value=0.45,
            bayesian_prob=0.52,
            relative_lift=1.0,
            sample_size=5000,
            min_sample_size=1000
        )

        # Should mention inconclusive, no difference, or need more data
        lower = recommendation.lower()
        assert "inconclusive" in lower or "no" in lower or "more data" in lower or "either" in lower


class TestUtilsIntegration:
    """Integration tests for utility functions."""

    def test_full_analysis_workflow(self):
        """Test complete workflow using utils."""
        # Simulate A/B test data
        np.random.seed(42)

        conversions_a = 120
        visitors_a = 1000
        conversions_b = 145
        visitors_b = 1000

        # Calculate metrics
        rate_a = conversions_a / visitors_a
        rate_b = conversions_b / visitors_b

        lift = relative_lift(baseline=rate_a, treatment=rate_b)
        ci_a = confidence_interval(conversions_a, visitors_a)
        ci_b = confidence_interval(conversions_b, visitors_b)

        # Create result object
        result = ABTestResult(
            conversion_rate_a=rate_a,
            conversion_rate_b=rate_b,
            relative_lift=lift,
            p_value=0.05,  # Placeholder
            confidence_interval_a=ci_a,
            confidence_interval_b=ci_b,
            is_significant=True,
            recommendation="Choose B",
            bayesian_probability=0.90
        )

        # Verify
        assert result.conversion_rate_a == 0.12
        assert result.conversion_rate_b == 0.145
        assert np.isclose(result.relative_lift, 20.83, atol=0.1)
