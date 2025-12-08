"""Tests for power analysis module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.power_analysis import (
    sample_size_calculator,
    minimum_detectable_effect,
    statistical_power,
)


class TestSampleSizeCalculator:
    """Tests for sample size calculator."""

    def test_sample_size_returns_positive_integer(self):
        """Test that sample size is a positive integer."""
        n = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.05
        )

        assert isinstance(n, int)
        assert n > 0

    def test_sample_size_increases_with_smaller_effect(self):
        """Test that smaller effects require larger samples."""
        n_large_effect = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.05,
            power=0.80,
            alpha=0.05
        )

        n_small_effect = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.01,
            power=0.80,
            alpha=0.05
        )

        assert n_small_effect > n_large_effect

    def test_sample_size_increases_with_higher_power(self):
        """Test that higher power requires larger samples."""
        n_low_power = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.05
        )

        n_high_power = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.95,
            alpha=0.05
        )

        assert n_high_power > n_low_power

    def test_sample_size_increases_with_lower_alpha(self):
        """Test that lower alpha (stricter) requires larger samples."""
        n_high_alpha = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.10
        )

        n_low_alpha = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.01
        )

        assert n_low_alpha > n_high_alpha

    def test_sample_size_reasonable_for_typical_scenario(self):
        """Test sample size is reasonable for typical A/B test."""
        # Baseline 10%, want to detect 2% absolute lift (20% relative)
        n = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.05
        )

        # Should be in range of thousands (typical for A/B tests)
        assert 1000 < n < 20000


class TestMinimumDetectableEffect:
    """Tests for minimum detectable effect calculator."""

    def test_mde_returns_positive_value(self):
        """Test that MDE is positive."""
        mde = minimum_detectable_effect(
            sample_size=1000,
            baseline_rate=0.10,
            power=0.80,
            alpha=0.05
        )

        assert mde > 0

    def test_mde_decreases_with_larger_sample(self):
        """Test that larger samples allow detecting smaller effects."""
        mde_small_sample = minimum_detectable_effect(
            sample_size=1000,
            baseline_rate=0.10,
            power=0.80,
            alpha=0.05
        )

        mde_large_sample = minimum_detectable_effect(
            sample_size=10000,
            baseline_rate=0.10,
            power=0.80,
            alpha=0.05
        )

        assert mde_large_sample < mde_small_sample

    def test_mde_smaller_than_baseline(self):
        """Test that MDE is smaller than baseline rate."""
        mde = minimum_detectable_effect(
            sample_size=5000,
            baseline_rate=0.10,
            power=0.80,
            alpha=0.05
        )

        assert mde < 0.10

    def test_mde_increases_with_higher_power(self):
        """Test that higher power requirement increases MDE."""
        mde_low_power = minimum_detectable_effect(
            sample_size=1000,
            baseline_rate=0.10,
            power=0.80,
            alpha=0.05
        )

        mde_high_power = minimum_detectable_effect(
            sample_size=1000,
            baseline_rate=0.10,
            power=0.95,
            alpha=0.05
        )

        assert mde_high_power > mde_low_power


class TestStatisticalPower:
    """Tests for statistical power calculator."""

    def test_power_returns_valid_range(self):
        """Test that power is between 0 and 1."""
        power = statistical_power(
            sample_size=1000,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.05
        )

        assert 0 <= power <= 1

    def test_power_increases_with_sample_size(self):
        """Test that power increases with larger samples."""
        power_small = statistical_power(
            sample_size=500,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.05
        )

        power_large = statistical_power(
            sample_size=5000,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.05
        )

        assert power_large > power_small

    def test_power_increases_with_effect_size(self):
        """Test that power increases with larger effect size."""
        power_small_effect = statistical_power(
            sample_size=1000,
            baseline_rate=0.10,
            effect_size=0.01,
            alpha=0.05
        )

        power_large_effect = statistical_power(
            sample_size=1000,
            baseline_rate=0.10,
            effect_size=0.05,
            alpha=0.05
        )

        assert power_large_effect > power_small_effect

    def test_power_decreases_with_lower_alpha(self):
        """Test that power decreases with stricter alpha."""
        power_high_alpha = statistical_power(
            sample_size=1000,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.10
        )

        power_low_alpha = statistical_power(
            sample_size=1000,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.01
        )

        assert power_high_alpha > power_low_alpha

    def test_power_is_80_for_correctly_sized_experiment(self):
        """Test that power is ~80% when sample size is calculated for 80% power."""
        n = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.05
        )

        calculated_power = statistical_power(
            sample_size=n,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.05
        )

        assert np.isclose(calculated_power, 0.80, atol=0.02)


class TestPowerAnalysisConsistency:
    """Tests for consistency between power analysis functions."""

    def test_sample_size_and_mde_inverse_relationship(self):
        """Test that sample_size and MDE are consistent."""
        # Calculate sample size for a given MDE
        n = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.05
        )

        # Calculate MDE for that sample size
        mde = minimum_detectable_effect(
            sample_size=n,
            baseline_rate=0.10,
            power=0.80,
            alpha=0.05
        )

        # Should be close to original MDE
        assert np.isclose(mde, 0.02, atol=0.002)

    def test_power_sample_size_consistency(self):
        """Test that power and sample size calculations are consistent."""
        # Get sample size for 80% power
        n = sample_size_calculator(
            baseline_rate=0.10,
            minimum_detectable_effect=0.02,
            power=0.80,
            alpha=0.05
        )

        # Verify power with that sample size
        power = statistical_power(
            sample_size=n,
            baseline_rate=0.10,
            effect_size=0.02,
            alpha=0.05
        )

        assert np.isclose(power, 0.80, atol=0.02)
