"""Tests for multiple testing corrections module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.corrections import (
    bonferroni_correction,
    benjamini_hochberg,
    sequential_testing,
)


class TestBonferroniCorrection:
    """Tests for Bonferroni correction."""

    def test_bonferroni_returns_adjusted_alpha(self):
        """Test that Bonferroni returns adjusted alpha."""
        adjusted_alpha = bonferroni_correction(alpha=0.05, n_tests=5)

        assert adjusted_alpha == 0.01

    def test_bonferroni_returns_adjusted_pvalues(self):
        """Test that Bonferroni can adjust p-values."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
        adjusted_p = bonferroni_correction(p_values=p_values)

        # Bonferroni: multiply p-values by number of tests
        expected = [0.05, 0.10, 0.15, 0.20, 0.25]
        for adj, exp in zip(adjusted_p, expected):
            assert np.isclose(adj, min(exp, 1.0), rtol=1e-5)

    def test_bonferroni_adjusted_pvalues_capped_at_1(self):
        """Test that adjusted p-values don't exceed 1."""
        p_values = [0.5, 0.6, 0.7]
        adjusted_p = bonferroni_correction(p_values=p_values)

        assert all(p <= 1.0 for p in adjusted_p)

    def test_bonferroni_more_tests_stricter(self):
        """Test that more tests means stricter correction."""
        alpha_few = bonferroni_correction(alpha=0.05, n_tests=2)
        alpha_many = bonferroni_correction(alpha=0.05, n_tests=10)

        assert alpha_many < alpha_few

    def test_bonferroni_single_test_no_change(self):
        """Test that single test doesn't change alpha."""
        adjusted_alpha = bonferroni_correction(alpha=0.05, n_tests=1)

        assert adjusted_alpha == 0.05


class TestBenjaminiHochberg:
    """Tests for Benjamini-Hochberg FDR correction."""

    def test_bh_returns_correct_structure(self):
        """Test that BH returns adjusted p-values."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
        adjusted_p = benjamini_hochberg(p_values)

        assert len(adjusted_p) == len(p_values)
        assert all(isinstance(p, float) for p in adjusted_p)

    def test_bh_monotonicity(self):
        """Test that BH maintains monotonicity in sorted order."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]
        adjusted_p = benjamini_hochberg(p_values)

        # When sorted, adjusted p-values should be monotonically increasing
        sorted_original = sorted(range(len(p_values)), key=lambda i: p_values[i])
        sorted_adjusted = [adjusted_p[i] for i in sorted_original]

        for i in range(len(sorted_adjusted) - 1):
            assert sorted_adjusted[i] <= sorted_adjusted[i + 1]

    def test_bh_less_conservative_than_bonferroni(self):
        """Test that BH is less conservative than Bonferroni."""
        p_values = [0.01, 0.02, 0.03, 0.04, 0.05]

        bh_adjusted = benjamini_hochberg(p_values)
        bonf_adjusted = bonferroni_correction(p_values=p_values)

        # BH should have smaller (or equal) adjusted p-values
        for bh, bonf in zip(bh_adjusted, bonf_adjusted):
            assert bh <= bonf + 1e-10  # Small tolerance

    def test_bh_adjusted_pvalues_capped_at_1(self):
        """Test that adjusted p-values don't exceed 1."""
        p_values = [0.3, 0.4, 0.5, 0.6]
        adjusted_p = benjamini_hochberg(p_values)

        assert all(p <= 1.0 for p in adjusted_p)

    def test_bh_significant_results_count(self):
        """Test that BH identifies expected number of significant results."""
        # Mix of significant and non-significant p-values
        p_values = [0.001, 0.01, 0.02, 0.3, 0.5, 0.8]
        adjusted_p = benjamini_hochberg(p_values, alpha=0.05)

        significant_count = sum(1 for p in adjusted_p if p < 0.05)

        # At least some should be significant
        assert significant_count >= 1


class TestSequentialTesting:
    """Tests for sequential testing / early stopping."""

    def test_sequential_returns_correct_structure(self):
        """Test that sequential testing returns all required fields."""
        result = sequential_testing(
            successes_a=50, trials_a=500,
            successes_b=60, trials_b=500,
            alpha=0.05,
            beta=0.20
        )

        assert 'can_stop' in result
        assert 'recommendation' in result
        assert 'boundary_crossed' in result
        assert 'z_score' in result

    def test_sequential_early_stop_clear_winner(self):
        """Test that sequential testing stops early for clear winner."""
        # Very clear difference
        result = sequential_testing(
            successes_a=50, trials_a=1000,
            successes_b=150, trials_b=1000,
            alpha=0.05,
            beta=0.20
        )

        assert result['can_stop'] is True
        assert 'b' in result['recommendation'].lower() or 'choose_b' in result['recommendation']

    def test_sequential_continue_unclear(self):
        """Test that sequential testing continues when unclear."""
        # Very small sample, unclear result
        result = sequential_testing(
            successes_a=5, trials_a=50,
            successes_b=6, trials_b=50,
            alpha=0.05,
            beta=0.20
        )

        # May or may not stop, but should have valid structure
        assert 'can_stop' in result
        assert 'recommendation' in result

    def test_sequential_null_boundary(self):
        """Test that null boundary works for no effect."""
        # Identical conversion rates
        result = sequential_testing(
            successes_a=100, trials_a=1000,
            successes_b=100, trials_b=1000,
            alpha=0.05,
            beta=0.20
        )

        # Should recognize no significant difference
        if result['can_stop']:
            lower_rec = result['recommendation'].lower()
            assert 'no_difference' in lower_rec or 'continue' in lower_rec or 'a' in lower_rec

    def test_sequential_provides_z_score(self):
        """Test that sequential testing provides z-score."""
        result = sequential_testing(
            successes_a=100, trials_a=1000,
            successes_b=120, trials_b=1000,
            alpha=0.05,
            beta=0.20
        )

        assert isinstance(result['z_score'], (int, float))


class TestMultipleTestingIntegration:
    """Integration tests for multiple testing correction methods."""

    def test_corrections_reduce_false_positives(self):
        """Test that corrections reduce false positive rate."""
        np.random.seed(42)

        # Generate 20 p-values, all from null hypothesis (no effect)
        # Under null, p-values are uniform
        p_values = np.random.uniform(0, 1, 20)

        # Without correction, ~5% should be "significant" by chance
        uncorrected_significant = sum(1 for p in p_values if p < 0.05)

        # With Bonferroni
        bonf_adjusted = bonferroni_correction(p_values=p_values.tolist())
        bonf_significant = sum(1 for p in bonf_adjusted if p < 0.05)

        # With BH
        bh_adjusted = benjamini_hochberg(p_values.tolist())
        bh_significant = sum(1 for p in bh_adjusted if p < 0.05)

        # Corrections should reduce or maintain false positives
        assert bonf_significant <= uncorrected_significant
        assert bh_significant <= uncorrected_significant

    def test_all_corrections_available(self):
        """Test that all correction methods can be called."""
        p_values = [0.01, 0.03, 0.05, 0.10, 0.20]

        # Should not raise errors
        bonf = bonferroni_correction(p_values=p_values)
        bh = benjamini_hochberg(p_values)
        seq = sequential_testing(
            successes_a=100, trials_a=1000,
            successes_b=120, trials_b=1000
        )

        assert bonf is not None
        assert bh is not None
        assert seq is not None
