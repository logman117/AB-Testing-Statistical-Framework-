"""Tests for Bayesian A/B testing module."""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.bayesian import (
    BetaBinomialModel,
    posterior_probability,
    credible_interval,
    probability_b_beats_a,
)


class TestBetaBinomialModel:
    """Tests for Beta-Binomial model."""

    def test_model_initialization_with_defaults(self):
        """Test model initializes with default uniform prior."""
        model = BetaBinomialModel()

        assert model.prior_alpha == 1
        assert model.prior_beta == 1

    def test_model_initialization_with_custom_prior(self):
        """Test model initializes with custom prior."""
        model = BetaBinomialModel(prior_alpha=2, prior_beta=5)

        assert model.prior_alpha == 2
        assert model.prior_beta == 5

    def test_model_update_posterior(self):
        """Test posterior updates correctly with data."""
        model = BetaBinomialModel(prior_alpha=1, prior_beta=1)

        # 10 successes out of 100 trials
        model.update(successes=10, trials=100)

        # Posterior: Beta(1 + 10, 1 + 90) = Beta(11, 91)
        assert model.posterior_alpha == 11
        assert model.posterior_beta == 91

    def test_model_posterior_mean(self):
        """Test posterior mean calculation."""
        model = BetaBinomialModel(prior_alpha=1, prior_beta=1)
        model.update(successes=10, trials=100)

        # Beta mean = alpha / (alpha + beta) = 11 / 102
        expected_mean = 11 / 102
        assert np.isclose(model.posterior_mean(), expected_mean, rtol=1e-5)

    def test_model_posterior_mode(self):
        """Test posterior mode calculation."""
        model = BetaBinomialModel(prior_alpha=1, prior_beta=1)
        model.update(successes=10, trials=100)

        # Beta mode = (alpha - 1) / (alpha + beta - 2) = 10 / 100 = 0.1
        expected_mode = 10 / 100
        assert np.isclose(model.posterior_mode(), expected_mode, rtol=1e-5)

    def test_model_sample(self):
        """Test sampling from posterior."""
        model = BetaBinomialModel(prior_alpha=1, prior_beta=1)
        model.update(successes=50, trials=100)

        samples = model.sample(n_samples=10000)

        assert len(samples) == 10000
        assert np.all(samples >= 0)
        assert np.all(samples <= 1)
        # Mean should be close to posterior mean
        assert np.isclose(np.mean(samples), model.posterior_mean(), rtol=0.05)


class TestPosteriorProbability:
    """Tests for posterior probability calculations."""

    def test_posterior_probability_returns_valid_range(self):
        """Test that posterior probability is between 0 and 1."""
        # Group A: 120/1000, Group B: 145/1000
        prob = posterior_probability(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000
        )

        assert 0 <= prob <= 1

    def test_posterior_probability_equal_groups(self):
        """Test posterior probability with equal groups."""
        prob = posterior_probability(
            successes_a=100, trials_a=1000,
            successes_b=100, trials_b=1000
        )

        # Should be close to 0.5
        assert np.isclose(prob, 0.5, atol=0.05)

    def test_posterior_probability_b_clearly_better(self):
        """Test posterior probability when B is clearly better."""
        prob = posterior_probability(
            successes_a=100, trials_a=1000,
            successes_b=200, trials_b=1000
        )

        # B is clearly better, probability should be high
        assert prob > 0.95

    def test_posterior_probability_a_clearly_better(self):
        """Test posterior probability when A is clearly better."""
        prob = posterior_probability(
            successes_a=200, trials_a=1000,
            successes_b=100, trials_b=1000
        )

        # A is better, so P(B > A) should be low
        assert prob < 0.05


class TestCredibleInterval:
    """Tests for credible interval calculations."""

    def test_credible_interval_returns_tuple(self):
        """Test that credible interval returns lower and upper bounds."""
        ci = credible_interval(successes=100, trials=1000, credibility=0.95)

        assert isinstance(ci, tuple)
        assert len(ci) == 2
        assert ci[0] < ci[1]

    def test_credible_interval_contains_true_rate(self):
        """Test that 95% CI contains the true rate (approximately)."""
        true_rate = 0.1
        ci = credible_interval(successes=100, trials=1000, credibility=0.95)

        # CI should contain or be close to 0.1
        assert ci[0] <= true_rate <= ci[1]

    def test_credible_interval_wider_with_less_data(self):
        """Test that CI is wider with less data."""
        ci_small = credible_interval(successes=10, trials=100, credibility=0.95)
        ci_large = credible_interval(successes=100, trials=1000, credibility=0.95)

        width_small = ci_small[1] - ci_small[0]
        width_large = ci_large[1] - ci_large[0]

        assert width_small > width_large

    def test_credible_interval_higher_credibility_wider(self):
        """Test that higher credibility level gives wider interval."""
        ci_95 = credible_interval(successes=100, trials=1000, credibility=0.95)
        ci_99 = credible_interval(successes=100, trials=1000, credibility=0.99)

        width_95 = ci_95[1] - ci_95[0]
        width_99 = ci_99[1] - ci_99[0]

        assert width_99 > width_95

    def test_credible_interval_bounds_valid(self):
        """Test that CI bounds are within [0, 1]."""
        ci = credible_interval(successes=100, trials=1000, credibility=0.95)

        assert ci[0] >= 0
        assert ci[1] <= 1


class TestProbabilityBBeatsA:
    """Tests for probability that B beats A."""

    def test_probability_b_beats_a_returns_valid_range(self):
        """Test that probability is between 0 and 1."""
        prob = probability_b_beats_a(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000
        )

        assert 0 <= prob <= 1

    def test_probability_b_beats_a_equal_groups(self):
        """Test probability with equal groups."""
        prob = probability_b_beats_a(
            successes_a=100, trials_a=1000,
            successes_b=100, trials_b=1000
        )

        # Should be close to 0.5
        assert np.isclose(prob, 0.5, atol=0.05)

    def test_probability_b_beats_a_example_from_spec(self):
        """Test the example from project specification."""
        # Control: 1000 visitors, 120 conversions (12%)
        # Treatment: 1000 visitors, 145 conversions (14.5%)
        prob = probability_b_beats_a(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000
        )

        # B appears better, probability should be high but not extreme
        assert prob > 0.5

    def test_probability_b_beats_a_with_expected_lift(self):
        """Test probability B beats A by a specific amount."""
        # Test with minimum lift requirement
        prob = probability_b_beats_a(
            successes_a=100, trials_a=1000,
            successes_b=150, trials_b=1000,
            min_lift=0.0  # Just beat A
        )

        assert prob > 0.95

        # Now require 50% relative lift (which is exactly what we have)
        prob_with_lift = probability_b_beats_a(
            successes_a=100, trials_a=1000,
            successes_b=150, trials_b=1000,
            min_lift=0.5  # 50% lift required
        )

        # Should be around 50% since we're right at the threshold
        assert 0.3 < prob_with_lift < 0.7
