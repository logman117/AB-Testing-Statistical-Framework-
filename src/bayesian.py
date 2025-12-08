"""Bayesian A/B testing module."""

from typing import Tuple, Optional
import numpy as np
from scipy import stats


class BetaBinomialModel:
    """
    Beta-Binomial model for Bayesian A/B testing of conversion rates.

    Uses a Beta prior and updates with Binomial likelihood to get
    a Beta posterior for the conversion rate.

    Attributes:
        prior_alpha: Alpha parameter of Beta prior (default 1 for uniform)
        prior_beta: Beta parameter of Beta prior (default 1 for uniform)
        posterior_alpha: Alpha parameter of posterior after update
        posterior_beta: Beta parameter of posterior after update
    """

    def __init__(self, prior_alpha: float = 1, prior_beta: float = 1):
        """
        Initialize Beta-Binomial model.

        Args:
            prior_alpha: Alpha parameter of Beta prior (default 1)
            prior_beta: Beta parameter of Beta prior (default 1)
        """
        self.prior_alpha = prior_alpha
        self.prior_beta = prior_beta
        self.posterior_alpha = prior_alpha
        self.posterior_beta = prior_beta

    def update(self, successes: int, trials: int) -> None:
        """
        Update posterior with observed data.

        Args:
            successes: Number of successes (conversions)
            trials: Total number of trials
        """
        # Beta-Binomial conjugate update
        self.posterior_alpha = self.prior_alpha + successes
        self.posterior_beta = self.prior_beta + (trials - successes)

    def posterior_mean(self) -> float:
        """
        Calculate the mean of the posterior distribution.

        Returns:
            Posterior mean (expected conversion rate)
        """
        return self.posterior_alpha / (self.posterior_alpha + self.posterior_beta)

    def posterior_mode(self) -> float:
        """
        Calculate the mode of the posterior distribution.

        Returns:
            Posterior mode (most likely conversion rate)
        """
        if self.posterior_alpha > 1 and self.posterior_beta > 1:
            return (self.posterior_alpha - 1) / (self.posterior_alpha + self.posterior_beta - 2)
        else:
            # Mode is at boundary for alpha or beta <= 1
            return self.posterior_mean()

    def posterior_variance(self) -> float:
        """
        Calculate the variance of the posterior distribution.

        Returns:
            Posterior variance
        """
        a, b = self.posterior_alpha, self.posterior_beta
        return (a * b) / ((a + b) ** 2 * (a + b + 1))

    def sample(self, n_samples: int = 10000) -> np.ndarray:
        """
        Draw samples from the posterior distribution.

        Args:
            n_samples: Number of samples to draw

        Returns:
            Array of samples from the posterior
        """
        return np.random.beta(self.posterior_alpha, self.posterior_beta, n_samples)

    def credible_interval(self, credibility: float = 0.95) -> Tuple[float, float]:
        """
        Calculate credible interval for the conversion rate.

        Args:
            credibility: Credibility level (default 0.95)

        Returns:
            Tuple of (lower, upper) bounds
        """
        alpha_tail = (1 - credibility) / 2
        lower = stats.beta.ppf(alpha_tail, self.posterior_alpha, self.posterior_beta)
        upper = stats.beta.ppf(1 - alpha_tail, self.posterior_alpha, self.posterior_beta)
        return (float(lower), float(upper))


def posterior_probability(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    prior_alpha: float = 1,
    prior_beta: float = 1,
    n_samples: int = 100000
) -> float:
    """
    Calculate the posterior probability that B's rate exceeds A's rate.

    Uses Monte Carlo sampling from the posterior distributions.

    Args:
        successes_a: Conversions in group A
        trials_a: Total visitors in group A
        successes_b: Conversions in group B
        trials_b: Total visitors in group B
        prior_alpha: Prior alpha for both groups
        prior_beta: Prior beta for both groups
        n_samples: Number of Monte Carlo samples

    Returns:
        Probability that conversion rate B > conversion rate A
    """
    # Posterior parameters
    alpha_a = prior_alpha + successes_a
    beta_a = prior_beta + (trials_a - successes_a)

    alpha_b = prior_alpha + successes_b
    beta_b = prior_beta + (trials_b - successes_b)

    # Sample from posteriors
    samples_a = np.random.beta(alpha_a, beta_a, n_samples)
    samples_b = np.random.beta(alpha_b, beta_b, n_samples)

    # Probability B > A
    prob_b_greater = np.mean(samples_b > samples_a)

    return float(prob_b_greater)


def credible_interval(
    successes: int,
    trials: int,
    credibility: float = 0.95,
    prior_alpha: float = 1,
    prior_beta: float = 1
) -> Tuple[float, float]:
    """
    Calculate Bayesian credible interval for a conversion rate.

    Args:
        successes: Number of conversions
        trials: Total number of visitors
        credibility: Credibility level (default 0.95)
        prior_alpha: Prior alpha parameter
        prior_beta: Prior beta parameter

    Returns:
        Tuple of (lower, upper) credible interval bounds
    """
    # Posterior parameters
    alpha = prior_alpha + successes
    beta = prior_beta + (trials - successes)

    # Calculate credible interval
    alpha_tail = (1 - credibility) / 2
    lower = stats.beta.ppf(alpha_tail, alpha, beta)
    upper = stats.beta.ppf(1 - alpha_tail, alpha, beta)

    return (float(lower), float(upper))


def probability_b_beats_a(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    min_lift: float = 0.0,
    prior_alpha: float = 1,
    prior_beta: float = 1,
    n_samples: int = 100000
) -> float:
    """
    Calculate the probability that B beats A by at least a minimum lift.

    Args:
        successes_a: Conversions in group A
        trials_a: Total visitors in group A
        successes_b: Conversions in group B
        trials_b: Total visitors in group B
        min_lift: Minimum relative lift required (default 0, any improvement)
        prior_alpha: Prior alpha for both groups
        prior_beta: Prior beta for both groups
        n_samples: Number of Monte Carlo samples

    Returns:
        Probability that B beats A by at least min_lift
    """
    # Posterior parameters
    alpha_a = prior_alpha + successes_a
    beta_a = prior_beta + (trials_a - successes_a)

    alpha_b = prior_alpha + successes_b
    beta_b = prior_beta + (trials_b - successes_b)

    # Sample from posteriors
    samples_a = np.random.beta(alpha_a, beta_a, n_samples)
    samples_b = np.random.beta(alpha_b, beta_b, n_samples)

    if min_lift == 0.0:
        # Probability B > A (any improvement)
        prob = np.mean(samples_b > samples_a)
    else:
        # Probability B > A * (1 + min_lift)
        threshold = samples_a * (1 + min_lift)
        prob = np.mean(samples_b > threshold)

    return float(prob)


def expected_loss(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    prior_alpha: float = 1,
    prior_beta: float = 1,
    n_samples: int = 100000
) -> Tuple[float, float]:
    """
    Calculate the expected loss for choosing each variant.

    Expected loss for choosing A is the expected difference (B - A)
    when B is actually better, and vice versa.

    Args:
        successes_a: Conversions in group A
        trials_a: Total visitors in group A
        successes_b: Conversions in group B
        trials_b: Total visitors in group B
        prior_alpha: Prior alpha for both groups
        prior_beta: Prior beta for both groups
        n_samples: Number of Monte Carlo samples

    Returns:
        Tuple of (loss_if_choose_a, loss_if_choose_b)
    """
    # Posterior parameters
    alpha_a = prior_alpha + successes_a
    beta_a = prior_beta + (trials_a - successes_a)

    alpha_b = prior_alpha + successes_b
    beta_b = prior_beta + (trials_b - successes_b)

    # Sample from posteriors
    samples_a = np.random.beta(alpha_a, beta_a, n_samples)
    samples_b = np.random.beta(alpha_b, beta_b, n_samples)

    # Expected loss if we choose A (when B might be better)
    loss_a = np.mean(np.maximum(samples_b - samples_a, 0))

    # Expected loss if we choose B (when A might be better)
    loss_b = np.mean(np.maximum(samples_a - samples_b, 0))

    return (float(loss_a), float(loss_b))
