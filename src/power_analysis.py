"""Power analysis module for A/B testing."""

import numpy as np
from scipy import stats
from typing import Optional


def sample_size_calculator(
    baseline_rate: float,
    minimum_detectable_effect: float,
    power: float = 0.80,
    alpha: float = 0.05,
    ratio: float = 1.0
) -> int:
    """
    Calculate the required sample size per group for an A/B test.

    Uses the formula for comparing two proportions with a two-sided test.

    Args:
        baseline_rate: Expected conversion rate in the control group
        minimum_detectable_effect: Absolute effect size to detect (e.g., 0.02 for 2%)
        power: Statistical power (1 - beta), default 0.80
        alpha: Significance level, default 0.05
        ratio: Ratio of group B size to group A size, default 1.0 (equal)

    Returns:
        Required sample size per group (rounded up)
    """
    # Treatment rate
    p1 = baseline_rate
    p2 = baseline_rate + minimum_detectable_effect

    # Pooled proportion
    p_pooled = (p1 + ratio * p2) / (1 + ratio)

    # Z-values
    z_alpha = stats.norm.ppf(1 - alpha / 2)  # Two-sided
    z_beta = stats.norm.ppf(power)

    # Sample size formula
    numerator = (z_alpha * np.sqrt((1 + 1/ratio) * p_pooled * (1 - p_pooled)) +
                 z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2) / ratio))
    denominator = abs(p2 - p1)

    if denominator == 0:
        return float('inf')

    n = (numerator / denominator) ** 2

    return int(np.ceil(n))


def minimum_detectable_effect(
    sample_size: int,
    baseline_rate: float,
    power: float = 0.80,
    alpha: float = 0.05,
    ratio: float = 1.0
) -> float:
    """
    Calculate the minimum detectable effect (MDE) for a given sample size.

    Uses binary search to find the effect size that achieves the target power.

    Args:
        sample_size: Sample size per group
        baseline_rate: Expected conversion rate in the control group
        power: Target statistical power (1 - beta), default 0.80
        alpha: Significance level, default 0.05
        ratio: Ratio of group B size to group A size, default 1.0

    Returns:
        Minimum detectable effect (absolute difference in proportions)
    """
    # Binary search for MDE
    low, high = 0.0001, min(baseline_rate, 1 - baseline_rate)

    while high - low > 0.0001:
        mid = (low + high) / 2
        calculated_n = sample_size_calculator(
            baseline_rate=baseline_rate,
            minimum_detectable_effect=mid,
            power=power,
            alpha=alpha,
            ratio=ratio
        )

        if calculated_n > sample_size:
            low = mid
        else:
            high = mid

    return (low + high) / 2


def statistical_power(
    sample_size: int,
    baseline_rate: float,
    effect_size: float,
    alpha: float = 0.05,
    ratio: float = 1.0
) -> float:
    """
    Calculate the statistical power for a given sample size and effect size.

    Args:
        sample_size: Sample size per group
        baseline_rate: Expected conversion rate in the control group
        effect_size: Expected absolute effect size
        alpha: Significance level, default 0.05
        ratio: Ratio of group B size to group A size, default 1.0

    Returns:
        Statistical power (probability of detecting the effect if it exists)
    """
    p1 = baseline_rate
    p2 = baseline_rate + effect_size

    n1 = sample_size
    n2 = int(sample_size * ratio)

    # Pooled proportion under null
    p_pooled = (p1 * n1 + p2 * n2) / (n1 + n2)

    # Standard error under null
    se_null = np.sqrt(p_pooled * (1 - p_pooled) * (1/n1 + 1/n2))

    # Standard error under alternative
    se_alt = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)

    if se_null == 0 or se_alt == 0:
        return 1.0 if effect_size != 0 else alpha

    # Z-value for alpha
    z_alpha = stats.norm.ppf(1 - alpha / 2)

    # Calculate power
    z_power = (abs(p2 - p1) - z_alpha * se_null) / se_alt
    power = stats.norm.cdf(z_power)

    return float(power)


def calculate_power_curve(
    baseline_rate: float,
    effect_sizes: np.ndarray,
    sample_size: int,
    alpha: float = 0.05
) -> np.ndarray:
    """
    Calculate power for multiple effect sizes.

    Args:
        baseline_rate: Expected conversion rate in control
        effect_sizes: Array of effect sizes to evaluate
        sample_size: Sample size per group
        alpha: Significance level

    Returns:
        Array of power values corresponding to effect sizes
    """
    powers = np.array([
        statistical_power(sample_size, baseline_rate, es, alpha)
        for es in effect_sizes
    ])
    return powers


def required_runtime(
    daily_visitors: int,
    required_sample_size: int,
    traffic_allocation: float = 1.0
) -> int:
    """
    Calculate the required runtime in days for an A/B test.

    Args:
        daily_visitors: Average daily visitors to the test
        required_sample_size: Required sample size per variant
        traffic_allocation: Fraction of traffic allocated to test (default 1.0)

    Returns:
        Required number of days to run the test
    """
    daily_per_variant = (daily_visitors * traffic_allocation) / 2

    if daily_per_variant <= 0:
        return float('inf')

    days = required_sample_size / daily_per_variant
    return int(np.ceil(days))


def sample_size_for_relative_lift(
    baseline_rate: float,
    relative_lift: float,
    power: float = 0.80,
    alpha: float = 0.05
) -> int:
    """
    Calculate sample size for detecting a relative lift.

    Args:
        baseline_rate: Expected conversion rate in control
        relative_lift: Expected relative improvement (e.g., 0.10 for 10% lift)
        power: Target power
        alpha: Significance level

    Returns:
        Required sample size per group
    """
    absolute_effect = baseline_rate * relative_lift
    return sample_size_calculator(baseline_rate, absolute_effect, power, alpha)
