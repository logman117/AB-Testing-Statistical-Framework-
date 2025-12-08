"""Utility functions for A/B testing."""

from dataclasses import dataclass
from typing import Tuple, Optional, Union
import numpy as np
from scipy import stats


@dataclass
class ABTestResult:
    """
    Container for A/B test results.

    Attributes:
        conversion_rate_a: Conversion rate of group A
        conversion_rate_b: Conversion rate of group B
        relative_lift: Percentage lift of B over A
        p_value: P-value from statistical test
        confidence_interval_a: CI for group A rate
        confidence_interval_b: CI for group B rate
        is_significant: Whether result is statistically significant
        recommendation: Recommended action
        bayesian_probability: Probability B beats A (Bayesian)
    """
    conversion_rate_a: float
    conversion_rate_b: float
    relative_lift: float
    p_value: float
    confidence_interval_a: Tuple[float, float]
    confidence_interval_b: Tuple[float, float]
    is_significant: bool
    recommendation: str
    bayesian_probability: Optional[float] = None
    effect_size: Optional[float] = None
    sample_size_a: Optional[int] = None
    sample_size_b: Optional[int] = None


def cohens_d(
    group_a: np.ndarray,
    group_b: np.ndarray
) -> float:
    """
    Calculate Cohen's d effect size for two groups.

    Cohen's d measures the standardized difference between two means.
    Interpretation:
    - Small effect: d ~ 0.2
    - Medium effect: d ~ 0.5
    - Large effect: d ~ 0.8

    Args:
        group_a: Array of values for group A
        group_b: Array of values for group B

    Returns:
        Cohen's d effect size
    """
    group_a = np.asarray(group_a)
    group_b = np.asarray(group_b)

    n_a, n_b = len(group_a), len(group_b)
    mean_a, mean_b = np.mean(group_a), np.mean(group_b)
    var_a, var_b = np.var(group_a, ddof=1), np.var(group_b, ddof=1)

    # Pooled standard deviation
    pooled_std = np.sqrt(
        ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    )

    if pooled_std == 0:
        return 0.0

    return float((mean_b - mean_a) / pooled_std)


def relative_lift(
    baseline: float,
    treatment: float
) -> float:
    """
    Calculate the relative lift (percentage change) from baseline to treatment.

    Args:
        baseline: Baseline value (e.g., control conversion rate)
        treatment: Treatment value (e.g., variant conversion rate)

    Returns:
        Relative lift as a percentage (e.g., 20.0 for 20% lift)
    """
    if baseline == 0:
        return float('inf') if treatment > 0 else 0.0

    return ((treatment - baseline) / baseline) * 100


def confidence_interval(
    conversions: int,
    visitors: int,
    confidence: float = 0.95,
    method: str = 'wilson'
) -> Tuple[float, float]:
    """
    Calculate confidence interval for a proportion.

    Args:
        conversions: Number of successes
        visitors: Total number of trials
        confidence: Confidence level (default 0.95)
        method: Method to use ('wilson', 'normal', 'exact')

    Returns:
        Tuple of (lower_bound, upper_bound)
    """
    if visitors == 0:
        return (0.0, 1.0)

    p = conversions / visitors
    alpha = 1 - confidence
    z = stats.norm.ppf(1 - alpha / 2)

    if method == 'wilson':
        # Wilson score interval (better for small samples or extreme proportions)
        denominator = 1 + z**2 / visitors
        centre = p + z**2 / (2 * visitors)
        adjust = z * np.sqrt(p * (1 - p) / visitors + z**2 / (4 * visitors**2))

        lower = (centre - adjust) / denominator
        upper = (centre + adjust) / denominator

    elif method == 'normal':
        # Normal approximation (Wald interval)
        se = np.sqrt(p * (1 - p) / visitors)
        lower = p - z * se
        upper = p + z * se

    elif method == 'exact':
        # Clopper-Pearson exact interval
        lower = stats.beta.ppf(alpha / 2, conversions, visitors - conversions + 1)
        upper = stats.beta.ppf(1 - alpha / 2, conversions + 1, visitors - conversions)

    else:
        raise ValueError(f"Unknown method: {method}")

    # Ensure bounds are in [0, 1]
    lower = max(0.0, float(lower))
    upper = min(1.0, float(upper))

    return (lower, upper)


def recommendation_engine(
    p_value: float,
    bayesian_prob: float,
    relative_lift: float,
    sample_size: int,
    min_sample_size: int = 1000,
    alpha: float = 0.05,
    min_lift_threshold: float = 1.0,
    bayesian_threshold: float = 0.95
) -> str:
    """
    Generate a recommendation based on test results.

    Args:
        p_value: P-value from frequentist test
        bayesian_prob: Probability B beats A
        relative_lift: Relative lift percentage
        sample_size: Current sample size
        min_sample_size: Minimum sample before making decision
        alpha: Significance level
        min_lift_threshold: Minimum lift to consider practically significant
        bayesian_threshold: Threshold for Bayesian certainty

    Returns:
        Recommendation string
    """
    # Check if we have enough data
    if sample_size < min_sample_size:
        return "Need more data: insufficient sample size"

    # Frequentist significance
    is_significant = p_value < alpha

    # Bayesian certainty
    bayesian_confident_b = bayesian_prob >= bayesian_threshold
    bayesian_confident_a = bayesian_prob <= (1 - bayesian_threshold)

    # Practical significance
    is_practically_significant = abs(relative_lift) >= min_lift_threshold

    # Decision logic
    if is_significant and bayesian_confident_b and relative_lift > 0:
        if is_practically_significant:
            return "Choose B: statistically and practically significant improvement"
        else:
            return "Choose B: statistically significant but small effect"

    elif is_significant and bayesian_confident_a and relative_lift < 0:
        if is_practically_significant:
            return "Choose A: B is significantly worse"
        else:
            return "Choose A: B shows slight decline"

    elif is_significant:
        if relative_lift > 0:
            return "Lean B: statistically significant but Bayesian uncertain"
        else:
            return "Lean A: B appears worse"

    elif bayesian_confident_b and is_practically_significant:
        return "Consider B: Bayesian confident but not frequentist significant"

    elif bayesian_confident_a and is_practically_significant:
        return "Consider A: Bayesian suggests B is worse"

    elif abs(relative_lift) < min_lift_threshold and sample_size >= min_sample_size * 2:
        return "No meaningful difference: consider either variant"

    else:
        return "Need more data: results inconclusive"


def interpret_effect_size(cohens_d: float) -> str:
    """
    Interpret Cohen's d effect size.

    Args:
        cohens_d: Cohen's d value

    Returns:
        Interpretation string
    """
    d = abs(cohens_d)

    if d < 0.2:
        return "negligible"
    elif d < 0.5:
        return "small"
    elif d < 0.8:
        return "medium"
    else:
        return "large"


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format a decimal as a percentage string.

    Args:
        value: Decimal value (e.g., 0.12)
        decimals: Number of decimal places

    Returns:
        Formatted percentage string (e.g., "12.00%")
    """
    return f"{value * 100:.{decimals}f}%"


def format_ci(ci: Tuple[float, float], as_percentage: bool = True) -> str:
    """
    Format a confidence interval as a string.

    Args:
        ci: Tuple of (lower, upper) bounds
        as_percentage: Whether to format as percentage

    Returns:
        Formatted CI string
    """
    if as_percentage:
        return f"[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]"
    else:
        return f"[{ci[0]:.4f}, {ci[1]:.4f}]"
