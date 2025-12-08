"""Multiple testing corrections module."""

from typing import List, Dict, Any, Union, Optional
import numpy as np
from scipy import stats


def bonferroni_correction(
    alpha: float = None,
    n_tests: int = None,
    p_values: List[float] = None
) -> Union[float, List[float]]:
    """
    Apply Bonferroni correction for multiple testing.

    Can either:
    1. Return the adjusted alpha level (if alpha and n_tests provided)
    2. Return adjusted p-values (if p_values provided)

    Args:
        alpha: Original significance level
        n_tests: Number of tests being performed
        p_values: List of p-values to adjust

    Returns:
        Adjusted alpha or list of adjusted p-values
    """
    if p_values is not None:
        # Adjust p-values
        n = len(p_values)
        adjusted = [min(p * n, 1.0) for p in p_values]
        return adjusted
    elif alpha is not None and n_tests is not None:
        # Adjust alpha level
        return alpha / n_tests
    else:
        raise ValueError("Must provide either (alpha, n_tests) or p_values")


def benjamini_hochberg(
    p_values: List[float],
    alpha: float = 0.05
) -> List[float]:
    """
    Apply Benjamini-Hochberg procedure for controlling False Discovery Rate.

    Less conservative than Bonferroni, controls the expected proportion
    of false discoveries.

    Args:
        p_values: List of p-values to adjust
        alpha: Target FDR level (default 0.05)

    Returns:
        List of adjusted p-values
    """
    n = len(p_values)
    p_values = np.array(p_values)

    # Get sorted indices
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]

    # Calculate BH adjusted p-values
    # adjusted_p[i] = min(p[i] * n / rank, adjusted_p[i+1])
    adjusted = np.zeros(n)
    ranks = np.arange(1, n + 1)

    # Start from the largest p-value
    adjusted_sorted = sorted_p * n / ranks

    # Enforce monotonicity (adjusted p-value can't decrease)
    for i in range(n - 2, -1, -1):
        adjusted_sorted[i] = min(adjusted_sorted[i], adjusted_sorted[i + 1])

    # Cap at 1.0
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    # Restore original order
    adjusted[sorted_indices] = adjusted_sorted

    return adjusted.tolist()


def sequential_testing(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    alpha: float = 0.05,
    beta: float = 0.20,
    method: str = 'obrien_fleming'
) -> Dict[str, Any]:
    """
    Perform sequential analysis for early stopping decisions.

    Uses spending functions to control overall error rates while
    allowing early stopping.

    Args:
        successes_a: Conversions in group A so far
        trials_a: Visitors in group A so far
        successes_b: Conversions in group B so far
        trials_b: Visitors in group B so far
        alpha: Type I error rate (default 0.05)
        beta: Type II error rate (default 0.20)
        method: Spending function ('obrien_fleming' or 'pocock')

    Returns:
        Dictionary with:
        - can_stop: Whether to stop the test early
        - recommendation: Action to take
        - boundary_crossed: Which boundary was crossed (if any)
        - z_score: Current z-score
    """
    # Calculate current rates
    if trials_a == 0 or trials_b == 0:
        return {
            'can_stop': False,
            'recommendation': 'continue',
            'boundary_crossed': None,
            'z_score': 0.0,
            'p_value': 1.0
        }

    p_a = successes_a / trials_a
    p_b = successes_b / trials_b

    # Pooled proportion
    p_pooled = (successes_a + successes_b) / (trials_a + trials_b)

    # Standard error
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/trials_a + 1/trials_b))

    if se == 0:
        z_score = 0.0
    else:
        z_score = (p_b - p_a) / se

    # Calculate p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))

    # Information fraction (how much of planned sample collected)
    # Assume we're looking at this as a percentage of some max
    total_trials = trials_a + trials_b
    min_trials_for_analysis = 100  # Minimum before allowing early stop

    if total_trials < min_trials_for_analysis:
        return {
            'can_stop': False,
            'recommendation': 'continue',
            'boundary_crossed': None,
            'z_score': float(z_score),
            'p_value': float(p_value)
        }

    # Calculate boundaries based on spending function
    if method == 'obrien_fleming':
        # O'Brien-Fleming is conservative early, liberal late
        # Approximate boundary
        z_critical = stats.norm.ppf(1 - alpha / 2)
        # Scale boundary (more conservative early)
        info_fraction = min(1.0, total_trials / 2000)  # Assume 2000 is full sample
        boundary = z_critical / np.sqrt(info_fraction) if info_fraction > 0 else float('inf')
        boundary = min(boundary, 4.0)  # Cap at reasonable value
    else:  # Pocock
        # Pocock uses constant boundary
        z_critical = stats.norm.ppf(1 - alpha / 2) * 1.1  # Slightly inflate for multiple looks
        boundary = z_critical

    # Futility boundary (for accepting null)
    # Based on conditional power
    futility_boundary = stats.norm.ppf(beta)

    # Determine recommendation
    if abs(z_score) >= boundary:
        if z_score > 0:
            return {
                'can_stop': True,
                'recommendation': 'choose_b',
                'boundary_crossed': 'efficacy_upper',
                'z_score': float(z_score),
                'p_value': float(p_value),
                'boundary': float(boundary)
            }
        else:
            return {
                'can_stop': True,
                'recommendation': 'choose_a',
                'boundary_crossed': 'efficacy_lower',
                'z_score': float(z_score),
                'p_value': float(p_value),
                'boundary': float(boundary)
            }
    elif abs(z_score) < 0.5 and total_trials > 1000:
        # Likely no meaningful effect
        return {
            'can_stop': True,
            'recommendation': 'no_difference',
            'boundary_crossed': 'futility',
            'z_score': float(z_score),
            'p_value': float(p_value)
        }
    else:
        return {
            'can_stop': False,
            'recommendation': 'continue',
            'boundary_crossed': None,
            'z_score': float(z_score),
            'p_value': float(p_value),
            'boundary': float(boundary)
        }


def holm_bonferroni(
    p_values: List[float],
    alpha: float = 0.05
) -> List[float]:
    """
    Apply Holm-Bonferroni (step-down) procedure.

    More powerful than Bonferroni while still controlling family-wise error rate.

    Args:
        p_values: List of p-values to adjust
        alpha: Target significance level

    Returns:
        List of adjusted p-values
    """
    n = len(p_values)
    p_values = np.array(p_values)

    # Sort p-values
    sorted_indices = np.argsort(p_values)
    sorted_p = p_values[sorted_indices]

    # Calculate adjusted p-values
    # adjusted_p[i] = max(p[i] * (n - rank + 1), adjusted_p[i-1])
    adjusted_sorted = np.zeros(n)

    for i in range(n):
        adjusted_sorted[i] = sorted_p[i] * (n - i)

    # Enforce monotonicity (adjusted p-value can't decrease as rank increases)
    for i in range(1, n):
        adjusted_sorted[i] = max(adjusted_sorted[i], adjusted_sorted[i - 1])

    # Cap at 1.0
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    # Restore original order
    adjusted = np.zeros(n)
    adjusted[sorted_indices] = adjusted_sorted

    return adjusted.tolist()


def sidak_correction(
    alpha: float,
    n_tests: int
) -> float:
    """
    Apply Sidak correction for multiple testing.

    Slightly less conservative than Bonferroni for independent tests.

    Args:
        alpha: Original significance level
        n_tests: Number of independent tests

    Returns:
        Adjusted alpha level
    """
    return 1 - (1 - alpha) ** (1 / n_tests)
