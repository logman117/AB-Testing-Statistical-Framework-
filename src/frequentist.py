"""Frequentist statistical tests for A/B testing."""

from typing import Dict, Any, Union, List
import numpy as np
from scipy import stats


def two_sample_ttest(
    group_a: np.ndarray,
    group_b: np.ndarray,
    alpha: float = 0.05,
    equal_var: bool = False
) -> Dict[str, Any]:
    """
    Perform two-sample t-test for continuous metrics.

    Uses Welch's t-test by default (unequal variances).

    Args:
        group_a: Array of values for group A (control)
        group_b: Array of values for group B (treatment)
        alpha: Significance level (default 0.05)
        equal_var: Whether to assume equal variances (default False for Welch's)

    Returns:
        Dictionary with test results:
        - t_statistic: The t-statistic value
        - p_value: Two-sided p-value
        - significant: Whether difference is significant at alpha level
        - mean_a: Mean of group A
        - mean_b: Mean of group B
        - effect_size: Cohen's d effect size
    """
    group_a = np.asarray(group_a)
    group_b = np.asarray(group_b)

    # Perform t-test
    result = stats.ttest_ind(group_a, group_b, equal_var=equal_var)

    # Calculate Cohen's d
    mean_a = np.mean(group_a)
    mean_b = np.mean(group_b)

    # Pooled standard deviation
    n_a, n_b = len(group_a), len(group_b)
    var_a, var_b = np.var(group_a, ddof=1), np.var(group_b, ddof=1)
    pooled_std = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))

    effect_size = (mean_b - mean_a) / pooled_std if pooled_std > 0 else 0.0

    return {
        't_statistic': float(result.statistic),
        'p_value': float(result.pvalue),
        'significant': result.pvalue < alpha,
        'mean_a': float(mean_a),
        'mean_b': float(mean_b),
        'effect_size': float(effect_size),
        'std_a': float(np.std(group_a, ddof=1)),
        'std_b': float(np.std(group_b, ddof=1)),
        'n_a': n_a,
        'n_b': n_b
    }


def chi_squared_test(
    conversions_a: int,
    visitors_a: int,
    conversions_b: int,
    visitors_b: int,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Perform chi-squared test for conversion rate comparison.

    Tests whether the conversion rates in two groups differ significantly.

    Args:
        conversions_a: Number of conversions in group A
        visitors_a: Total visitors in group A
        conversions_b: Number of conversions in group B
        visitors_b: Total visitors in group B
        alpha: Significance level (default 0.05)

    Returns:
        Dictionary with test results:
        - chi2_statistic: The chi-squared statistic
        - p_value: Two-sided p-value
        - significant: Whether difference is significant at alpha level
        - conversion_rate_a: Conversion rate of group A
        - conversion_rate_b: Conversion rate of group B
        - relative_lift: Percentage lift of B over A
    """
    # Build contingency table
    # [[conversions_a, non_conversions_a], [conversions_b, non_conversions_b]]
    contingency_table = np.array([
        [conversions_a, visitors_a - conversions_a],
        [conversions_b, visitors_b - conversions_b]
    ])

    # Perform chi-squared test
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)

    # Calculate rates
    rate_a = conversions_a / visitors_a
    rate_b = conversions_b / visitors_b

    # Calculate relative lift
    if rate_a > 0:
        lift = ((rate_b - rate_a) / rate_a) * 100
    else:
        lift = float('inf') if rate_b > 0 else 0.0

    return {
        'chi2_statistic': float(chi2),
        'p_value': float(p_value),
        'significant': p_value < alpha,
        'conversion_rate_a': float(rate_a),
        'conversion_rate_b': float(rate_b),
        'relative_lift': float(lift),
        'absolute_lift': float(rate_b - rate_a),
        'visitors_a': visitors_a,
        'visitors_b': visitors_b,
        'conversions_a': conversions_a,
        'conversions_b': conversions_b
    }


def z_test_proportions(
    conversions_a: int,
    visitors_a: int,
    conversions_b: int,
    visitors_b: int,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    Perform z-test for comparing two proportions.

    Tests whether the conversion rates in two groups differ significantly
    using a normal approximation.

    Args:
        conversions_a: Number of conversions in group A
        visitors_a: Total visitors in group A
        conversions_b: Number of conversions in group B
        visitors_b: Total visitors in group B
        alpha: Significance level (default 0.05)

    Returns:
        Dictionary with test results:
        - z_statistic: The z-statistic value
        - p_value: Two-sided p-value
        - significant: Whether difference is significant at alpha level
        - confidence_interval: 95% CI for the difference in proportions
    """
    # Calculate proportions
    p1 = conversions_a / visitors_a
    p2 = conversions_b / visitors_b

    # Pooled proportion under null hypothesis
    p_pooled = (conversions_a + conversions_b) / (visitors_a + visitors_b)

    # Standard error
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/visitors_a + 1/visitors_b))

    # Z-statistic
    if se > 0:
        z_stat = (p2 - p1) / se
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    else:
        z_stat = 0.0
        p_value = 1.0

    # Confidence interval for the difference
    z_crit = stats.norm.ppf(1 - alpha/2)
    se_diff = np.sqrt(p1*(1-p1)/visitors_a + p2*(1-p2)/visitors_b)
    diff = p2 - p1
    ci_lower = diff - z_crit * se_diff
    ci_upper = diff + z_crit * se_diff

    return {
        'z_statistic': float(z_stat),
        'p_value': float(p_value),
        'significant': p_value < alpha,
        'confidence_interval': (float(ci_lower), float(ci_upper)),
        'proportion_a': float(p1),
        'proportion_b': float(p2),
        'difference': float(diff),
        'standard_error': float(se_diff)
    }


def mann_whitney_test(
    group_a: np.ndarray,
    group_b: np.ndarray,
    alpha: float = 0.05,
    alternative: str = 'two-sided'
) -> Dict[str, Any]:
    """
    Perform Mann-Whitney U test (non-parametric alternative to t-test).

    Tests whether the distributions of two groups differ. Useful when
    data is not normally distributed.

    Args:
        group_a: Array of values for group A (control)
        group_b: Array of values for group B (treatment)
        alpha: Significance level (default 0.05)
        alternative: 'two-sided', 'less', or 'greater'

    Returns:
        Dictionary with test results:
        - u_statistic: The U statistic
        - p_value: P-value
        - significant: Whether difference is significant at alpha level
        - median_a: Median of group A
        - median_b: Median of group B
    """
    group_a = np.asarray(group_a)
    group_b = np.asarray(group_b)

    # Perform Mann-Whitney U test
    result = stats.mannwhitneyu(group_a, group_b, alternative=alternative)

    return {
        'u_statistic': float(result.statistic),
        'p_value': float(result.pvalue),
        'significant': result.pvalue < alpha,
        'median_a': float(np.median(group_a)),
        'median_b': float(np.median(group_b)),
        'mean_a': float(np.mean(group_a)),
        'mean_b': float(np.mean(group_b)),
        'n_a': len(group_a),
        'n_b': len(group_b)
    }
