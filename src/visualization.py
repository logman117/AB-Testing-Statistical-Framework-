"""Visualization module for A/B testing."""

from typing import Optional, List, Union
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats


def plot_conversion_rates(
    conversions_a: int,
    visitors_a: int,
    conversions_b: int,
    visitors_b: int,
    label_a: str = "Control (A)",
    label_b: str = "Treatment (B)",
    confidence: float = 0.95,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot conversion rates with confidence intervals.

    Args:
        conversions_a: Conversions in group A
        visitors_a: Visitors in group A
        conversions_b: Conversions in group B
        visitors_b: Visitors in group B
        label_a: Label for group A
        label_b: Label for group B
        confidence: Confidence level for intervals
        save_path: Path to save the figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Calculate rates
    rate_a = conversions_a / visitors_a
    rate_b = conversions_b / visitors_b

    # Calculate Wilson confidence intervals
    z = stats.norm.ppf(1 - (1 - confidence) / 2)

    def wilson_ci(p, n):
        denominator = 1 + z**2 / n
        centre = p + z**2 / (2 * n)
        adjust = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
        return ((centre - adjust) / denominator, (centre + adjust) / denominator)

    ci_a = wilson_ci(rate_a, visitors_a)
    ci_b = wilson_ci(rate_b, visitors_b)

    # Plot bars
    x = [0, 1]
    rates = [rate_a, rate_b]
    colors = ['#3498db', '#e74c3c']
    labels = [label_a, label_b]

    bars = ax.bar(x, rates, color=colors, alpha=0.7, width=0.5)

    # Add error bars
    yerr_a = [[rate_a - ci_a[0]], [ci_a[1] - rate_a]]
    yerr_b = [[rate_b - ci_b[0]], [ci_b[1] - rate_b]]

    ax.errorbar(0, rate_a, yerr=yerr_a, color='black', capsize=5, capthick=2)
    ax.errorbar(1, rate_b, yerr=yerr_b, color='black', capsize=5, capthick=2)

    # Add value labels
    for i, (rate, ci) in enumerate([(rate_a, ci_a), (rate_b, ci_b)]):
        ax.text(i, rate + 0.01, f'{rate*100:.2f}%', ha='center', va='bottom', fontsize=12, fontweight='bold')
        ax.text(i, ci[0] - 0.01, f'{ci[0]*100:.2f}%', ha='center', va='top', fontsize=9, color='gray')
        ax.text(i, ci[1] + 0.005, f'{ci[1]*100:.2f}%', ha='center', va='bottom', fontsize=9, color='gray')

    # Formatting
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel('Conversion Rate', fontsize=12)
    ax.set_title('A/B Test Conversion Rates with 95% CI', fontsize=14, fontweight='bold')
    ax.set_ylim(0, max(ci_a[1], ci_b[1]) * 1.2)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.1f}%'))

    # Add lift annotation
    lift = ((rate_b - rate_a) / rate_a) * 100 if rate_a > 0 else 0
    lift_color = '#27ae60' if lift > 0 else '#e74c3c'
    ax.annotate(f'Lift: {lift:+.2f}%', xy=(0.5, max(rate_a, rate_b)),
                xytext=(0.5, max(ci_a[1], ci_b[1]) * 1.1),
                ha='center', fontsize=11, color=lift_color, fontweight='bold')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_posterior_distributions(
    successes_a: int,
    trials_a: int,
    successes_b: int,
    trials_b: int,
    label_a: str = "Control (A)",
    label_b: str = "Treatment (B)",
    show_probability: bool = True,
    prior_alpha: float = 1,
    prior_beta: float = 1,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot posterior distributions for Bayesian A/B test.

    Args:
        successes_a: Conversions in group A
        trials_a: Visitors in group A
        successes_b: Conversions in group B
        trials_b: Visitors in group B
        label_a: Label for group A
        label_b: Label for group B
        show_probability: Whether to show P(B > A)
        prior_alpha: Prior alpha parameter
        prior_beta: Prior beta parameter
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Posterior parameters
    alpha_a = prior_alpha + successes_a
    beta_a = prior_beta + (trials_a - successes_a)
    alpha_b = prior_alpha + successes_b
    beta_b = prior_beta + (trials_b - successes_b)

    # Create x range for plotting
    x = np.linspace(0, 0.3, 1000)

    # Plot posteriors
    y_a = stats.beta.pdf(x, alpha_a, beta_a)
    y_b = stats.beta.pdf(x, alpha_b, beta_b)

    ax.fill_between(x, y_a, alpha=0.4, color='#3498db', label=label_a)
    ax.fill_between(x, y_b, alpha=0.4, color='#e74c3c', label=label_b)
    ax.plot(x, y_a, color='#3498db', linewidth=2)
    ax.plot(x, y_b, color='#e74c3c', linewidth=2)

    # Add vertical lines for means
    mean_a = alpha_a / (alpha_a + beta_a)
    mean_b = alpha_b / (alpha_b + beta_b)
    ax.axvline(mean_a, color='#3498db', linestyle='--', linewidth=1.5, alpha=0.8)
    ax.axvline(mean_b, color='#e74c3c', linestyle='--', linewidth=1.5, alpha=0.8)

    # Calculate probability B > A
    if show_probability:
        samples_a = np.random.beta(alpha_a, beta_a, 100000)
        samples_b = np.random.beta(alpha_b, beta_b, 100000)
        prob_b_wins = np.mean(samples_b > samples_a)

        ax.text(0.95, 0.95, f'P(B > A) = {prob_b_wins:.1%}',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=12, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Formatting
    ax.set_xlabel('Conversion Rate', fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title('Posterior Distributions of Conversion Rates', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.1f}%'))

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_power_curve(
    baseline_rate: float,
    effect_sizes: np.ndarray,
    sample_size: int = None,
    sample_sizes: List[int] = None,
    alpha: float = 0.05,
    save_path: Optional[str] = None,
    figsize: tuple = (10, 6)
) -> plt.Figure:
    """
    Plot power curve showing power vs effect size.

    Args:
        baseline_rate: Baseline conversion rate
        effect_sizes: Array of effect sizes to evaluate
        sample_size: Single sample size (if not using multiple)
        sample_sizes: List of sample sizes to compare
        alpha: Significance level
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    from .power_analysis import statistical_power

    fig, ax = plt.subplots(figsize=figsize)

    if sample_sizes is None:
        sample_sizes = [sample_size] if sample_size else [1000]

    colors = plt.cm.viridis(np.linspace(0, 0.8, len(sample_sizes)))

    for n, color in zip(sample_sizes, colors):
        powers = [statistical_power(n, baseline_rate, es, alpha) for es in effect_sizes]
        ax.plot(effect_sizes * 100, powers, color=color, linewidth=2, label=f'n = {n:,}')

    # Add 80% power line
    ax.axhline(0.8, color='gray', linestyle='--', alpha=0.7, label='80% power')

    # Formatting
    ax.set_xlabel('Effect Size (percentage points)', fontsize=12)
    ax.set_ylabel('Statistical Power', fontsize=12)
    ax.set_title(f'Power Curve (baseline rate = {baseline_rate*100:.1f}%)', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1)
    ax.set_xlim(effect_sizes[0] * 100, effect_sizes[-1] * 100)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_sequential_analysis(
    cumulative_conversions_a: np.ndarray,
    cumulative_conversions_b: np.ndarray,
    cumulative_visitors: np.ndarray,
    alpha: float = 0.05,
    show_boundaries: bool = False,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6)
) -> plt.Figure:
    """
    Plot sequential analysis showing test progression over time.

    Args:
        cumulative_conversions_a: Cumulative conversions in A over time
        cumulative_conversions_b: Cumulative conversions in B over time
        cumulative_visitors: Cumulative visitors per group over time
        alpha: Significance level
        show_boundaries: Whether to show stopping boundaries
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    # Plot 1: Cumulative conversion rates
    ax1 = axes[0]

    rates_a = cumulative_conversions_a / cumulative_visitors
    rates_b = cumulative_conversions_b / cumulative_visitors

    ax1.plot(cumulative_visitors, rates_a * 100, color='#3498db', linewidth=2, label='Control (A)')
    ax1.plot(cumulative_visitors, rates_b * 100, color='#e74c3c', linewidth=2, label='Treatment (B)')

    ax1.set_xlabel('Sample Size (per group)', fontsize=11)
    ax1.set_ylabel('Conversion Rate (%)', fontsize=11)
    ax1.set_title('Cumulative Conversion Rates', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Z-score over time
    ax2 = axes[1]

    z_scores = []
    for i in range(len(cumulative_visitors)):
        if cumulative_visitors[i] == 0:
            z_scores.append(0)
            continue

        p_a = cumulative_conversions_a[i] / cumulative_visitors[i]
        p_b = cumulative_conversions_b[i] / cumulative_visitors[i]
        p_pooled = (cumulative_conversions_a[i] + cumulative_conversions_b[i]) / (2 * cumulative_visitors[i])

        se = np.sqrt(2 * p_pooled * (1 - p_pooled) / cumulative_visitors[i])
        z = (p_b - p_a) / se if se > 0 else 0
        z_scores.append(z)

    ax2.plot(cumulative_visitors, z_scores, color='#9b59b6', linewidth=2)

    # Add significance boundaries
    if show_boundaries:
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ax2.axhline(z_crit, color='green', linestyle='--', label=f'+{z_crit:.2f} (α={alpha})')
        ax2.axhline(-z_crit, color='green', linestyle='--', label=f'-{z_crit:.2f}')
        ax2.axhline(0, color='gray', linestyle='-', alpha=0.5)
        ax2.fill_between(cumulative_visitors, -z_crit, z_crit, alpha=0.1, color='gray')

    ax2.set_xlabel('Sample Size (per group)', fontsize=11)
    ax2.set_ylabel('Z-Score', fontsize=11)
    ax2.set_title('Test Statistic Over Time', fontsize=12, fontweight='bold')
    if show_boundaries:
        ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig


def plot_ab_test_summary(
    conversions_a: int,
    visitors_a: int,
    conversions_b: int,
    visitors_b: int,
    save_path: Optional[str] = None,
    figsize: tuple = (14, 10)
) -> plt.Figure:
    """
    Create a comprehensive A/B test summary visualization.

    Args:
        conversions_a: Conversions in group A
        visitors_a: Visitors in group A
        conversions_b: Conversions in group B
        visitors_b: Visitors in group B
        save_path: Path to save figure
        figsize: Figure size

    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=figsize)

    # Create grid
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    # Plot 1: Conversion rates with CI
    ax1 = fig.add_subplot(gs[0, 0])
    rate_a = conversions_a / visitors_a
    rate_b = conversions_b / visitors_b

    z = stats.norm.ppf(0.975)

    def wilson_ci(p, n):
        denominator = 1 + z**2 / n
        centre = p + z**2 / (2 * n)
        adjust = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
        return ((centre - adjust) / denominator, (centre + adjust) / denominator)

    ci_a = wilson_ci(rate_a, visitors_a)
    ci_b = wilson_ci(rate_b, visitors_b)

    ax1.bar([0, 1], [rate_a * 100, rate_b * 100], color=['#3498db', '#e74c3c'], alpha=0.7, width=0.5)
    ax1.errorbar(0, rate_a * 100, yerr=[[rate_a * 100 - ci_a[0] * 100], [ci_a[1] * 100 - rate_a * 100]], color='black', capsize=5)
    ax1.errorbar(1, rate_b * 100, yerr=[[rate_b * 100 - ci_b[0] * 100], [ci_b[1] * 100 - rate_b * 100]], color='black', capsize=5)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(['Control (A)', 'Treatment (B)'])
    ax1.set_ylabel('Conversion Rate (%)')
    ax1.set_title('Conversion Rates with 95% CI', fontweight='bold')

    # Plot 2: Posterior distributions
    ax2 = fig.add_subplot(gs[0, 1])
    alpha_a, beta_a = 1 + conversions_a, 1 + (visitors_a - conversions_a)
    alpha_b, beta_b = 1 + conversions_b, 1 + (visitors_b - conversions_b)

    x = np.linspace(0, 0.25, 1000)
    ax2.fill_between(x, stats.beta.pdf(x, alpha_a, beta_a), alpha=0.4, color='#3498db', label='Control (A)')
    ax2.fill_between(x, stats.beta.pdf(x, alpha_b, beta_b), alpha=0.4, color='#e74c3c', label='Treatment (B)')
    ax2.set_xlabel('Conversion Rate')
    ax2.set_ylabel('Density')
    ax2.set_title('Posterior Distributions', fontweight='bold')
    ax2.legend()
    ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.0f}%'))

    # Plot 3: Effect size and lift
    ax3 = fig.add_subplot(gs[1, 0])
    lift = ((rate_b - rate_a) / rate_a) * 100 if rate_a > 0 else 0
    abs_lift = (rate_b - rate_a) * 100

    metrics = ['Relative Lift', 'Absolute Lift']
    values = [lift, abs_lift]
    colors = ['#27ae60' if v > 0 else '#e74c3c' for v in values]

    bars = ax3.barh(metrics, values, color=colors, alpha=0.7)
    ax3.axvline(0, color='black', linewidth=0.5)
    ax3.set_xlabel('Change (%)')
    ax3.set_title('Effect Size', fontweight='bold')

    for bar, val in zip(bars, values):
        ax3.text(val + (1 if val >= 0 else -1), bar.get_y() + bar.get_height()/2,
                f'{val:+.2f}%', va='center', fontsize=10)

    # Plot 4: Summary statistics
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')

    # Calculate statistics
    samples_a = np.random.beta(alpha_a, beta_a, 100000)
    samples_b = np.random.beta(alpha_b, beta_b, 100000)
    prob_b_wins = np.mean(samples_b > samples_a)

    # Z-test p-value
    p_pooled = (conversions_a + conversions_b) / (visitors_a + visitors_b)
    se = np.sqrt(p_pooled * (1 - p_pooled) * (1/visitors_a + 1/visitors_b))
    z_stat = (rate_b - rate_a) / se if se > 0 else 0
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    summary_text = f"""
    SUMMARY STATISTICS
    ══════════════════════════════════════

    Control (A):     {rate_a*100:.2f}% ({conversions_a:,}/{visitors_a:,})
    Treatment (B):   {rate_b*100:.2f}% ({conversions_b:,}/{visitors_b:,})

    Relative Lift:   {lift:+.2f}%
    Absolute Lift:   {abs_lift:+.2f} pp

    ══════════════════════════════════════

    FREQUENTIST ANALYSIS
    Z-statistic:     {z_stat:.3f}
    P-value:         {p_value:.4f}
    Significant:     {'Yes ✓' if p_value < 0.05 else 'No ✗'} (α=0.05)

    BAYESIAN ANALYSIS
    P(B > A):        {prob_b_wins:.1%}

    ══════════════════════════════════════

    RECOMMENDATION
    {'→ Choose Treatment (B)' if p_value < 0.05 and lift > 0 else '→ Choose Control (A)' if p_value < 0.05 and lift < 0 else '→ Need more data'}
    """

    ax4.text(0.1, 0.95, summary_text, transform=ax4.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    plt.suptitle('A/B Test Analysis Summary', fontsize=16, fontweight='bold', y=1.02)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    return fig
