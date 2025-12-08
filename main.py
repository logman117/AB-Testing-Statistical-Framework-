#!/usr/bin/env python3
"""
A/B Testing Statistical Framework - Demo Script

This script demonstrates the complete A/B testing framework including:
1. Frequentist statistical tests
2. Bayesian A/B testing
3. Power analysis
4. Multiple testing corrections
5. Visualizations

Example scenario:
- Control (A): 1000 visitors, 120 conversions (12% rate)
- Treatment (B): 1000 visitors, 145 conversions (14.5% rate)
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from src.frequentist import (
    two_sample_ttest,
    chi_squared_test,
    z_test_proportions,
    mann_whitney_test,
)
from src.bayesian import (
    BetaBinomialModel,
    posterior_probability,
    credible_interval,
    probability_b_beats_a,
    expected_loss,
)
from src.power_analysis import (
    sample_size_calculator,
    minimum_detectable_effect,
    statistical_power,
)
from src.corrections import (
    bonferroni_correction,
    benjamini_hochberg,
    sequential_testing,
)
from src.utils import (
    relative_lift,
    confidence_interval,
    ABTestResult,
    recommendation_engine,
    format_percentage,
)
from src.visualization import (
    plot_conversion_rates,
    plot_posterior_distributions,
    plot_power_curve,
    plot_sequential_analysis,
    plot_ab_test_summary,
)


def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def run_example_ab_test():
    """Run the example A/B test from the project specification."""
    print_section("A/B TEST ANALYSIS")

    # Example data from spec
    conversions_a = 120
    visitors_a = 1000
    conversions_b = 145
    visitors_b = 1000

    rate_a = conversions_a / visitors_a
    rate_b = conversions_b / visitors_b

    print(f"\nTest Data:")
    print(f"  Control (A):   {conversions_a:,} conversions / {visitors_a:,} visitors = {rate_a*100:.2f}%")
    print(f"  Treatment (B): {conversions_b:,} conversions / {visitors_b:,} visitors = {rate_b*100:.2f}%")
    print(f"  Observed Lift: {relative_lift(rate_a, rate_b):.2f}%")

    # =========================================================================
    # FREQUENTIST ANALYSIS
    # =========================================================================
    print_section("FREQUENTIST ANALYSIS")

    # Chi-squared test
    chi2_result = chi_squared_test(
        conversions_a=conversions_a, visitors_a=visitors_a,
        conversions_b=conversions_b, visitors_b=visitors_b
    )
    print(f"\n1. Chi-Squared Test:")
    print(f"   Chi2 Statistic: {chi2_result['chi2_statistic']:.4f}")
    print(f"   P-value:        {chi2_result['p_value']:.4f}")
    print(f"   Significant:    {'Yes' if chi2_result['significant'] else 'No'} (alpha=0.05)")

    # Z-test for proportions
    z_result = z_test_proportions(
        conversions_a=conversions_a, visitors_a=visitors_a,
        conversions_b=conversions_b, visitors_b=visitors_b
    )
    print(f"\n2. Z-Test for Proportions:")
    print(f"   Z Statistic:    {z_result['z_statistic']:.4f}")
    print(f"   P-value:        {z_result['p_value']:.4f}")
    print(f"   95% CI for diff: [{z_result['confidence_interval'][0]*100:.2f}%, {z_result['confidence_interval'][1]*100:.2f}%]")
    print(f"   Significant:    {'Yes' if z_result['significant'] else 'No'} (alpha=0.05)")

    # Simulate continuous data for t-test and Mann-Whitney
    np.random.seed(42)
    revenue_a = np.random.normal(50, 15, visitors_a)
    revenue_b = np.random.normal(52, 15, visitors_b)

    t_result = two_sample_ttest(revenue_a, revenue_b)
    print(f"\n3. Two-Sample T-Test (Revenue per Visitor):")
    print(f"   Mean A:         ${t_result['mean_a']:.2f}")
    print(f"   Mean B:         ${t_result['mean_b']:.2f}")
    print(f"   T Statistic:    {t_result['t_statistic']:.4f}")
    print(f"   P-value:        {t_result['p_value']:.4f}")
    print(f"   Effect Size:    {t_result['effect_size']:.4f} (Cohen's d)")
    print(f"   Significant:    {'Yes' if t_result['significant'] else 'No'} (alpha=0.05)")

    mw_result = mann_whitney_test(revenue_a, revenue_b)
    print(f"\n4. Mann-Whitney U Test (Non-parametric):")
    print(f"   U Statistic:    {mw_result['u_statistic']:.2f}")
    print(f"   P-value:        {mw_result['p_value']:.4f}")
    print(f"   Significant:    {'Yes' if mw_result['significant'] else 'No'} (alpha=0.05)")

    # =========================================================================
    # BAYESIAN ANALYSIS
    # =========================================================================
    print_section("BAYESIAN ANALYSIS")

    # Beta-Binomial model for Control
    model_a = BetaBinomialModel(prior_alpha=1, prior_beta=1)
    model_a.update(successes=conversions_a, trials=visitors_a)

    # Beta-Binomial model for Treatment
    model_b = BetaBinomialModel(prior_alpha=1, prior_beta=1)
    model_b.update(successes=conversions_b, trials=visitors_b)

    print(f"\n1. Posterior Parameters:")
    print(f"   Control (A):   Beta({model_a.posterior_alpha}, {model_a.posterior_beta})")
    print(f"   Treatment (B): Beta({model_b.posterior_alpha}, {model_b.posterior_beta})")

    print(f"\n2. Posterior Estimates:")
    print(f"   Control Mean:     {model_a.posterior_mean()*100:.2f}%")
    print(f"   Treatment Mean:   {model_b.posterior_mean()*100:.2f}%")
    print(f"   Control Mode:     {model_a.posterior_mode()*100:.2f}%")
    print(f"   Treatment Mode:   {model_b.posterior_mode()*100:.2f}%")

    # Credible intervals
    ci_a = credible_interval(conversions_a, visitors_a, credibility=0.95)
    ci_b = credible_interval(conversions_b, visitors_b, credibility=0.95)
    print(f"\n3. 95% Credible Intervals:")
    print(f"   Control (A):   [{ci_a[0]*100:.2f}%, {ci_a[1]*100:.2f}%]")
    print(f"   Treatment (B): [{ci_b[0]*100:.2f}%, {ci_b[1]*100:.2f}%]")

    # Probability calculations
    prob_b_beats_a = probability_b_beats_a(
        successes_a=conversions_a, trials_a=visitors_a,
        successes_b=conversions_b, trials_b=visitors_b
    )
    print(f"\n4. Probability Calculations:")
    print(f"   P(B > A):      {prob_b_beats_a*100:.2f}%")

    prob_b_beats_a_10pct = probability_b_beats_a(
        successes_a=conversions_a, trials_a=visitors_a,
        successes_b=conversions_b, trials_b=visitors_b,
        min_lift=0.10  # 10% relative lift
    )
    print(f"   P(B > A by 10%): {prob_b_beats_a_10pct*100:.2f}%")

    # Expected loss
    loss_a, loss_b = expected_loss(
        successes_a=conversions_a, trials_a=visitors_a,
        successes_b=conversions_b, trials_b=visitors_b
    )
    print(f"\n5. Expected Loss:")
    print(f"   If choose A:   {loss_a*100:.4f} percentage points")
    print(f"   If choose B:   {loss_b*100:.4f} percentage points")
    print(f"   Recommendation: {'Choose B (lower expected loss)' if loss_b < loss_a else 'Choose A (lower expected loss)'}")

    # =========================================================================
    # POWER ANALYSIS
    # =========================================================================
    print_section("POWER ANALYSIS")

    # Sample size calculation
    n_required = sample_size_calculator(
        baseline_rate=0.10,
        minimum_detectable_effect=0.02,
        power=0.80,
        alpha=0.05
    )
    print(f"\n1. Sample Size Requirements:")
    print(f"   To detect 2% absolute lift from 10% baseline:")
    print(f"   Required n per group: {n_required:,}")

    # MDE for current sample
    current_mde = minimum_detectable_effect(
        sample_size=visitors_a,
        baseline_rate=rate_a,
        power=0.80,
        alpha=0.05
    )
    print(f"\n2. Minimum Detectable Effect (for n={visitors_a:,}):")
    print(f"   MDE: {current_mde*100:.2f} percentage points")
    print(f"   Relative MDE: {(current_mde/rate_a)*100:.1f}%")

    # Current power
    observed_effect = rate_b - rate_a
    current_power = statistical_power(
        sample_size=visitors_a,
        baseline_rate=rate_a,
        effect_size=observed_effect,
        alpha=0.05
    )
    print(f"\n3. Statistical Power (for observed effect of {observed_effect*100:.1f}pp):")
    print(f"   Power: {current_power*100:.1f}%")

    # =========================================================================
    # MULTIPLE TESTING CORRECTIONS
    # =========================================================================
    print_section("MULTIPLE TESTING CORRECTIONS")

    # Example: testing 5 metrics
    p_values = [0.01, 0.03, 0.06, 0.10, 0.25]
    metrics = ['Conversion', 'Revenue', 'Time on Site', 'Bounce Rate', 'Page Views']

    print(f"\n1. Original P-values (5 metrics tested):")
    for metric, p in zip(metrics, p_values):
        sig = '*' if p < 0.05 else ''
        print(f"   {metric:15}: p = {p:.3f} {sig}")

    # Bonferroni
    bonf_alpha = bonferroni_correction(alpha=0.05, n_tests=5)
    bonf_pvals = bonferroni_correction(p_values=p_values)
    print(f"\n2. Bonferroni Correction:")
    print(f"   Adjusted alpha: {bonf_alpha:.3f}")
    print(f"   Adjusted p-values:")
    for metric, p in zip(metrics, bonf_pvals):
        sig = '*' if p < 0.05 else ''
        print(f"   {metric:15}: p = {p:.3f} {sig}")

    # Benjamini-Hochberg
    bh_pvals = benjamini_hochberg(p_values)
    print(f"\n3. Benjamini-Hochberg (FDR) Correction:")
    for metric, p in zip(metrics, bh_pvals):
        sig = '*' if p < 0.05 else ''
        print(f"   {metric:15}: p = {p:.3f} {sig}")

    # Sequential testing
    print(f"\n4. Sequential Testing (Early Stopping Check):")
    seq_result = sequential_testing(
        successes_a=conversions_a, trials_a=visitors_a,
        successes_b=conversions_b, trials_b=visitors_b
    )
    print(f"   Z-score:       {seq_result['z_score']:.4f}")
    print(f"   Can stop:      {'Yes' if seq_result['can_stop'] else 'No'}")
    print(f"   Recommendation: {seq_result['recommendation']}")

    # =========================================================================
    # FINAL RECOMMENDATION
    # =========================================================================
    print_section("FINAL RECOMMENDATION")

    recommendation = recommendation_engine(
        p_value=z_result['p_value'],
        bayesian_prob=prob_b_beats_a,
        relative_lift=chi2_result['relative_lift'],
        sample_size=visitors_a + visitors_b,
        min_sample_size=1000
    )

    print(f"\n{recommendation}")

    # Create comprehensive result object
    result = ABTestResult(
        conversion_rate_a=rate_a,
        conversion_rate_b=rate_b,
        relative_lift=chi2_result['relative_lift'],
        p_value=z_result['p_value'],
        confidence_interval_a=ci_a,
        confidence_interval_b=ci_b,
        is_significant=z_result['significant'],
        recommendation=recommendation,
        bayesian_probability=prob_b_beats_a,
        sample_size_a=visitors_a,
        sample_size_b=visitors_b
    )

    print(f"\nInterpretation:")
    if result.is_significant:
        print(f"  - The {result.relative_lift:.1f}% lift IS statistically significant (p={result.p_value:.4f})")
        print(f"  - Bayesian probability B beats A: {result.bayesian_probability*100:.1f}%")
        print(f"  - We can confidently recommend implementing Treatment B")
    else:
        print(f"  - The {result.relative_lift:.1f}% lift is NOT statistically significant (p={result.p_value:.4f})")
        print(f"  - Bayesian probability B beats A: {result.bayesian_probability*100:.1f}%")
        print(f"  - Consider running the test longer or with more traffic")

    return result


def generate_visualizations(conversions_a: int, visitors_a: int,
                           conversions_b: int, visitors_b: int):
    """Generate and save all visualizations."""
    print_section("GENERATING VISUALIZATIONS")

    # Create results directory if it doesn't exist
    os.makedirs('results', exist_ok=True)

    # 1. Conversion rates plot
    print("\n  Generating conversion_rates.png...")
    fig1 = plot_conversion_rates(
        conversions_a=conversions_a, visitors_a=visitors_a,
        conversions_b=conversions_b, visitors_b=visitors_b,
        save_path='results/conversion_rates.png'
    )
    plt.close(fig1)

    # 2. Posterior distributions
    print("  Generating posterior_distributions.png...")
    fig2 = plot_posterior_distributions(
        successes_a=conversions_a, trials_a=visitors_a,
        successes_b=conversions_b, trials_b=visitors_b,
        show_probability=True,
        save_path='results/posterior_distributions.png'
    )
    plt.close(fig2)

    # 3. Power curve
    print("  Generating power_curve.png...")
    effect_sizes = np.linspace(0.01, 0.10, 20)
    fig3 = plot_power_curve(
        baseline_rate=0.10,
        effect_sizes=effect_sizes,
        sample_sizes=[500, 1000, 2000, 5000],
        save_path='results/power_curve.png'
    )
    plt.close(fig3)

    # 4. Sequential analysis
    print("  Generating sequential_analysis.png...")
    np.random.seed(42)
    n_days = 30
    daily_visitors = 100

    cumulative_a = np.zeros(n_days)
    cumulative_b = np.zeros(n_days)
    cumulative_n = np.zeros(n_days)

    for day in range(n_days):
        new_conversions_a = np.random.binomial(daily_visitors, 0.10)
        new_conversions_b = np.random.binomial(daily_visitors, 0.12)

        cumulative_a[day] = cumulative_a[day-1] + new_conversions_a if day > 0 else new_conversions_a
        cumulative_b[day] = cumulative_b[day-1] + new_conversions_b if day > 0 else new_conversions_b
        cumulative_n[day] = (day + 1) * daily_visitors

    fig4 = plot_sequential_analysis(
        cumulative_conversions_a=cumulative_a,
        cumulative_conversions_b=cumulative_b,
        cumulative_visitors=cumulative_n,
        show_boundaries=True,
        save_path='results/sequential_analysis.png'
    )
    plt.close(fig4)

    # 5. Comprehensive summary
    print("  Generating ab_test_summary.png...")
    fig5 = plot_ab_test_summary(
        conversions_a=conversions_a, visitors_a=visitors_a,
        conversions_b=conversions_b, visitors_b=visitors_b,
        save_path='results/ab_test_summary.png'
    )
    plt.close(fig5)

    print("\n  All visualizations saved to results/ directory!")


def main():
    """Main entry point."""
    print("\n" + "=" * 60)
    print("  A/B TESTING STATISTICAL FRAMEWORK")
    print("  Project 14 - AI/ML Portfolio")
    print("=" * 60)

    # Run the example A/B test
    result = run_example_ab_test()

    # Generate visualizations
    generate_visualizations(
        conversions_a=120, visitors_a=1000,
        conversions_b=145, visitors_b=1000
    )

    print_section("COMPLETE")
    print("\nAll analysis complete! Check the results/ folder for visualizations.")


if __name__ == "__main__":
    main()
