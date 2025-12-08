"""Tests for visualization module."""

import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.visualization import (
    plot_conversion_rates,
    plot_posterior_distributions,
    plot_power_curve,
    plot_sequential_analysis,
    plot_ab_test_summary,
)


class TestPlotConversionRates:
    """Tests for conversion rate plotting."""

    def test_plot_conversion_rates_returns_figure(self):
        """Test that plot returns a matplotlib figure."""
        fig = plot_conversion_rates(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_conversion_rates_with_labels(self):
        """Test that plot includes custom labels."""
        fig = plot_conversion_rates(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000,
            label_a="Control",
            label_b="Treatment"
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_conversion_rates_saves_to_file(self, tmp_path):
        """Test that plot can be saved to file."""
        filepath = tmp_path / "conversion_rates.png"

        fig = plot_conversion_rates(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000,
            save_path=str(filepath)
        )

        assert filepath.exists()
        plt.close(fig)


class TestPlotPosteriorDistributions:
    """Tests for posterior distribution plotting."""

    def test_plot_posterior_returns_figure(self):
        """Test that plot returns a matplotlib figure."""
        fig = plot_posterior_distributions(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_posterior_with_probability(self):
        """Test that plot shows probability B beats A."""
        fig = plot_posterior_distributions(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000,
            show_probability=True
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_posterior_saves_to_file(self, tmp_path):
        """Test that plot can be saved to file."""
        filepath = tmp_path / "posteriors.png"

        fig = plot_posterior_distributions(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000,
            save_path=str(filepath)
        )

        assert filepath.exists()
        plt.close(fig)


class TestPlotPowerCurve:
    """Tests for power curve plotting."""

    def test_plot_power_curve_returns_figure(self):
        """Test that plot returns a matplotlib figure."""
        fig = plot_power_curve(
            baseline_rate=0.10,
            effect_sizes=np.linspace(0.01, 0.10, 10),
            sample_size=1000
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_power_curve_multiple_sample_sizes(self):
        """Test power curve with multiple sample sizes."""
        fig = plot_power_curve(
            baseline_rate=0.10,
            effect_sizes=np.linspace(0.01, 0.10, 10),
            sample_sizes=[500, 1000, 2000]
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_power_curve_saves_to_file(self, tmp_path):
        """Test that plot can be saved to file."""
        filepath = tmp_path / "power_curve.png"

        fig = plot_power_curve(
            baseline_rate=0.10,
            effect_sizes=np.linspace(0.01, 0.10, 10),
            sample_size=1000,
            save_path=str(filepath)
        )

        assert filepath.exists()
        plt.close(fig)


class TestPlotSequentialAnalysis:
    """Tests for sequential analysis plotting."""

    def test_plot_sequential_returns_figure(self):
        """Test that plot returns a matplotlib figure."""
        # Simulate sequential data
        np.random.seed(42)
        n_points = 50
        cumulative_a = np.cumsum(np.random.binomial(1, 0.10, n_points))
        cumulative_b = np.cumsum(np.random.binomial(1, 0.12, n_points))
        trials = np.arange(1, n_points + 1)

        fig = plot_sequential_analysis(
            cumulative_conversions_a=cumulative_a,
            cumulative_conversions_b=cumulative_b,
            cumulative_visitors=trials
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_sequential_with_boundaries(self):
        """Test sequential plot with stopping boundaries."""
        np.random.seed(42)
        n_points = 50
        cumulative_a = np.cumsum(np.random.binomial(1, 0.10, n_points))
        cumulative_b = np.cumsum(np.random.binomial(1, 0.12, n_points))
        trials = np.arange(1, n_points + 1)

        fig = plot_sequential_analysis(
            cumulative_conversions_a=cumulative_a,
            cumulative_conversions_b=cumulative_b,
            cumulative_visitors=trials,
            show_boundaries=True
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_sequential_saves_to_file(self, tmp_path):
        """Test that plot can be saved to file."""
        filepath = tmp_path / "sequential.png"

        np.random.seed(42)
        n_points = 50
        cumulative_a = np.cumsum(np.random.binomial(1, 0.10, n_points))
        cumulative_b = np.cumsum(np.random.binomial(1, 0.12, n_points))
        trials = np.arange(1, n_points + 1)

        fig = plot_sequential_analysis(
            cumulative_conversions_a=cumulative_a,
            cumulative_conversions_b=cumulative_b,
            cumulative_visitors=trials,
            save_path=str(filepath)
        )

        assert filepath.exists()
        plt.close(fig)


class TestPlotABTestSummary:
    """Tests for comprehensive A/B test summary plot."""

    def test_plot_summary_returns_figure(self):
        """Test that summary plot returns a figure."""
        fig = plot_ab_test_summary(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_summary_includes_all_panels(self):
        """Test that summary includes multiple analysis panels."""
        fig = plot_ab_test_summary(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )

        # Should have multiple subplots
        assert len(fig.axes) >= 2
        plt.close(fig)

    def test_plot_summary_saves_to_file(self, tmp_path):
        """Test that summary can be saved to file."""
        filepath = tmp_path / "summary.png"

        fig = plot_ab_test_summary(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000,
            save_path=str(filepath)
        )

        assert filepath.exists()
        plt.close(fig)


class TestVisualizationIntegration:
    """Integration tests for visualization module."""

    def test_all_plots_can_be_generated(self, tmp_path):
        """Test that all visualization functions work together."""
        # Generate all plots without errors
        plots = []

        # Conversion rates
        fig1 = plot_conversion_rates(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )
        plots.append(fig1)

        # Posteriors
        fig2 = plot_posterior_distributions(
            successes_a=120, trials_a=1000,
            successes_b=145, trials_b=1000
        )
        plots.append(fig2)

        # Power curve
        fig3 = plot_power_curve(
            baseline_rate=0.10,
            effect_sizes=np.linspace(0.01, 0.10, 10),
            sample_size=1000
        )
        plots.append(fig3)

        # Sequential
        np.random.seed(42)
        n_points = 50
        cumulative_a = np.cumsum(np.random.binomial(1, 0.10, n_points))
        cumulative_b = np.cumsum(np.random.binomial(1, 0.12, n_points))
        trials = np.arange(1, n_points + 1)

        fig4 = plot_sequential_analysis(
            cumulative_conversions_a=cumulative_a,
            cumulative_conversions_b=cumulative_b,
            cumulative_visitors=trials
        )
        plots.append(fig4)

        # Summary
        fig5 = plot_ab_test_summary(
            conversions_a=120, visitors_a=1000,
            conversions_b=145, visitors_b=1000
        )
        plots.append(fig5)

        assert len(plots) == 5
        for fig in plots:
            plt.close(fig)
