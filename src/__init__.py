"""A/B Testing Statistical Framework."""

from .frequentist import (
    two_sample_ttest,
    chi_squared_test,
    z_test_proportions,
    mann_whitney_test,
)
from .bayesian import (
    BetaBinomialModel,
    posterior_probability,
    credible_interval,
    probability_b_beats_a,
)
from .power_analysis import (
    sample_size_calculator,
    minimum_detectable_effect,
    statistical_power,
)
from .corrections import (
    bonferroni_correction,
    benjamini_hochberg,
    sequential_testing,
)
from .utils import (
    cohens_d,
    relative_lift,
    confidence_interval,
    ABTestResult,
    recommendation_engine,
)

__all__ = [
    # Frequentist
    "two_sample_ttest",
    "chi_squared_test",
    "z_test_proportions",
    "mann_whitney_test",
    # Bayesian
    "BetaBinomialModel",
    "posterior_probability",
    "credible_interval",
    "probability_b_beats_a",
    # Power Analysis
    "sample_size_calculator",
    "minimum_detectable_effect",
    "statistical_power",
    # Corrections
    "bonferroni_correction",
    "benjamini_hochberg",
    "sequential_testing",
    # Utils
    "cohens_d",
    "relative_lift",
    "confidence_interval",
    "ABTestResult",
    "recommendation_engine",
]
