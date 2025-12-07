# A/B Testing Framework with Statistical Rigor

A comprehensive statistical framework for designing, analyzing, and interpreting A/B tests with proper power analysis, multiple comparison corrections, and sequential testing capabilities. This CPU-optimized project demonstrates deep understanding of statistical inference and experimental design.

## Development Philosophy

### Test-Driven Development (TDD)
This project follows strict TDD principles with comprehensive test coverage for:
- Statistical test correctness (t-tests, chi-square, etc.)
- Power analysis calculations
- Multiple comparison correction methods
- Confidence interval computation
- Sample size determination
- Edge cases (small samples, unequal variances)

### Bayesian Optimization
Implements Bayesian approaches to complement frequentist methods:
- Bayesian A/B testing with prior distributions
- Credible intervals vs. confidence intervals
- Sequential Bayesian analysis for early stopping
- Prior sensitivity analysis
- Posterior probability of superiority

### Hardware Optimization
Leverages Intel Core Ultra 9 285K for computational efficiency:
- Parallel bootstrap resampling across cores
- Vectorized statistical computations
- Efficient simulation studies
- Multi-threaded Monte Carlo methods
- Optimized numerical integration

## Project Overview

This A/B testing framework provides a complete toolkit for experimental analysis, from power calculations and sample size determination through to comprehensive result interpretation. It implements both frequentist and Bayesian approaches with proper statistical rigor.

**Key Features:**
- Power analysis and sample size calculation
- Multiple statistical test implementations
- Multiple comparison corrections (Bonferroni, Holm, FDR)
- Sequential testing with alpha spending
- Bayesian A/B test analysis
- Bootstrap confidence intervals
- Comprehensive visualization suite

## Hardware Optimization

### CPU: Intel Core Ultra 9 285K
**Specifications:** 24 cores (8P+16E) | 5.7GHz Boost | 36MB Cache

**Parallel Bootstrap Resampling:**
```python
import numpy as np
from scipy import stats
from joblib import Parallel, delayed
import multiprocessing as mp

class BootstrapAnalyzer:
    def __init__(self, n_cores=24):
        self.n_cores = n_cores

    def parallel_bootstrap(self, data_a, data_b, n_iterations=10000):
        """
        Parallel bootstrap for confidence intervals
        Distributes resampling across all 24 cores
        """
        def bootstrap_iteration(seed):
            np.random.seed(seed)

            # Resample with replacement
            sample_a = np.random.choice(data_a, size=len(data_a), replace=True)
            sample_b = np.random.choice(data_b, size=len(data_b), replace=True)

            # Calculate statistic of interest
            diff = np.mean(sample_b) - np.mean(sample_a)
            return diff

        # Generate seeds for reproducibility
        seeds = np.random.randint(0, 2**32-1, size=n_iterations)

        # Parallel execution across all cores
        # P-cores handle computation, E-cores assist
        bootstrap_diffs = Parallel(n_jobs=self.n_cores, backend='multiprocessing')(
            delayed(bootstrap_iteration)(seed) for seed in seeds
        )

        # Calculate confidence intervals
        ci_lower = np.percentile(bootstrap_diffs, 2.5)
        ci_upper = np.percentile(bootstrap_diffs, 97.5)

        return {
            'mean_diff': np.mean(bootstrap_diffs),
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'bootstrap_distribution': bootstrap_diffs
        }

# Vectorized statistical tests using NumPy
def vectorized_t_test(data_a, data_b):
    """
    Optimized independent samples t-test
    Uses vectorized operations for speed
    """
    n_a = len(data_a)
    n_b = len(data_b)

    # Vectorized mean and variance calculations
    mean_a = np.mean(data_a)
    mean_b = np.mean(data_b)
    var_a = np.var(data_a, ddof=1)
    var_b = np.var(data_b, ddof=1)

    # Pooled standard error
    pooled_se = np.sqrt(var_a/n_a + var_b/n_b)

    # T-statistic
    t_stat = (mean_b - mean_a) / pooled_se
    df = n_a + n_b - 2

    # P-value (two-tailed)
    p_value = 2 * (1 - stats.t.cdf(np.abs(t_stat), df))

    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'degrees_of_freedom': df,
        'mean_difference': mean_b - mean_a,
        'effect_size': (mean_b - mean_a) / np.sqrt((var_a + var_b) / 2)
    }
```

**Parallel Power Analysis:**
```python
from scipy.stats import norm
import numpy as np
from joblib import Parallel, delayed

class PowerAnalyzer:
    def __init__(self, n_cores=24):
        self.n_cores = n_cores

    def calculate_sample_size(self, effect_size, power=0.8, alpha=0.05):
        """
        Calculate required sample size per group
        Using analytical formula
        """
        z_alpha = norm.ppf(1 - alpha/2)
        z_beta = norm.ppf(power)

        n = 2 * ((z_alpha + z_beta) / effect_size) ** 2
        return int(np.ceil(n))

    def power_curve_simulation(self, effect_sizes, sample_sizes, n_simulations=10000):
        """
        Generate power curves via parallel simulation
        Distributes simulations across all 24 cores
        """
        def simulate_power(effect_size, sample_size, n_sims):
            np.random.seed()
            p_values = []

            for _ in range(n_sims):
                # Simulate data under alternative hypothesis
                control = np.random.normal(0, 1, sample_size)
                treatment = np.random.normal(effect_size, 1, sample_size)

                # Run t-test
                result = vectorized_t_test(control, treatment)
                p_values.append(result['p_value'])

            # Power is proportion of significant results
            power = np.mean(np.array(p_values) < 0.05)
            return power

        # Parallel computation of power curve
        results = Parallel(n_jobs=self.n_cores)(
            delayed(simulate_power)(effect, size, n_simulations)
            for effect in effect_sizes
            for size in sample_sizes
        )

        return np.array(results).reshape(len(effect_sizes), len(sample_sizes))

# Multiple comparison corrections
def parallel_multiple_testing(p_values, method='holm', n_cores=24):
    """
    Apply multiple testing corrections in parallel
    Useful when testing many metrics simultaneously
    """
    from statsmodels.stats.multitest import multipletests

    # For large sets of p-values, parallelize the correction
    if len(p_values) > 1000:
        chunk_size = len(p_values) // n_cores
        chunks = [p_values[i:i+chunk_size]
                  for i in range(0, len(p_values), chunk_size)]

        def correct_chunk(chunk):
            return multipletests(chunk, method=method)[1]

        corrected_chunks = Parallel(n_jobs=n_cores)(
            delayed(correct_chunk)(chunk) for chunk in chunks
        )

        return np.concatenate(corrected_chunks)
    else:
        # For smaller sets, direct computation is faster
        return multipletests(p_values, method=method)[1]
```

**Sequential Testing with Alpha Spending:**
```python
import numpy as np
from scipy.stats import norm

class SequentialTester:
    def __init__(self, alpha=0.05, beta=0.2, n_cores=24):
        self.alpha = alpha
        self.beta = beta
        self.n_cores = n_cores
        self.interim_analyses = []

    def obrien_fleming_boundary(self, k, K):
        """
        O'Brien-Fleming alpha spending function
        k: current interim analysis (1-indexed)
        K: total number of planned analyses
        """
        return 2 * (1 - norm.cdf(norm.ppf(1 - self.alpha/2) / np.sqrt(k/K)))

    def perform_interim_analysis(self, data_a, data_b, analysis_number, total_analyses):
        """
        Conduct interim analysis with appropriate alpha spending
        """
        # Calculate current alpha level
        alpha_k = self.obrien_fleming_boundary(analysis_number, total_analyses)

        # Run test
        result = vectorized_t_test(data_a, data_b)

        # Check against adjusted threshold
        significant = result['p_value'] < alpha_k

        self.interim_analyses.append({
            'analysis_number': analysis_number,
            'sample_size_per_group': len(data_a),
            'p_value': result['p_value'],
            'alpha_threshold': alpha_k,
            'significant': significant,
            'effect_size': result['effect_size']
        })

        return significant, result

    def parallel_sequential_simulations(self, effect_size, max_n, n_looks=5, n_sims=10000):
        """
        Simulate sequential testing procedure
        Evaluate Type I error and power
        """
        def simulate_sequential_trial(seed):
            np.random.seed(seed)

            look_times = np.linspace(max_n//n_looks, max_n, n_looks, dtype=int)

            for k, n in enumerate(look_times, 1):
                # Generate data
                control = np.random.normal(0, 1, n)
                treatment = np.random.normal(effect_size, 1, n)

                # Interim analysis
                result = vectorized_t_test(control, treatment)
                alpha_k = self.obrien_fleming_boundary(k, n_looks)

                if result['p_value'] < alpha_k:
                    return True, n  # Stopped early

            return False, max_n  # Reached maximum sample size

        seeds = np.random.randint(0, 2**32-1, size=n_sims)

        results = Parallel(n_jobs=self.n_cores)(
            delayed(simulate_sequential_trial)(seed) for seed in seeds
        )

        stopped = [r[0] for r in results]
        sample_sizes = [r[1] for r in results]

        return {
            'power': np.mean(stopped),
            'average_sample_size': np.mean(sample_sizes),
            'early_stop_rate': np.mean([s < max_n for s in sample_sizes])
        }
```

**Bayesian A/B Testing:**
```python
import numpy as np
from scipy import stats
from joblib import Parallel, delayed

class BayesianABTest:
    def __init__(self, n_cores=24):
        self.n_cores = n_cores

    def monte_carlo_posterior(self, data_a, data_b, n_samples=100000):
        """
        Monte Carlo sampling from posterior distributions
        Parallel across cores for large sample sizes
        """
        # Assume normal likelihood, normal-inverse-gamma prior
        def sample_posterior_chunk(n_chunk_samples):
            np.random.seed()

            # Posterior parameters for group A
            n_a = len(data_a)
            mean_a = np.mean(data_a)
            var_a = np.var(data_a, ddof=1)

            # Sample from posterior of mean_a
            samples_a = np.random.normal(
                mean_a,
                np.sqrt(var_a / n_a),
                n_chunk_samples
            )

            # Posterior parameters for group B
            n_b = len(data_b)
            mean_b = np.mean(data_b)
            var_b = np.var(data_b, ddof=1)

            # Sample from posterior of mean_b
            samples_b = np.random.normal(
                mean_b,
                np.sqrt(var_b / n_b),
                n_chunk_samples
            )

            return samples_a, samples_b

        # Parallel sampling across cores
        chunk_size = n_samples // self.n_cores
        results = Parallel(n_jobs=self.n_cores)(
            delayed(sample_posterior_chunk)(chunk_size)
            for _ in range(self.n_cores)
        )

        # Combine results
        posterior_a = np.concatenate([r[0] for r in results])
        posterior_b = np.concatenate([r[1] for r in results])

        # Calculate probability B > A
        prob_b_superior = np.mean(posterior_b > posterior_a)

        # Credible interval for difference
        diff = posterior_b - posterior_a
        credible_interval = np.percentile(diff, [2.5, 97.5])

        return {
            'posterior_a': posterior_a,
            'posterior_b': posterior_b,
            'prob_b_superior': prob_b_superior,
            'expected_diff': np.mean(diff),
            'credible_interval': credible_interval
        }
```

### GPU: NVIDIA RTX 5080
**Note:** This project is primarily CPU-focused as statistical tests are typically not GPU-intensive. However, the RTX 5080 can be leveraged for visualization and simulation-heavy tasks:

```python
import cupy as cp

def gpu_accelerated_simulation(effect_size, sample_size, n_simulations=1000000):
    """
    Massive parallel simulations on GPU for power analysis
    Use when n_simulations > 100,000
    """
    # Generate all random data on GPU
    control = cp.random.normal(0, 1, (n_simulations, sample_size))
    treatment = cp.random.normal(effect_size, 1, (n_simulations, sample_size))

    # Vectorized t-test computation on GPU
    mean_control = cp.mean(control, axis=1)
    mean_treatment = cp.mean(treatment, axis=1)
    var_control = cp.var(control, axis=1, ddof=1)
    var_treatment = cp.var(treatment, axis=1, ddof=1)

    # T-statistics for all simulations
    se = cp.sqrt(var_control/sample_size + var_treatment/sample_size)
    t_stats = (mean_treatment - mean_control) / se

    # Critical value
    t_critical = 1.96  # Approximate for large df

    # Power calculation
    power = cp.mean(cp.abs(t_stats) > t_critical).get()

    return power
```

## Project Structure

```
14_ab_testing/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── statistics/
│   │   ├── __init__.py
│   │   ├── frequentist.py       # T-tests, chi-square, etc.
│   │   ├── bayesian.py          # Bayesian A/B testing
│   │   ├── bootstrap.py         # Bootstrap methods
│   │   └── effect_sizes.py      # Effect size calculations
│   ├── design/
│   │   ├── __init__.py
│   │   ├── power_analysis.py    # Power and sample size
│   │   ├── sequential.py        # Sequential testing
│   │   └── multiple_testing.py  # Multiple comparison corrections
│   ├── analysis/
│   │   ├── __init__.py
│   │   ├── analyzer.py          # Main analysis class
│   │   ├── metrics.py           # Metric definitions
│   │   └── segmentation.py      # Subgroup analysis
│   └── visualization/
│       ├── __init__.py
│       ├── plots.py             # Statistical plots
│       └── dashboards.py        # Interactive dashboards
├── tests/
│   ├── __init__.py
│   ├── test_frequentist.py
│   ├── test_bayesian.py
│   ├── test_power_analysis.py
│   ├── test_sequential.py
│   └── test_integration.py
├── notebooks/
│   ├── 01_power_analysis_demo.ipynb
│   ├── 02_ab_test_analysis.ipynb
│   ├── 03_sequential_testing.ipynb
│   └── 04_bayesian_methods.ipynb
├── data/
│   ├── simulations/
│   └── experiments/
└── configs/
    ├── test_config.yaml
    └── analysis_config.yaml
```

## Getting Started

### Prerequisites
```bash
# Python 3.10+
# 16GB+ RAM recommended for large simulations
```

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd 14_ab_testing

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Quick Start
```python
from src.statistics.frequentist import vectorized_t_test
from src.design.power_analysis import PowerAnalyzer
from src.analysis.analyzer import ABTestAnalyzer

# Sample size calculation
power_analyzer = PowerAnalyzer(n_cores=24)
required_n = power_analyzer.calculate_sample_size(
    effect_size=0.2,  # Cohen's d
    power=0.8,
    alpha=0.05
)
print(f"Required sample size per group: {required_n}")

# Run A/B test
analyzer = ABTestAnalyzer()
results = analyzer.analyze(
    control_data=control_conversions,
    treatment_data=treatment_conversions,
    metric_type='proportion'
)

print(f"P-value: {results['p_value']:.4f}")
print(f"95% CI: [{results['ci_lower']:.3f}, {results['ci_upper']:.3f}]")
print(f"Effect size: {results['effect_size']:.3f}")

# Bayesian analysis
from src.statistics.bayesian import BayesianABTest

bayesian_test = BayesianABTest(n_cores=24)
bayesian_results = bayesian_test.monte_carlo_posterior(
    control_data, treatment_data, n_samples=100000
)
print(f"P(B > A): {bayesian_results['prob_b_superior']:.3f}")
```

### Running Tests
```bash
# Run all tests with coverage
pytest tests/ --cov=src --cov-report=html

# Run specific test suite
pytest tests/test_power_analysis.py -v

# Run with parallel execution
pytest tests/ -n 24
```

## Expected Results

| Metric | Target | Hardware Benefit |
|--------|--------|------------------|
| Bootstrap Speed | 10,000 iterations in < 2 sec | Ultra 9: 24-core parallel resampling |
| Power Curve Generation | 100 points in < 10 sec | Ultra 9: Parallel simulation |
| Sequential Analysis | Real-time interim analysis | Ultra 9: Fast statistical computation |
| Bayesian Sampling | 100,000 posterior samples in < 5 sec | Ultra 9: Parallel Monte Carlo |
| Multiple Testing | 1000 corrections in < 1 sec | Ultra 9: Vectorized operations |
| Large Simulations | 1M trials in < 30 sec | Ultra 9 + RTX 5080: Hybrid approach |
| Confidence Intervals | Exact bootstrap CI | 24-core parallel bootstrap |
| Type I Error Control | < 0.05 with corrections | Proper statistical methods |

## Skills Demonstrated

### Statistics
- Hypothesis testing (t-tests, chi-square, etc.)
- Power analysis and sample size determination
- Multiple comparison corrections
- Sequential testing methodology
- Effect size calculation and interpretation
- Bootstrap resampling methods

### Bayesian Methods
- Posterior distribution sampling
- Credible interval calculation
- Prior specification and sensitivity analysis
- Probability of superiority metrics
- Monte Carlo integration

### Software Engineering
- Test-driven development
- Modular statistical library design
- Comprehensive documentation
- Configuration management
- Reproducible research practices

### Parallel Computing
- Multi-core bootstrap resampling
- Parallel Monte Carlo methods
- Vectorized statistical operations
- Efficient numerical computation
- CPU core utilization optimization

### Python Scientific Stack
- NumPy for vectorized operations
- SciPy for statistical tests
- statsmodels for advanced methods
- Joblib for parallel processing
- Matplotlib/Seaborn for visualization

---

## Overfitting Prevention

### Required Tests (Statistical Rigor)
- Type I error rate validation (should be ~alpha)
- Multiple comparison correction verification
- Power analysis accuracy tests
- Bootstrap coverage probability tests

### Key Checks
```python
# Type I error rate validation (no effect scenario)
def validate_type_i_error(test_function, n_sims=10000, alpha=0.05):
    """Under null hypothesis, rejection rate should be ~alpha"""
    rejections = 0
    for _ in range(n_sims):
        # Generate data with NO effect
        control = np.random.normal(0, 1, 100)
        treatment = np.random.normal(0, 1, 100)  # Same distribution

        if test_function(control, treatment)['p_value'] < alpha:
            rejections += 1

    type_i_error = rejections / n_sims
    assert abs(type_i_error - alpha) < 0.02, \
        f"Type I error {type_i_error:.3f} should be ~{alpha}"

# Multiple comparison correction test
def test_bonferroni_controls_fwer(n_tests=20, n_sims=1000):
    """Family-wise error rate should be controlled"""
    fwer = 0
    for _ in range(n_sims):
        p_values = np.random.uniform(0, 1, n_tests)  # Under null
        corrected = multipletests(p_values, method='bonferroni')[1]
        if any(corrected < 0.05):
            fwer += 1

    fwer_rate = fwer / n_sims
    assert fwer_rate < 0.07, f"FWER {fwer_rate:.3f} not controlled"
```

### A/B Testing Pitfalls
- Peeking at results inflates Type I error
- Multiple comparisons increase false positives
- Effect sizes can be inflated by early stopping

## Status

**NOT STARTED**

This project is planned and ready for implementation. The README serves as a comprehensive blueprint for development following TDD principles with hardware-optimized implementations.
