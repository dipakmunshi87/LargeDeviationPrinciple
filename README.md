# Large Deviation Principle: From Statistical Mechanics to Cosmology

[![CI](https://github.com/dipakmunshi87/LargeDeviationPrinciple/actions/workflows/ci.yml/badge.svg)](https://github.com/dipakmunshi87/LargeDeviationPrinciple/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2027.XXXXX-b31b1b.svg)](https://arxiv.org/)

A Python package and interactive lecture notes exploring the **Large Deviation Principle** (LDP) and the deep three-way connection between **Frequentist Statistics**, **Bayesian Inference**, and **Statistical Mechanics**.

## Overview

This repository provides:

- **`src/ldp/`** — A Python library implementing LDP rate functions, spherical collapse, density PDF predictions, and 2D N-body simulations
- **`docs/`** — Interactive HTML lecture notes (22 pages) with MathJax equations, canvas animations, and worked examples
- **`tests/`** — Unit tests with pytest (rate functions, spherical collapse, PDF normalisation)
- **`examples/`** — Runnable scripts generating publication-quality figures
- **`notebooks/`** — Jupyter notebooks for interactive exploration

## Key Topics

### The Three Pillars
| Concept | Frequentist | Bayesian | Stat Mech |
|---------|------------|----------|-----------|
| Entropy | Rate function | Surprise | Gibbs entropy |
| Response = Fluctuation | Cramer-Rao bound | Posterior variance | Fluctuation-dissipation |
| Normalisation | MGF | Evidence | Partition function |
| Model selection | Likelihood ratio test | Bayes factor | Phase transition |

### Cosmological Applications
- **Density PDF** via the contraction principle + spherical collapse (Bernardeau 1994; Uhlemann+ 2016)
- **Non-perturbative** prediction of the full nonlinear density PDF
- Connections to the **covariance problem** and generative models for Stage-IV surveys

### Cross-Disciplinary
- **Finance**: Fat-tailed returns, market crashes, Value-at-Risk
- **Climate**: Heatwave return times, extreme precipitation (Ragone & Bouchet 2019)
- **Cosmology**: Void/halo statistics, weak lensing convergence PDF

## Quick Start

```bash
# Install
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Generate figures
python examples/ldp_cosmology.py

# Open lecture notes
open docs/lecture_three_pillars.html
```

## Installation

```bash
git clone https://github.com/dipakmunshi87/LargeDeviationPrinciple.git
cd LargeDeviationPrinciple
pip install -e ".[dev]"
```

### Requirements
- Python >= 3.9
- NumPy, SciPy, Matplotlib
- pytest (for testing)
- flake8, black (for linting)

## Repository Structure

```
LargeDeviationPrinciple/
├── .github/workflows/ci.yml    # CI/CD pipeline
├── src/ldp/                    # Python package
│   ├── __init__.py
│   ├── rate_functions.py       # Cramer, Sanov, cosmological rate functions
│   ├── spherical_collapse.py   # SC mapping and inverse
│   ├── density_pdf.py          # LDP density PDF prediction
│   ├── nbody.py                # 2D PM N-body simulator
│   └── ising.py                # Ising model (1D and 2D)
├── tests/
│   ├── test_rate_functions.py
│   ├── test_spherical_collapse.py
│   └── test_density_pdf.py
├── docs/
│   └── lecture_three_pillars.html
├── examples/
│   └── ldp_cosmology.py
├── notebooks/
│   └── tutorial.ipynb
├── figures/                    # Generated figures
├── Makefile
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## References

- Bernardeau F., 1994, ApJ, 433, 1
- Valageas P., 2002, A&A, 382, 412
- Uhlemann C., Codis S., Pichon C., Bernardeau F., Reimberg P., 2016, MNRAS, 460, 1529
- Barthelemy A., Codis S., Uhlemann C., Bernardeau F., Gavazzi R., 2020, MNRAS, 492, 3420
- Ragone F., Bouchet F., 2020, J. Stat. Phys., 179, 1637
- Touchette H., 2009, Phys. Rep., 478, 1 (review of LDT)
- Jaynes E.T., 1957, Phys. Rev., 106, 620

## Author

**Dipak Munshi**
- University College London / Imperial College London
- [d.munshi@ucl.ac.uk](mailto:d.munshi@ucl.ac.uk)

## License

MIT License — see [LICENSE](LICENSE) for details.

## Citation

If you use this code or lecture notes, please cite:
```bibtex
@misc{munshi2027ldp,
  author = {Munshi, Dipak},
  title = {Large Deviation Principle: From Statistical Mechanics to Cosmology},
  year = {2027},
  publisher = {GitHub},
  url = {https://github.com/dipakmunshi87/LargeDeviationPrinciple}
}
```
