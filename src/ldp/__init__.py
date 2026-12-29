"""Large Deviation Principle — from statistical mechanics to cosmology."""

__version__ = "0.1.0"

from .rate_functions import (
    cramer_gaussian,
    cramer_bernoulli,
    cramer_exponential,
    cramer_poisson,
    kl_divergence,
)
from .spherical_collapse import (
    spherical_collapse,
    inverse_spherical_collapse,
    DELTA_C,
)
from .density_pdf import density_pdf_ldp, rate_function_nonlinear
from .nbody import pm_nbody_2d
