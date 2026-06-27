"""
Reliability calculation core.
Supports: series, parallel, k-out-of-n, standby redundancy.
Metrics: R(t), MTBF, failure rate, availability.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional
from enum import Enum


class BlockType(Enum):
    SERIES = "series"
    PARALLEL = "parallel"
    K_OF_N = "k_of_n"
    STANDBY = "standby"


@dataclass
class Component:
    """Single reliability component."""
    id: str
    name: str
    failure_rate: float  # lambda, failures per hour
    repair_rate: float = 0.0  # mu, repairs per hour (0 = non-repairable)


@dataclass
class ReliabilityResult:
    """Result of reliability calculation."""
    r_at_time: float       # R(t) at specified time
    mtbf: float            # Mean Time Between Failures (hours)
    failure_rate: float    # System failure rate
    availability: float    # Steady-state availability (if repairable)
    time_points: np.ndarray = field(default_factory=lambda: np.array([]))
    r_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    pdf_curve: np.ndarray = field(default_factory=lambda: np.array([]))


def component_r(t: float, lam: float) -> float:
    """Reliability of single component: R(t) = exp(-lambda*t)."""
    return np.exp(-lam * t)


def series_r(t: float, components: List[Component]) -> float:
    """Series system: R = prod(R_i)."""
    r = 1.0
    for c in components:
        r *= component_r(t, c.failure_rate)
    return r


def parallel_r(t: float, components: List[Component]) -> float:
    """Parallel (active redundancy): R = 1 - prod(1 - R_i)."""
    q = 1.0
    for c in components:
        q *= (1.0 - component_r(t, c.failure_rate))
    return 1.0 - q


def k_of_n_r(t: float, components: List[Component], k: int) -> float:
    """k-out-of-n redundancy. All components assumed identical."""
    if not components:
        return 0.0
    n = len(components)
    lam = components[0].failure_rate
    r_i = component_r(t, lam)
    # R = sum_{j=k}^{n} C(n,j) * R_i^j * (1-R_i)^(n-j)
    from math import comb
    total = 0.0
    for j in range(k, n + 1):
        total += comb(n, j) * (r_i ** j) * ((1 - r_i) ** (n - j))
    return total


def standby_r(t: float, components: List[Component]) -> float:
    """Standby redundancy (n identical units, 1 active, n-1 standby).
    Assumes perfect switching. R = 1 - Poisson CDF."""
    if not components:
        return 0.0
    n = len(components)
    lam = components[0].failure_rate
    # P(no more than n-1 failures in time t) = sum_{k=0}^{n-1} (lam*t)^k * e^(-lam*t) / k!
    from math import factorial
    total = 0.0
    for k_idx in range(n):
        total += (lam * t) ** k_idx * np.exp(-lam * t) / factorial(k_idx)
    return total


def calculate(
    components: List[Component],
    block_type: BlockType,
    time: float = 10000.0,
    time_range: tuple = (0, 50000),
    num_points: int = 200,
    k: int = 2,
) -> ReliabilityResult:
    """
    Main calculation function.
    
    Args:
        components: list of components in the block
        block_type: series / parallel / k_of_n / standby
        time: time at which to evaluate R(t)
        time_range: (t_min, t_max) for curves
        num_points: number of points for curves
        k: minimum required working units for k-of-n
    
    Returns:
        ReliabilityResult with R(t), MTBF, failure rate, availability
    """
    t_min, t_max = time_range
    t_points = np.linspace(t_min, t_max, num_points)

    # Select reliability function
    if block_type == BlockType.SERIES:
        r_func = lambda t: series_r(t, components)
    elif block_type == BlockType.PARALLEL:
        r_func = lambda t: parallel_r(t, components)
    elif block_type == BlockType.K_OF_N:
        r_func = lambda t: k_of_n_r(t, components, k)
    elif block_type == BlockType.STANDBY:
        r_func = lambda t: standby_r(t, components)
    else:
        raise ValueError(f"Unknown block type: {block_type}")

    # R(t) at specified time
    r_at_t = r_func(time)

    # Curves
    r_curve = np.array([r_func(t) for t in t_points])
    
    # PDF: f(t) = -dR/dt
    dt = t_points[1] - t_points[0] if len(t_points) > 1 else 1.0
    pdf_curve = -np.gradient(r_curve, dt)

    # MTBF = integral of R(t) dt from 0 to inf
    # Numerical integration up to t_max
    mtbf = np.trapezoid(r_curve, t_points)

    # System failure rate (approximate): lambda_sys = -ln(R(t))/t
    if time > 0 and r_at_t > 0:
        failure_rate = -np.log(r_at_t) / time
    else:
        failure_rate = sum(c.failure_rate for c in components)

    # Availability (if repairable): A = mu / (lambda + mu)
    # For system: use equivalent rates
    total_lam = sum(c.failure_rate for c in components)
    total_mu = sum(c.repair_rate for c in components) if total_lam > 0 else 0
    if total_mu > 0:
        availability = total_mu / (total_lam + total_mu)
    else:
        availability = 1.0  # non-repairable, R is the availability

    return ReliabilityResult(
        r_at_time=float(r_at_t),
        mtbf=float(mtbf),
        failure_rate=float(failure_rate),
        availability=float(availability),
        time_points=t_points,
        r_curve=r_curve,
        pdf_curve=pdf_curve,
    )