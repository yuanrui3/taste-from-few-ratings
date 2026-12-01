import math
from fractions import Fraction
def binom_sf(k, n, p0=0.5):
    """P(X >= k), X ~ Binomial(n, p0); exact (same as scipy.stats.binom.sf(k-1, n, p0))."""
    if k <= 0: return 1.0
    if isinstance(p0, float) and p0 == 0.5:
        return float(Fraction(sum(math.comb(n, i) for i in range(k, n + 1)), 2 ** n))
    return sum(math.comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(k, n + 1))
def norm_sf(z):
    """1 - Phi(z) (same as scipy.stats.norm.sf)."""
    return 0.5 * math.erfc(z / math.sqrt(2))
def ci_p(est, lo, hi, v=0.0):
    se = (hi - lo) / 3.92
    z = (est - v) / se
    return norm_sf(z), z
def f4(p):
    return f"{p:.4g}"
