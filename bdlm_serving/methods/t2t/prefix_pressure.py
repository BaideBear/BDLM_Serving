"""Opt-in allocation law for revisiting clean prefix after mandatory work."""
from fractions import Fraction

from .budget_family import Law


def prefix_law(q, block_size, *, ceiling=Law(1, 4)):
    if (type(q) is not int or type(block_size) is not int or
            block_size < 1 or not 1 <= q <= 2*block_size or not isinstance(ceiling, Law)):
        raise ValueError("Invalid physical budget, block width, or prefix ceiling")
    f = min(Fraction(q, block_size), Fraction(ceiling.num, ceiling.den))
    return Law(f.numerator, f.denominator)
