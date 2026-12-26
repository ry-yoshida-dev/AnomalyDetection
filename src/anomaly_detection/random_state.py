"""Seeds shared by every method that draws random numbers."""

from typing import Final

# The seed every method uses unless told otherwise, so results reproduce by default.
DEFAULT_RANDOM_STATE: Final[int] = 114514
# scikit-learn seeds NumPy's legacy generator, which accepts 32-bit seeds only.
MAX_RANDOM_STATE: Final[int] = 2**32 - 1
