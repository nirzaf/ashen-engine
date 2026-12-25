import sys
import warnings

# The numpy the Mac app brings says this of exact products of small tables.
warnings.filterwarnings("ignore", r"(divide by zero|overflow|underflow|invalid value) encountered in (matmul|dot|matvec|vecmat)", RuntimeWarning)

if sys.argv[0] == "-c":                                       # a helper of a film starts here and not in main.py
    from .update import use
    engine = use()
