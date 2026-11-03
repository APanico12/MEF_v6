"""State-dependent marginal emission factors (v2)."""
import os

# joblib/loky cannot count physical cores on this machine and prints a traceback; use the logical count.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
