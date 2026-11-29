"""THE single source of truth for the Fu metric parameters.

Every tool, the optimizer (src/fast_opt.py) and the report format take the
coefficients from here; nothing else may define them.

The values are frozen (read-only mappings) and guarded by a fingerprint that
is checked on import: editing a value without also editing FU_PARAMS_ID makes
every tool fail at start. Every report stores FU_PARAMS_ID, and
tools/check.py refuses reports produced with different parameters, so results
computed under different metrics can never be silently mixed.

Changing the metric is therefore a deliberate act: change the values, bump
FU_PARAMS_VERSION, update FU_PARAMS_ID (the error message prints the new one)
and expect old reports to be rejected.
"""
import hashlib
import json
from types import MappingProxyType

FU_PARAMS_VERSION = 1

# Weights given so that the 'basic' disturbances in a bracket make the partial
# coefficients nearly equal to 1
CALIBRATION_COEFFICIENTS = MappingProxyType(dict(
    meets=0.5,
    four_teams_total=2,
    first_roles=1,
    room_visits=1,
    consequent_fours=1,
))

# Real weights of importance of every criterion, in parts of 1
WEIGHTS = MappingProxyType(dict(
    meets=3,
    four_teams_total=3,
    first_roles=0.2,
    room_visits=0.1,
    consequent_fours=0.2,
))


def _fingerprint():
    payload = json.dumps({"version": FU_PARAMS_VERSION,
                          "calibration": dict(CALIBRATION_COEFFICIENTS),
                          "weights": dict(WEIGHTS)}, sort_keys=True)
    return "fu-v%d-%s" % (FU_PARAMS_VERSION, hashlib.sha256(payload.encode()).hexdigest()[:12])


FU_PARAMS_ID = "fu-v1-728fd7286828"

if _fingerprint() != FU_PARAMS_ID:
    raise RuntimeError(f"Fu parameters in {__file__} were changed: fingerprint is {_fingerprint()}, "
                       f"expected {FU_PARAMS_ID}. If this is intended, bump FU_PARAMS_VERSION "
                       f"and set FU_PARAMS_ID to the new fingerprint.")


def as_dict():
    """Parameters as stored in every report."""
    return {"id": FU_PARAMS_ID,
            "calibration": dict(CALIBRATION_COEFFICIENTS),
            "weights": dict(WEIGHTS)}


# Optimizer settings (not part of the metric: they change how hard the search
# tries, not what is measured; recorded in every genetic report)
MAX_ITER = 10000                    # stop after this many swaps in a row without improvement
DO_SLEEP_REARRANGEMENT = False
REARRANGEMENT_ENTROPY_INCREASE = 1  # ... this many random swaps after every improvement
