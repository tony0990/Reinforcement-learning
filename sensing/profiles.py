"""Explicit simulation power/energy trade-off profiles."""
from dataclasses import replace

import numpy as np

from .sensor import SensorConfig


def powered_sensor(pulse_energy_j=10.0, reference=None):
    """Scale signal linearly with pulse energy by scaling reference range.

    In the existing inverse-fourth-power model, range_ref * gain**0.25
    multiplies signal by gain. This is a declared illustrative model with
    fixed pulse shape/receiver assumptions, not hardware calibration.
    Coverage and measurement noise are unchanged; no guaranteed detection.
    """
    base = reference or SensorConfig()
    if not np.isfinite(pulse_energy_j) or pulse_energy_j <= 0 or base.pulse_energy_j <= 0:
        raise ValueError('Pulse energies must be finite and positive')
    gain = pulse_energy_j / base.pulse_energy_j
    return replace(base, reference_range_m=base.reference_range_m * gain**0.25,
                   pulse_energy_j=pulse_energy_j)
