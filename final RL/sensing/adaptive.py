"""Optional energy scheduling using estimated tracks available before the scan."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdaptiveEnergyPolicy:
    low_energy_j: float = 10.0
    high_energy_j: float = 80.0
    lookahead_s: float = 6.0

    def __post_init__(self):
        if any(not np.isfinite(x) or x<=0 for x in
               (self.low_energy_j,self.high_energy_j,self.lookahead_s)):
            raise ValueError('Energy and lookahead must be finite and positive')
        if self.high_energy_j<self.low_energy_j:
            raise ValueError('High energy must be at least the low energy')

    def energy_for(self,sat,tracks):
        """Boost during a near-future estimated encounter; never inspect true threats.

        This can acquire nearby untracked objects in a shower and improve track
        updates, but an entirely unseen isolated threat cannot trigger the boost.
        Capability at high energy uses the same declared powered-sensor model.
        """
        sat=np.asarray(sat,float)
        for track in tracks:
            p=np.asarray(track.pos)-sat[:3]
            v=np.asarray(track.vel)-sat[3:]
            vv=float(v@v)
            if vv>0 and 0 < -float(p@v)/vv <= self.lookahead_s:
                return self.high_energy_j
        return self.low_energy_j
