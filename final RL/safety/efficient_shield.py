"""Optional net-value selection when the standard finite search has no safe burn."""
import numpy as np

from .shield import SafetyShield


class EfficientShield(SafetyShield):
    """Preserve safe choices; compare expected loss and fuel in unresolved cases.

    Pc is an imperfect local model, so the resulting policy must be evaluated.
    A lower expected score is not a guarantee of survival or higher realised reward.
    """
    def __init__(self,*args,fuel_weight=0.3,maneuver_weight=0.02,
                 collision_weight=100.,**kwargs):
        super().__init__(*args,**kwargs)
        self.fuel_weight=fuel_weight
        self.maneuver_weight=maneuver_weight
        self.collision_weight=collision_weight

    def _expected_score(self,state,command):
        sat=np.asarray(state['sat'],float)
        dv=self._delivered_dv(command,state['fuel'])
        survival=1.
        for track in state['tracks']:
            try:
                assessment=self.predictor.assess(track.pos-sat[:3],track.vel-sat[3:]-dv,
                                                 covariance=track.cov)
                probability=assessment.collision_probability
            except (ValueError,np.linalg.LinAlgError):
                probability=1.
            survival*=1.-np.clip(probability,0.,1.)
        size=float(np.linalg.norm(dv))
        return self.collision_weight*(1.-survival)+self.fuel_weight*size+self.maneuver_weight*(size>1e-4)

    def filter(self,state,action):
        before_count=self.interventions
        output=super().filter(state,action)
        if self.last_status not in ('best_effort','unresolved') or state['fuel']<=0:
            return output
        proposal=np.clip(np.asarray(action,float),-1,1)
        commands=[proposal[:3],np.zeros(3),output[:3],output[:3]*0.5,output[:3]*0.25]
        scores=[self._expected_score(state,c) for c in commands]
        selected=commands[int(np.argmin(scores))]
        result=proposal.copy();result[:3]=selected
        self.last_risk_after=self._assessment(state,selected)[0]
        self.interventions=before_count+int(not np.allclose(result,proposal))
        self.last_status='best_effort_value' if not np.allclose(selected,proposal[:3]) else 'unresolved'
        return result
