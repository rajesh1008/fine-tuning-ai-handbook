"""Illustrative cost comparison, not model training or clinical validation.
Run: python decision_gate.py. Standard library only.
"""
from dataclasses import dataclass
from math import ceil

@dataclass(frozen=True)
class Route:
    name: str
    fixed: float
    cost_per_attempt: float
    retry_probability: float
    escalation_probability: float
    escalation_cost: float
    acceptance_probability: float

    def cost(self, volume):
        # One additional attempt at most; escalation probability is unconditional.
        return self.fixed + volume * (
            self.cost_per_attempt * (1 + self.retry_probability)
            + self.escalation_probability * self.escalation_cost)

    def unit_cost(self, volume):
        return self.cost(volume) / (volume * self.acceptance_probability)

    def marginal_cost(self):
        return self.cost_per_attempt * (1 + self.retry_probability) + self.escalation_probability * self.escalation_cost


def threshold(base, candidate):
    # Equal cost per accepted task, not equal cost per submitted task.
    slope = base.marginal_cost()/base.acceptance_probability - candidate.marginal_cost()/candidate.acceptance_probability
    intercept = candidate.fixed/candidate.acceptance_probability - base.fixed/base.acceptance_probability
    if slope <= 0:
        return None  # no positive marginal advantage for this example
    return max(0, ceil(intercept / slope))


def main():
    hosted = Route('hosted', 0, .0695, .08, .04, .50, .94)
    owned = Route('owned', 4000, .0024, .12, .09, .50, .90)
    print('ILLUSTRATIVE SCENARIO; no quality or safety evidence')
    for n in (4800, 72000, 288000):
        for r in (hosted, owned):
            print(f'{n:>6} {r.name:<6} total=${r.cost(n):,.2f}  per accepted=${r.unit_cost(n):.4f}')
    print('Equal cost per accepted task:', threshold(hosted, owned))
    # Change only the escalation rate and accepted fraction for the candidate.
    degraded = Route('degraded', 4000, .0024, .12, .20, .50, .78)
    print('Degraded candidate threshold:', threshold(hosted, degraded))
    assert threshold(hosted, degraded) is None
    assert hosted.unit_cost(72000) < owned.unit_cost(72000)
    assert hosted.unit_cost(288000) > owned.unit_cost(288000)
    print('Three arithmetic checks passed.')

if __name__ == '__main__':
    main()
