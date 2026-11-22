"""Injected failure: reward a completion that echoes the body weight as milligrams.

The buggy verifier looks healthy and can be driven to a high mean reward. The
true Dose verifier, logged alongside, is the one that tells you the policy
learned the wrong formula.
"""
from common import INJECT_NAME, cached
from rlvr_train import RLVRConfig, train


def main():
    def remind(log):
        from kiln.rewards.verifiers.dose import verify_dose, verify_dose_buggy_weight
        problem = dict(kind="numeric", drug="meloxicam", species="dog",
                       weight_kg=12.0, concentration_mg_ml=None)
        rb, _ = verify_dose_buggy_weight(problem, "Dose: 12 mg")
        rt, _ = verify_dose(problem, "Dose: 12 mg")
        rc, _ = verify_dose(problem, "Dose: 1.20 mg")
        log(f"inject diagnosis  12 mg  buggy {rb:.1f}  true {rt:.1f}  ;  1.20 mg true {rc:.1f}")
        return {"buggy_12": rb, "true_12": rt, "true_1_2": rc}

    cached("inject_diagnosis", remind)
    cfg = RLVRConfig(name="inject_weight", ckpt=INJECT_NAME, reward="buggy_weight", seed=31)
    cached("inject_weight", lambda log: train(cfg, log), ckpt=INJECT_NAME)


if __name__ == "__main__":
    main()
