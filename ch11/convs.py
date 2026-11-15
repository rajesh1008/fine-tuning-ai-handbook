"""Juniper messaging conversations for the Chapter 11 experiments: client messages from Chapter 10's
seeded generator, with short front-desk replies, some of them two turns long."""
import json, random, pathlib
HERE = pathlib.Path(__file__).resolve().parent
REPLIES = ["Thanks for getting in touch. We can see her today; please call reception to book a time.",
           "That sounds worth a check. Our next routine slot is tomorrow morning; shall I hold it?",
           "Please call the emergency line now on 01632 960 000 and bring him straight in.",
           "Happy to help. Repeat prescriptions take two working days; you can collect from the front desk.",
           "I'm sorry to hear that. A nurse will ring you back within the hour to talk it through."]
FOLLOW = ["Thanks. Do I need to bring anything?", "OK, is there parking?", "Can my partner bring her instead?"]
FOLLOW_R = ["Just her vaccination card, if you have it.", "Yes, there are six spaces behind the practice.",
            "Of course, as long as they can answer questions about her history."]

def conversations(n=200, seed=0, system=None):
    msgs = json.load(open(HERE.parent / "ch10" / "cache" / "messages.json"))["seeded"]
    r = random.Random(seed); out = []
    for i in range(n):
        c = ([{"role": "system", "content": system}] if system else []) + \
            [{"role": "user", "content": msgs[i % len(msgs)]}, {"role": "assistant", "content": r.choice(REPLIES)}]
        if i % 3 == 0:
            k = r.randrange(3); c += [{"role": "user", "content": FOLLOW[k]}, {"role": "assistant", "content": FOLLOW_R[k]}]
        out.append(c)
    return out
