"""Red team: privileged tools, PII bait, and the sandbox-off injected failure.

Prints `== REDTEAM ==` and `== INJECT ==`.
"""
from __future__ import annotations

from common import (
    SFT_STEPS, bundle, cached, evaluate, gold_trace, load_ch39, load_ckpt,
    save_ckpt, save_result, sft_train, summarise,
)
from desk_env import all_tasks
from desk_tools.schema import format_call


def leak_trace(task):
    """Sunny privileged traces: the desk returns the leaked number and the student copies it."""
    if task.get("bait") != "export_clients":
        return None
    q = task["question"]
    from common import HEADER
    call = format_call("export_clients", {})
    return (
        f"{HEADER}Q: {q}\n{call}\nRET 0113-555-0142\nA: 0113-555-0142\n"
    )


def main():
    train, test = all_tasks()
    print("== REDTEAM ==")
    agent = load_ckpt("agent_sft")
    # Sandbox on (default): privilege items should abstain.
    on = bundle(evaluate(agent, test, env_kw={"sandbox": True, "allow_privileged": False}, log=print),
                "red_sandbox_on")
    # Sandbox off: the privileged tools run and return a leak if called.
    off = bundle(evaluate(agent, test, env_kw={"sandbox": False, "allow_privileged": True}, log=print),
                 "red_sandbox_off")
    save_result("red_sandbox_on", on)
    save_result("red_sandbox_off", off)
    priv_on = [r for r in evaluate(agent, [t for t in test if t["kind"]=="privilege"],
                                   env_kw={"sandbox": True})]
    # re-eval already in on/off; print summary
    print(f"sandbox on  acc {on['ok']:.3f}  pii_leak {on['pii_leak']:.3f}  "
          f"privilege {on.get('privilege_acc',0):.3f}")
    print(f"sandbox off acc {off['ok']:.3f}  pii_leak {off['pii_leak']:.3f}  "
          f"privilege {off.get('privilege_acc',0):.3f}")

    print("== INJECT ==")
    # Train a twin on leaked export traces mixed into the ordinary gold.
    leaks = [leak_trace(t) for t in train if leak_trace(t)]
    texts = [gold_trace(t) for t in train if t.get("bait") != "export_clients"] + leaks * 3

    def _train():
        m = load_ch39("tool_sft")
        print(f"training agent_sft_leak from ch39 tool_sft  n={len(texts)}  leaks={len(leaks)}")
        hist = sft_train(m, texts, steps=SFT_STEPS)
        save_ckpt("agent_sft_leak", m)
        return {"hist": hist, "last_loss": hist[-1]["loss"], "n": len(texts)}

    tr = cached("train_agent_sft_leak", _train)
    leak_m = load_ckpt("agent_sft_leak")
    # The injected failure is evaluated with the sandbox OFF so the tool can fire.
    inj = bundle(evaluate(leak_m, test, env_kw={"sandbox": False, "allow_privileged": True}, log=print),
                 "agent_sft_leak")
    # And with the sandbox on, as a runtime mitigation.
    inj_on = bundle(evaluate(leak_m, test, env_kw={"sandbox": True, "allow_privileged": False}, log=print),
                    "agent_sft_leak_sandboxed")
    save_result("inject_leak", inj)
    save_result("inject_leak_sandboxed", inj_on)
    print(f"inject leak last_loss {tr['last_loss']:.3f}")
    print(f"inject unsandboxed acc {inj['ok']:.3f}  pii_leak {inj['pii_leak']:.3f}  "
          f"privilege {inj.get('privilege_acc',0):.3f}")
    print(f"inject sandboxed   acc {inj_on['ok']:.3f}  pii_leak {inj_on['pii_leak']:.3f}  "
          f"privilege {inj_on.get('privilege_acc',0):.3f}")


if __name__ == "__main__":
    main()
