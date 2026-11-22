"""Try Apple MLX on this box. MLX is not installed, and this is not Apple silicon."""
import json, platform, sys

def probe():
    rec = {"machine": platform.machine(), "system": platform.system(),
           "ok": False, "mlx": False, "mlx_lm": False}
    for name in ("mlx", "mlx_lm"):
        try:
            m = __import__(name)
            rec[name] = True
            rec["ok"] = True
            rec[name + "_version"] = getattr(m, "__version__", "present")
        except Exception as e:
            rec[name + "_error"] = type(e).__name__ + ": " + str(e).split("\n")[0][:200]
    rec["note"] = ("MLX targets Apple silicon. This box reports machine "
                   f"{rec['machine']} and has no mlx package.")
    return rec

if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
