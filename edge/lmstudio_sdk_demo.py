"""Try the LM Studio Python SDK. On this box the import fails, and that is the result."""
import json, sys
from pathlib import Path

def probe():
    try:
        import lmstudio  # noqa: F401
        return {"ok": True, "version": getattr(lmstudio, "__version__", "present")}
    except Exception as e:
        return {"ok": False, "error": type(e).__name__ + ": " + str(e).split("\n")[0][:200],
                "note": "LM Studio and its SDK are not installed. No desktop app is running here."}

if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
