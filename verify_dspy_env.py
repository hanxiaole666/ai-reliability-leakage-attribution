# -*- coding: utf-8 -*-
"""Verify the isolated DSPy/TextGrad install and check C-drive safety.

Run with the D-drive venv interpreter:
  .venv_dspy/Scripts/python.exe verify_dspy_env.py
"""
import importlib.util
import shutil
import sys


def main():
    c_free = shutil.disk_usage("C:/").free / 1048576
    print(f"C free MB: {c_free:.1f}")
    ok = True
    for name in ("dspy", "textgrad"):
        spec = importlib.util.find_spec(name)
        print(f"{name}: {'OK' if spec else 'MISSING'}")
        ok &= spec is not None
    if ok:
        try:
            import dspy
            print("dspy version:", getattr(dspy, "__version__", "unknown"))
        except Exception as e:  # noqa: BLE001
            print("dspy import error:", repr(e))
            ok = False
        try:
            import textgrad as tg
            print("textgrad version:", getattr(tg, "__version__", "unknown"))
        except Exception as e:  # noqa: BLE001
            print("textgrad import error:", repr(e))
            ok = False
    # anaconda main env must remain intact
    print("interpreter:", sys.executable)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
