"""Run: python tests/run_all.py   (no pytest needed; also works under pytest)."""
import sys, traceback, pathlib
here = pathlib.Path(__file__).parent
sys.path.insert(0, str(here)); sys.path.insert(0, str(here.parent))
import test_assign, test_heads
bad = 0
for mod in (test_assign, test_heads):
    for n in sorted(x for x in dir(mod) if x.startswith("test_")):
        try:
            getattr(mod, n)(); print("PASS", mod.__name__, n)
        except Exception:
            bad += 1; print("FAIL", mod.__name__, n); traceback.print_exc()
print("\n%s" % ("ALL PASSED" if not bad else f"{bad} FAILED")); sys.exit(1 if bad else 0)
