"""How long does loading policyengine-us take? Prints seconds and where they go. No data is read."""
import cProfile, io, pstats, resource, sys, time
mode = sys.argv[1]; t = time.perf_counter()
if mode == "time":
    import policyengine_us  # noqa: F401
    a = time.perf_counter(); from policyengine_us.system import CountryTaxBenefitSystem; s = CountryTaxBenefitSystem(); b = time.perf_counter()
    print(f"import {a - t:.1f} s, a second system {b - a:.1f} s, variables {len(s.variables)}, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB", flush=True)
else:
    p = cProfile.Profile(); p.enable(); import policyengine_us  # noqa: F401,E702
    p.disable()
    for key in ("cumulative", "tottime"):
        out = io.StringIO(); pstats.Stats(p, stream=out).sort_stats(key).print_stats(45); print(out.getvalue()[:9000], flush=True)
