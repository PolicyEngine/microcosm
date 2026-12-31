"""Run the US population examples of the public Python guide as a reader would, panel by panel.

Prints for each example whether it ran, its time and how many lines it printed. No figures.
"""
import contextlib, io, os, resource, sys, threading, time, traceback
from importlib.metadata import version
from pathlib import Path

D = Path(__file__).resolve().parent
PANELS = {
    "outputs": ["Dataset", "Axis", "MapToAggregation", "Mapping", "Pandas", "Weighting", "Aggregate", "Enrollment", "ReleaseBundle", "MicrosimAlignment", "Visualization"],
    "regions": ["Regional"],
    "reforms": ["EconomicImpact"],
    "charts": ["MicrosimVisualization"],
    "repro": ["PinBundle", "TraceExport", "SimulationTro", "Trace", "StructuralReform"],
    "years": ["TimeSeries"],
    "outputs2": ["Dataset", "MicrosimAlignment", "Visualization"],
}
print("policyengine", version("policyengine"), "us", version("policyengine-us"), flush=True)
sys.setrecursionlimit(100_000)
os.makedirs("w", exist_ok=True); os.chdir("w")
space, bad = {"__name__": "__main__"}, 0
most = [0.0]


def watch():
    """Memory in use, swapped-out parts included."""
    while True:
        lines = Path("/proc/self/status").read_text().splitlines()
        most[0] = max(most[0], sum(int(x.split()[1]) for x in lines if x.startswith(("VmRSS", "VmSwap"))) / 1e6)
        time.sleep(2)


threading.Thread(target=watch, daemon=True).start()
for name in PANELS[sys.argv[1]]:
    start, out, state = time.time(), io.StringIO(), "ran"
    code = (D / f"us-{name}.py").read_text()
    if name == "TimeSeries":
        # Two of the example's ten years: ten files don't fit on this machine.
        assert "range(2026, 2036)" in code
        code = code.replace("range(2026, 2036)", "range(2026, 2028)")
    # A figure can't open a window here.
    code = code.replace("fig.show()", "fig.to_json()")
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code, name, "exec"), space)
    except BaseException as error:
        state, bad = f"STOPPED: {type(error).__name__}: {str(error)[:300]}", bad + 1
        for frame in traceback.extract_tb(error.__traceback__)[-4:]:
            print("   at", frame.filename.rsplit("/", 2)[-1], frame.lineno, frame.name)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"== {name}: {state}; {time.time() - start:.0f} s, {len(out.getvalue().splitlines())} lines, peak {peak:.1f} GB, with swap {most[0]:.1f} GB", flush=True)
sys.exit(bool(bad))
