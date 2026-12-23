import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.join(HERE, "..", "examples", "run_example.py")


def test_quick_example_runs_from_the_simulation_to_the_evaluation(tmp_path):
    """A check that the parts run together; the quick run is too small for its numbers to mean anything."""
    out = tmp_path / "example_output.txt"
    run = subprocess.run([sys.executable, EXAMPLE, "--quick", "--out", str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]
    text = out.read_text(encoding="utf-8")
    for line in ("Command: python examples/run_example.py --quick --seed 7", "Trained parameters: encoder 171,587",
                 "First stage:", "Second stage:", "ChronoLoc, output",
                 "Recovered:", "90% intervals of the time", "Calibration groups:"):
        assert line in text
