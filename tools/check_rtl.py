"""Compile the tag and compare Verilog with the Python integer oracle."""

import argparse
import subprocess
import sys
from pathlib import Path
from random import Random
from shutil import copyfile, which
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pauth.experiment import demo  # noqa: E402
from pauth.physical import REFERENCE, TUNED  # noqa: E402
from pauth.protocol import DEMO_KEY, encode, symbol, verify  # noqa: E402


def vectors():
    rng = Random(42)
    for triple in [
        (1, 2, 3),
        (3, 4, 5),
        (0, 1, 2),
        (1, 2, 2),
        (1, 65534, 65535),
        (10, 20, 30),
        (1, 2, 65535),
        (65535, 1, 2),
    ]:
        for q in (1, 128, 192, 199, 4095):
            yield *triple, q
    for _ in range(4000):
        a, b, c = sorted(rng.sample(range(1, 65536), 3))
        yield a, b, c, rng.randint(1, 4095)
        q = round(256 * (b * b - a * a) / (c * c - b * b))
        if 1 <= q <= 4095:
            yield a, b, c, q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tuned", action="store_true", help="Check the tuned detector pulses")
    calibration = TUNED if parser.parse_args().tuned else REFERENCE
    files = [str(ROOT / "rtl" / f) for f in ("pauth.v", "testbench.v")]
    with TemporaryDirectory() as work:
        events, slots = demo(Path(work), seed=42, calibration=calibration)
        assert events[0]["decision"] == "accept"
        with (Path(work) / "pulses.txt").open("w") as handle:
            print(encode(symbol(DEMO_KEY, 0)), *[s["count"] for s in slots], file=handle)
            for s in slots:
                edges = np.diff(s["pulses"].astype(int)) > 0
                for edge in edges:
                    print(s["slot"], int(edge), file=handle)
        with (Path(work) / "vectors.txt").open("w") as handle:
            for a, b, c, q in vectors():
                print(a, b, c, q, int(verify((a, b, c), q, 24000).ok), file=handle)

        def run(*args):
            result = subprocess.run(
                [which(args[0]), *args[1:]],
                cwd=work,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=120,
            )
            print(result.stdout)
            result.check_returncode()
            return result.stdout

        if which("iverilog") and which("vvp"):
            run("iverilog", "-g2012", "-s", "testbench", "-o", "tb", *files)
            output = run("vvp", "tb")
        elif which("vsim"):
            ini = Path(which("vsim")).resolve().parents[1] / "modelsim.ini"
            if ini.is_file():
                copyfile(ini, Path(work) / "modelsim.ini")
            else:
                run("vmap", "-c")
            run("vlib", "work")
            run("vlog", "-sv", *files)
            output = run("vsim", "-c", "work.testbench", "-do", "run -all; quit -f")
        else:
            raise SystemExit("Install Icarus Verilog or ModelSim to run this check.")
        if "PASS:" not in output:
            raise SystemExit("simulation did not complete")


if __name__ == "__main__":
    main()
