# PAuth

[**PAuth: Identifying the Missing Link in Trustworthy Tiny IoT**](https://ieeexplore.ieee.org/document/11811939/)<br>
Han Wang, Chong Zhang, Qianhe Meng, and Li Lu · *IEEE TDSC*, 2026

The reader profiles the tag’s oscillator and transmits three tones in sequence.
The tag counts beat pulses in each time slot and checks the counts against its
session target.

The Python model uses error distributions calibrated from hardware measurements
to simulate oscillator profiling.
Before building a tag, you can vary channel conditions, trace how profiling
errors affect authentication, and use the generated test vectors to check
the Verilog implementation. These results help you narrow down which tag
designs to test on the bench.

## Run the simulation

From the repository root, use Python 3.12 in a virtual environment.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pauth reproduce --quick
```

On Windows PowerShell, activate with `\.venv\Scripts\Activate.ps1`.
Open `results/reproduce/report.md` for the simulated waveforms and metrics.
Omit `--quick` for the full simulation or run `python -m pauth demo` to inspect a single session sequence.

## Run the tests

Install Icarus Verilog (`sudo apt install iverilog` on Ubuntu) for the RTL checks.

```sh
python -m unittest discover -s tests
python tools/check_rtl.py
python tools/check_rtl.py --tuned
```

## Repository guide

| Path | Contents |
| --- | --- |
| [physical.py](pauth/physical.py) · [channel.py](pauth/channel.py) | Oscillator response, tone placement, channel model, and pulse detection |
| [protocol.py](pauth/protocol.py) · [inventory.py](pauth/inventory.py) | Reader and tag state machines, session tracking, and multi-tag scheduling |
| [experiment.py](pauth/experiment.py) · [validation.py](pauth/validation.py) | Signal generation, channel sweeps, and repeated trials |
| [benchmark.py](pauth/benchmark.py) · [check_benchmark.py](tools/check_benchmark.py) | Paired simulations and consistency checks |
| [metrics.py](pauth/metrics.py) · [charts.py](pauth/charts.py) | Scoring and plotting |
| [hardware/](hardware/README.md) | Altium projects for the tag oscillator and envelope detector, with component and pad tables |
| [rtl/](rtl/) | [Tag logic](rtl/pauth.v), [testbench](rtl/testbench.v), and interface signals |
| [tests/](tests/) · [check_rtl.py](tools/check_rtl.py) | Python tests and RTL verification against generated vectors |

## License

Copyright (c) 2026 PAuth contributors. The simulator, RTL, tests, and tag hardware are licensed under [CERN-OHL-P-2.0](LICENSE).
