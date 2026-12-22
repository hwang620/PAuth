# Tag hardware

Open the oscillator project in Altium Designer and the envelope detector layout in KiCad 10.

| Circuit | Design files |
| --- | --- |
| Tunnel-diode oscillator | [neg_amplifier.PrjPcb](oscillator/neg_amplifier.PrjPcb) · [SchDoc](oscillator/neg_amplifier.SchDoc) · [PcbDoc](oscillator/neg_amplifier.PcbDoc) · [Components](oscillator/components.csv) · [Pads](oscillator/pads.csv) |
| Envelope detector | [KiCad PCB](envelope-detector/Detector-TS3021.kicad_pcb) |

## Assembly notes

- **Oscillator** — Keep [Constraints.xml](oscillator/Constraints.xml) alongside the project. Tune C1, Ct and L1 for the target frequency.
- **Envelope detector** — Tune C1, C2 and L1. Confirm the units for L2 and L3 (both marked 100 mH), select the alternative component values and leave R14 unpopulated.

[CERN-OHL-P-2.0](../LICENSE)
