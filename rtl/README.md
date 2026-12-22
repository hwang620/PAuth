# Tag interface

| Signal | Contract |
|---|---|
| `clk`, `reset` | Rising edge, synchronous active-high reset |
| `wake`, `exhausted`, `target_q` | One wake strobe loads the current 12-bit target unless exhausted |
| `slot`, `edge_pulse` | Equal integration windows 1, 2, 3. Each high cycle counts one synchronized rising edge. Slot 0 is idle |
| `tick_us`, `done` | One tick per microsecond from wake. Assert done after the final count. The deadline includes 24,000 µs |
| `commit_req`, `committed` | Request remains high until an external controller confirms the persistent index or exhaustion update |
| `ack`, `reject` | One-cycle strobes. ACK follows successful commit |

`pauth_compare` uses squared 16-bit counts, a Q4.8 target, 44-bit products and a 47-bit scaled error. For A = C₂² − C₁² and B = C₃² − C₂², the decision is **5 |256 A − q B| ≤ q B**. Counts must be positive and strictly increasing. Overflow forces rejection.

`pauth_tag` is a functional RTL design. The external controller supplies the table, gate timing, synchronized inputs and nonvolatile state. The Python implementation models those services.
