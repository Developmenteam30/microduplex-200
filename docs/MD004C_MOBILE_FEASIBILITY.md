# MD-004C mobile feasibility

Android: NOT TESTED. `adb devices` listed no handset. No package was installed.

iOS: NOT TESTED. `xcrun` listed an iPhone as offline. No app was installed or run. Simulators were not used as a substitute for that phone.

The latency, memory, and RTF figures in `MD004C_LATENCY_RESULTS.md` are from an Apple M1 laptop running an x86_64 process under Rosetta. They are not mobile measurements. A desktop RTF under 1 does not say an Android or iOS CPU will hold 40 ms chunks.

What would have to be measured on a device, and was not:

- The same stateful adapter, 6 kbps, 24 kHz
- Steady-state RTF at 20 ms and 40 ms
- First-output compute
- Peak memory of the codec process, not the laptop Python process
- A build that does not ship desktop torch

Until those numbers exist, no chunk size is a mobile operating point.
