# MD-020 mobile feasibility

No Android device and no iPhone were attached. Battery, on-device latency, and on-device memory are `NOT_TESTED`. An M1 timing is not a mid-range phone result.

The runtime plan, not a shipped app, is: load the same Candidate C weights, capture and play 24 kHz frames through platform audio, keep the scheduler state, and ship one neural package. The frozen checkpoint and the adapter were not modified. No mobile binary was built.
