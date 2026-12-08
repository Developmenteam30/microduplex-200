# MD-011 mobile validation plan

No Android device and no iPhone were attached. No mobile latency, memory, thermal, or battery number was collected. The Mac p50 figures are not a device result.

When a mid-range phone and an iPhone are available, run the same frozen codec and one approved dialogue shape, offline, with the audio device in the process.

Record, for each device:

- Model load time, from file open to the first ready frame.
- Time from the first microphone buffer to the first queued speaker buffer, including the 2240-sample prime.
- Sustained frame p50, p90, p95, and p99 over at least ten minutes, codec included.
- Real-time factor from the mean frame time.
- Peak process memory.
- Device temperature at the start, at 10 minutes, and at 30 minutes.
- Battery drop over 30 minutes of continuous duplex audio, screen state recorded.
- Behavior when a phone call or a route change interrupts audio, then the session resumes.
- A session left running long enough to show whether the pending hop or the playback queue grows.
- Airplane mode, or another explicit offline setting, for the whole run.

The shape under test stays the one a reviewer approves. This milestone does not make candidate C or B the production model. A pass on device still requires eight codebooks, both streams, and an interrupt that drops unplayed companion audio without clearing the user cache. Speech quality remains a separate question until trained weights exist, and training is still closed by MD-010.
