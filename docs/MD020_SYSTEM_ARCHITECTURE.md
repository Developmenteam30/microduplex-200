# MD-020 system architecture

Candidate C stays the experimental model. d1, the EnCodec checkpoint, and the streaming adapter were not edited. The live d1 path in `microduplex/live_pipeline.py` is still the frozen stack. MD-020 adds a separate session.

| Piece | Role | Limit |
| --- | --- | --- |
| `md020_audio.py` | 24 kHz frame queues, drop and underrun counts, energy activity | Energy activity is not a neural VAD and is not in the package |
| `md020_scheduler.py` | Input and output on one frame clock. Input stays open during output | Scheduling, not learned behavior |
| `md020_candidate.py` | Loads Candidate C, runs a forward, records that it is untrained | No optimizer step |
| `md020_personality.py` | Friend, assistant, girlfriend, wife | Configuration only |
| `md020_session.py` | Wires the queues, the scheduler, and the model | Microphone is not started |
| `md020_ui.py` | Local page on 127.0.0.1 | No production mark |
| `md020_mobile.py` | Runtime plan | No device measurement |
| `live_pipeline.py`, `mac_audio.py` | Existing d1 capture path | Not retargeted at Candidate C |

What already worked before this milestone: frozen EnCodec streaming, d1 frame step, Candidate C shape, the synthetic training gate that denies real training, and the package count of 109,102,409 bytes.

What works only on synthetic flags: barge-in, overlap, backchannel, and pause.

What needs a trained model: natural speech, conversational duplex, and personality differences in the audio.

What needs data: Hindi, English, and Hinglish conversation. FLEURS was not used.

What cannot be claimed from this Mac: mid-range phone latency, battery, or memory.

MD-023 adds `md023_infer.py`, `md023_pipeline.py`, and `md023_tokens.py`. Those workers call the existing Candidate C modules and the existing EnCodec streaming adapter. They do not edit d1, the adapter, the checkpoint, or the Candidate C configuration. The d1 path in `live_pipeline.py` is still the d1 path.
