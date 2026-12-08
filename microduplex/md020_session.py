"""Local prototype session. The page and the API share this state."""

from __future__ import annotations

import threading
import time

from microduplex.md020_audio import HOP, FrameQueue, frame_activity
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md020_personality import PRESETS
from microduplex.md020_scheduler import ConversationScheduler
from microduplex.md021_io import IoSession

import numpy as np


class PrototypeSession:
    def __init__(self) -> None:
        self.language = "hindi"
        self.scheduler = ConversationScheduler("assistant")
        self.candidate = UntrainedCandidate()
        self.user_queue = FrameQueue("input")
        self.output_queue = FrameQueue("output")
        self.last_infer = None
        self.microphone_started = False
        self.io = IoSession()
        self.neural = None

    def set_personality(self, name: str) -> dict:
        self.scheduler.set_personality(name)
        return self.scheduler.preset

    def set_language(self, language: str) -> str:
        if language not in {"hindi", "english", "hinglish", "auto"}:
            raise KeyError(language)
        self.language = language
        return language

    def push_user_frame(self, samples: np.ndarray) -> dict:
        frame = self.user_queue.push(samples, self.scheduler.tick_index * (1000.0 / 75.0))
        tick = self.scheduler.tick(bool(frame["active"]))
        if tick["event"] == "barge_in":
            self.output_queue.clear()
        elif tick["companion_speaking"]:
            self.output_queue.push(np.zeros(HOP, dtype=np.float32), tick["time_ms"])
        return tick

    def synthetic_exchange(self) -> dict:
        tone = np.zeros(HOP, dtype=np.float32)
        tone[::40] = 0.2
        silent = np.zeros(HOP, dtype=np.float32)
        self.scheduler.plan(6, "speech")
        ticks = [
            self.push_user_frame(silent),
            self.push_user_frame(silent),
            self.push_user_frame(tone),
            self.push_user_frame(tone),
        ]
        pulled = self.output_queue.pull(0.0)
        return {
            "ticks": ticks,
            "user_activity_detected": frame_activity(tone),
            "output_underrun_on_pull": pulled["underrun"],
            "scheduler": self.scheduler.report(),
            "microphone_started": self.microphone_started,
        }

    def load_neural(self, schedule: str = "shared_lock") -> dict:
        from microduplex.md023_pipeline import NeuralStream
        from microduplex.md025_decoder import SCHEDULES

        chosen = schedule if schedule in SCHEDULES else "shared_lock"
        if self.neural is not None and self.neural.schedule != chosen:
            if self.neural.threads:
                self.neural.stop()
            self.neural = None
        if self.neural is None:
            self.neural = NeuralStream(self.candidate, language=lambda: self.language, device=self.io.device, max_context=self.candidate.model.max_context)
            self.neural.schedule = chosen
        self.neural.device = self.io.device
        self.neural.load_codec()
        if self.neural.equivalence is None:
            self.neural.check_equivalence()
        return self.neural.snapshot()

    def start_quantum_experiment(self, frames: int, schedule: str = "shared_lock", threads: int = 4) -> dict:
        quantum = int(frames)
        if quantum not in (1, 2, 4, 8, 16):
            raise ValueError("quantum must be 1, 2, 4, 8, or 16")
        import torch

        torch.set_num_threads(max(1, int(threads)))
        self.load_neural(schedule)
        if self.neural.threads:
            self.neural.stop()
        self.neural.exchange_frames = quantum
        self.neural.device = None
        self.neural.capture_from_device = False
        self.neural.playback_enabled = True
        self.neural.energy_barge_in = False
        self.neural.experiment_status = "running"
        self.neural.reset_diagnostics()
        self.neural.start()
        tone = np.sin(2.0 * np.pi * 440.0 * np.arange(24000, dtype=np.float32) / 24000.0).astype(np.float32)
        tone *= 0.05

        def run() -> None:
            self.neural.push_samples(tone, time.perf_counter())

        threading.Thread(target=run, name="md024-experiment", daemon=True).start()
        snap = self.neural.snapshot()
        snap["experiment_note"] = "Short local synthetic run. Ring-enqueue time is not acoustic latency. The model is untrained."
        return snap

    def start_synthetic_neural(self, seconds: float = 1.0) -> dict:
        if self.neural is None or self.neural.encoder is None:
            raise RuntimeError("load Candidate C before the synthetic pipeline")
        if self.neural.threads:
            self.neural.stop()
        self.neural.device = None
        self.neural.playback_enabled = True
        self.neural.start()
        tone = np.sin(2.0 * np.pi * 440.0 * np.arange(int(seconds * 24000), dtype=np.float32) / 24000.0).astype(np.float32)
        tone *= 0.05

        def run() -> None:
            self.neural.push_samples(tone, time.perf_counter())

        threading.Thread(target=run, name="md023-synthetic", daemon=True).start()
        return self.neural.snapshot()

    def start_live_neural(self) -> dict:
        if self.neural is None or self.neural.encoder is None:
            raise RuntimeError("load Candidate C before the live pipeline")
        if self.io.device is None:
            from microduplex.mac_audio import MacAudioDevice

            self.io.device = MacAudioDevice(output_buffer_ms=self.io.output_buffer_ms)
        if self.io.state != "listening":
            opened = self.io.start_microphone()
            if opened["state"] != "listening":
                return opened
        if self.neural.threads:
            self.neural.stop()
        self.neural.device = self.io.device
        self.neural.playback_enabled = True
        self.neural.start()
        return self.neural.snapshot()

    def stop_neural(self) -> dict:
        if self.neural is None:
            return {"loaded": False, "trained": False, "stage": "idle"}
        self.neural.request_cancel()
        self.neural.stop()
        return self.neural.snapshot()

    def interrupt_neural(self) -> dict:
        if self.neural is None:
            return {"loaded": False, "cancelled": 0}
        report = self.neural.request_cancel()
        report["snapshot"] = self.neural.snapshot()
        return report

    def reset_neural(self) -> dict:
        if self.neural is None:
            return {"loaded": False, "trained": False}
        self.neural.reset_diagnostics()
        return self.neural.snapshot()

    def diagnostics(self) -> dict:
        status = self.candidate.status()
        status.update(
            {
                "personality": self.scheduler.preset["name"],
                "personalities": list(PRESETS),
                "language": self.language,
                "context_length": self.candidate.model.max_context,
                "production_ready": False,
                "live_microphone": self.io.state,
                "playback": self.io.playing,
                "input_drops": self.io.status()["input_drops"],
                "output_underruns": self.io.status()["output_underruns"],
                "interrupts": self.io.interrupts,
                "cancellation_ms": self.io.status()["cancellation"],
                "audio": self.io.status(),
                "scheduler_input_drops": self.user_queue.dropped,
                "scheduler_output_underruns": self.output_queue.underruns,
                "last_infer": self.last_infer,
                "neural": self._neural_view(),
            }
        )
        return status

    def _neural_view(self) -> dict:
        if self.neural is None:
            return {
                "loaded": False,
                "codec_loaded": False,
                "trained": False,
                "natural_speech": False,
                "experimental_model_output": True,
                "language_competence": False,
                "context": self.candidate.model.max_context,
                "stage": "idle",
                "input_frames": 0,
                "tokens": 0,
                "dropped_frames": 0,
                "deadline_misses": 0,
                "cancelled": 0,
                "stale_rejected": 0,
                "underruns": 0,
                "session_seconds": 0.0,
                "cpu_percent": None,
                "peak_rss_bytes": None,
                "queue_depths": {},
                "latency": {},
                "exchange_frames": 1,
                "schedule": "shared_lock",
                "experiment_status": "idle",
                "playback_ring_to_callback": {},
                "last_interrupt": {},
            }
        return self.neural.snapshot()
