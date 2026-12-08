"""Microphone to speaker workers for untrained Candidate C.

Audio callbacks never enter this module. Capture, encode, inference, decode,
and playback each run on their own thread. Queues are bounded. A generation
id drops work that belongs to an older turn after barge-in.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time

import numpy as np
import torch

from microduplex.md020_candidate import LANGUAGES
from microduplex.md023_infer import BlockCacheStep, architecture_facts, cache_matches_sequence
from microduplex.md023_tokens import (
    CODEBOOKS,
    FRAME_DEADLINE_MS,
    DropQueue,
    HopFramer,
    summarize,
    validate_input_frame,
    validate_output_tokens,
)

HOP = 320
PRIME = 2240


def current_rss_bytes() -> int | None:
    try:
        text = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        return int(text) * 1024
    except (subprocess.CalledProcessError, ValueError):
        return None


def current_cpu_percent() -> float | None:
    try:
        text = subprocess.check_output(["ps", "-o", "%cpu=", "-p", str(os.getpid())], text=True).strip()
        return float(text)
    except (subprocess.CalledProcessError, ValueError):
        return None


class NeuralStream:
    def __init__(
        self,
        candidate,
        language=None,
        device=None,
        max_context: int = 1200,
        frame_limit: int = 32,
        infer_limit: int = 4,
        decode_limit: int = 8,
        play_limit: int = 8,
        threshold: float = 0.2,
    ):
        if candidate.parameters != 3_982_720 or candidate.optimizer_steps != 0 or candidate.trained:
            raise RuntimeError("Candidate C is not the frozen untrained model")
        self.candidate = candidate
        self.language = language or (lambda: "hindi")
        self.device = device
        self.threshold = threshold
        self.energy_barge_in = True
        self.playback_enabled = True
        self.max_context = max_context
        self.stepper = BlockCacheStep(candidate.model, max_context, self._language_id())
        self.candidate.model.eval()
        self.framer = HopFramer(HOP)
        self.frame_q = DropQueue(frame_limit)
        self.infer_q = DropQueue(infer_limit)
        self.decode_q = DropQueue(decode_limit)
        self.play_q = DropQueue(play_limit)
        self.encoder = None
        self.decoder = None
        self.codec = None
        self.codec_lock = threading.Lock()
        self.control = threading.Lock()
        self.stop_event = threading.Event()
        self.threads: list[threading.Thread] = []
        self.generation = 0
        self._seen_generation = 0
        self.cancel_count = 0
        self.cancel_requested_at: float | None = None
        self.playback_cancel_pending = False
        self.decoder_reset_pending = False
        self.started_at: float | None = None
        self.stage = "idle"
        self.playing = False
        self.busy = 0
        self.held = np.zeros(0, dtype=np.float32)
        self.capture_reads = 0
        self.framed_hops = 0
        self.input_frames = 0
        self.tokens = 0
        self.encode_failures = 0
        self.validated_outputs = 0
        self.invalid_inputs = 0
        self.invalid_outputs = 0
        self.inference_errors = 0
        self.decoder_failures = 0
        self.empty_decodes = 0
        self.dropped_frames = 0
        self.playback_drops = 0
        self.played = 0
        self.played_samples = 0
        self.deadline_misses = 0
        self.stale_rejected = 0
        self.peak_rss = current_rss_bytes() or 0
        self.errors: list[str] = []
        self.last_interrupt: dict = {}
        self._latency: dict[str, list[float]] = {
            name: []
            for name in (
                "framing",
                "encode",
                "input_queue",
                "inference",
                "validation",
                "decode",
                "output_queue",
                "speaker",
                "input_to_model",
                "input_to_decoded",
                "input_to_speaker",
                "infer_cancel",
                "output_cancel",
                "stale_reject",
                "codec_lock",
            )
        }
        self.pending_codec_samples = 0
        self.equivalence: dict | None = None
        self.architecture = architecture_facts(candidate.model)

    def _language_id(self) -> int:
        name = self.language()
        if name == "auto":
            name = "hindi"
        return int(LANGUAGES[name])

    def _note_rss(self) -> None:
        rss = current_rss_bytes()
        if rss is not None:
            self.peak_rss = max(self.peak_rss, rss)

    def _generation(self) -> int:
        with self.control:
            return self.generation

    def _mark_busy(self, delta: int) -> None:
        with self.control:
            self.busy += delta

    def _reject_stale(self) -> None:
        self.stale_rejected += 1
        if self.cancel_requested_at is not None:
            self._latency["stale_reject"].append((time.perf_counter() - self.cancel_requested_at) * 1000.0)

    def load_codec(self):
        if self.encoder is not None:
            return self.codec
        from microduplex.live_pipeline import StreamingDecoder, StreamingEncoder, load_frozen_codec

        codec = load_frozen_codec()
        if int(codec.sample_rate) != 24000 or float(codec.bandwidth) != 6.0:
            raise RuntimeError("codec is not the frozen 24 kHz 6 kbps model")
        encoder = StreamingEncoder(codec)
        decoder = StreamingDecoder(codec)
        if int(encoder.session.hop) != HOP or int(encoder.session.prime) != PRIME:
            raise RuntimeError("streaming adapter timing changed")
        self.codec = codec
        self.encoder = encoder
        self.decoder = decoder
        return codec

    def check_equivalence(self) -> dict:
        if self.threads:
            raise RuntimeError("equivalence waits until the workers are stopped")
        limit = self.max_context
        report = cache_matches_sequence(self.candidate.model, frames=4, max_context=min(32, limit))
        self.candidate.model.set_max_context(limit)
        self.equivalence = report
        return report

    def start(self) -> None:
        if self.threads:
            return
        self.stop_event.clear()
        self.started_at = time.perf_counter() if self.started_at is None else self.started_at
        self.stage = "running"
        if self.device is not None:
            self._spawn(self._capture_loop, "md023-capture")
        if self.encoder is not None:
            self._spawn(self._encode_loop, "md023-encode")
        self._spawn(self._infer_loop, "md023-infer")
        if self.decoder is not None:
            self._spawn(self._decode_loop, "md023-decode")
            self._spawn(self._play_loop, "md023-play")

    def _spawn(self, target, name: str) -> None:
        thread = threading.Thread(target=target, name=name, daemon=True)
        thread.start()
        self.threads.append(thread)

    def stop(self) -> None:
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=3.0)
        self.threads = [thread for thread in self.threads if thread.is_alive()]
        self.playing = False
        self.stage = "stopped"
        self.stepper.reset()
        self.framer.reset()
        if self.encoder is not None:
            self.encoder.session.reset()
        if self.decoder is not None:
            self.decoder.session.reset()
        self._note_rss()

    def request_cancel(self) -> dict:
        now = time.perf_counter()
        with self.control:
            self.generation += 1
            generation = self.generation
            self.cancel_count += 1
            self.cancel_requested_at = now
            self.playback_cancel_pending = True
            self.decoder_reset_pending = True
            self.playing = False
            drained = self.infer_q.drain() + self.decode_q.drain() + self.play_q.drain() + self.frame_q.drain()
        self.stage = "cancelled"
        return {"generation": generation, "drained": drained, "capture_open": self.device is None or bool(getattr(self.device, "started", True))}

    def push_samples(self, samples: np.ndarray, t_capture: float | None = None) -> int:
        stamp = time.perf_counter() if t_capture is None else t_capture
        frames = self.framer.push(samples)
        framed = time.perf_counter()
        if frames:
            self._latency["framing"].append((framed - stamp) * 1000.0)
        generation = self._generation()
        self.framed_hops += len(frames)
        queued = 0
        for frame in frames:
            packet = {"samples": frame, "generation": generation, "t_capture": stamp, "t_framed": framed}
            if self.frame_q.put(packet):
                queued += 1
            else:
                self.dropped_frames += 1
        return queued

    def submit_codes(self, codes: torch.Tensor, t_capture: float | None = None) -> bool:
        verdict = validate_input_frame(torch.as_tensor(codes))
        if not verdict["ok"]:
            self.invalid_inputs += 1
            return False
        now = time.perf_counter()
        packet = {
            "codes": torch.as_tensor(codes, dtype=torch.long).reshape(CODEBOOKS).clone(),
            "generation": self._generation(),
            "t_capture": now if t_capture is None else t_capture,
            "t_encoded": now,
        }
        if not self.infer_q.put(packet):
            self.dropped_frames += 1
            return False
        self.input_frames += 1
        self.tokens += CODEBOOKS
        return True

    def _capture_loop(self) -> None:
        from microduplex.mac_audio import convert_to_model_rate

        while not self.stop_event.is_set():
            device = self.device
            if device is None:
                return
            chunk = device.read(0.05)
            if chunk is None:
                continue
            self.capture_reads += 1
            self.stage = "capture"
            audio, self.held = convert_to_model_rate(chunk.samples, int(getattr(device, "device_rate", 24000)), self.held)
            if audio.size and self.encoder is not None:
                peak = float(np.max(np.abs(audio)))
                if self.energy_barge_in and self.playing and peak >= self.threshold:
                    self.request_cancel()
                self.push_samples(audio, chunk.perf_counter)

    def _encode_loop(self) -> None:
        while not self.stop_event.is_set():
            packet = self.frame_q.get(0.05)
            if packet is None:
                continue
            self._mark_busy(1)
            try:
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                self.stage = "encode"
                wait_started = time.perf_counter()
                with self.codec_lock:
                    self._latency["codec_lock"].append((time.perf_counter() - wait_started) * 1000.0)
                    frames, elapsed = self.encoder.push(packet["samples"])
                    self.pending_codec_samples = int(self.encoder.pending())
                self._latency["encode"].append(elapsed * 1000.0)
                if not frames:
                    continue
                share = elapsed / len(frames)
                for frame in frames:
                    codes = frame.reshape(CODEBOOKS).to(dtype=torch.long)
                    verdict = validate_input_frame(codes)
                    self.input_frames += 1
                    self.tokens += CODEBOOKS
                    if not verdict["ok"]:
                        self.invalid_inputs += 1
                        continue
                    now = time.perf_counter()
                    item = {
                        "codes": codes.clone(),
                        "generation": packet["generation"],
                        "t_capture": packet["t_capture"],
                        "t_encoded": now,
                        "encode_seconds": share,
                    }
                    if not self.infer_q.put(item):
                        self.dropped_frames += 1
            except Exception as exc:
                self.encode_failures += 1
                self._remember(exc)
            finally:
                self._mark_busy(-1)

    def _infer_loop(self) -> None:
        while not self.stop_event.is_set():
            current = self._generation()
            if current != self._seen_generation:
                if self.cancel_requested_at is not None and self._seen_generation != current:
                    self._latency["infer_cancel"].append((time.perf_counter() - self.cancel_requested_at) * 1000.0)
                self._seen_generation = current
                self.stepper.reset()
            packet = self.infer_q.get(0.05)
            if packet is None:
                continue
            self._mark_busy(1)
            try:
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                self.stage = "inference"
                began = time.perf_counter()
                self._latency["input_queue"].append((began - packet["t_encoded"]) * 1000.0)
                self._latency["input_to_model"].append((began - packet["t_capture"]) * 1000.0)
                self.stepper.language_id = self._language_id()
                try:
                    result = self.stepper.step(packet["codes"])
                except Exception as exc:
                    self.inference_errors += 1
                    self._remember(exc)
                    continue
                self._latency["inference"].append(result["seconds"] * 1000.0)
                if result["deadline_miss"]:
                    self.deadline_misses += 1
                valid_started = time.perf_counter()
                verdict = validate_output_tokens(result["codes"])
                self._latency["validation"].append((time.perf_counter() - valid_started) * 1000.0)
                if not verdict["ok"]:
                    self.invalid_outputs += 1
                    continue
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                self.validated_outputs += 1
                if not self.playback_enabled or self.decoder is None:
                    continue
                item = {
                    "codes": result["codes"].clone(),
                    "generation": packet["generation"],
                    "t_capture": packet["t_capture"],
                    "t_inferred": time.perf_counter(),
                }
                if not self.decode_q.put(item):
                    self.dropped_frames += 1
            finally:
                self._mark_busy(-1)

    def _decode_loop(self) -> None:
        while not self.stop_event.is_set():
            if self.decoder_reset_pending:
                with self.codec_lock:
                    self.decoder.session.reset()
                self.decoder_reset_pending = False
            packet = self.decode_q.get(0.05)
            if packet is None:
                continue
            self._mark_busy(1)
            try:
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                verdict = validate_output_tokens(packet["codes"])
                if not verdict["ok"]:
                    self.invalid_outputs += 1
                    continue
                self.stage = "decode"
                try:
                    wait_started = time.perf_counter()
                    with self.codec_lock:
                        self._latency["codec_lock"].append((time.perf_counter() - wait_started) * 1000.0)
                        started = time.perf_counter()
                        audio = np.asarray(self.decoder.decode_frame(packet["codes"]), dtype=np.float32).reshape(-1)
                        finished = time.perf_counter()
                except Exception as exc:
                    self.decoder_failures += 1
                    self._remember(exc)
                    continue
                self._latency["decode"].append((finished - started) * 1000.0)
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                if audio.size == 0:
                    self.empty_decodes += 1
                    continue
                item = {
                    "audio": audio,
                    "generation": packet["generation"],
                    "t_capture": packet["t_capture"],
                    "t_decoded": finished,
                }
                self._latency["input_to_decoded"].append((finished - packet["t_capture"]) * 1000.0)
                if not self.play_q.put(item):
                    self.dropped_frames += 1
            finally:
                self._mark_busy(-1)

    def _play_loop(self) -> None:
        while not self.stop_event.is_set():
            self._apply_playback_cancel()
            packet = self.play_q.get(0.05)
            if packet is None:
                continue
            self._mark_busy(1)
            try:
                now = time.perf_counter()
                self._latency["output_queue"].append((now - packet["t_decoded"]) * 1000.0)
                with self.control:
                    if packet["generation"] != self.generation or self.playback_cancel_pending:
                        self.stale_rejected += 1
                        if self.cancel_requested_at is not None:
                            self._latency["stale_reject"].append((time.perf_counter() - self.cancel_requested_at) * 1000.0)
                        continue
                    self.stage = "playback"
                    write_started = time.perf_counter()
                    device = self.device
                    if device is not None:
                        accepted = device.write(packet["audio"])
                        if accepted is False:
                            self.playback_drops += 1
                    self.played += 1
                    self.played_samples += int(packet["audio"].size)
                    self.playing = True
                    written = time.perf_counter()
                self._latency["speaker"].append((written - write_started) * 1000.0)
                self._latency["input_to_speaker"].append((written - packet["t_capture"]) * 1000.0)
            finally:
                self._mark_busy(-1)

    def _apply_playback_cancel(self) -> None:
        with self.control:
            if not self.playback_cancel_pending:
                return
            self.playback_cancel_pending = False
            device = self.device
            started = self.cancel_requested_at or time.perf_counter()
        info = None
        if device is not None and hasattr(device, "interrupt_output"):
            info = device.interrupt_output()
        elif device is not None and hasattr(device, "drop_output"):
            device.drop_output()
        self._latency["output_cancel"].append((time.perf_counter() - started) * 1000.0)
        if isinstance(info, dict):
            self.last_interrupt = {key: value for key, value in info.items() if isinstance(value, (int, float, str, bool, type(None)))}

    def _remember(self, exc: Exception) -> None:
        if len(self.errors) < 8:
            self.errors.append(f"{type(exc).__name__}: {exc}")

    def wait_until_idle(self, timeout: float) -> bool:
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            with self.control:
                busy = self.busy
            pending = self.frame_q.depth() + self.infer_q.depth() + self.decode_q.depth() + self.play_q.depth()
            if busy == 0 and pending == 0:
                return True
            time.sleep(0.01)
        return False

    def reset_diagnostics(self) -> None:
        for values in self._latency.values():
            values.clear()
        self.capture_reads = 0
        self.framed_hops = 0
        self.input_frames = 0
        self.tokens = 0
        self.encode_failures = 0
        self.validated_outputs = 0
        self.invalid_inputs = 0
        self.invalid_outputs = 0
        self.inference_errors = 0
        self.decoder_failures = 0
        self.empty_decodes = 0
        self.dropped_frames = 0
        self.playback_drops = 0
        self.played = 0
        self.played_samples = 0
        self.deadline_misses = 0
        self.stale_rejected = 0
        self.cancel_count = 0
        self.errors.clear()
        self.frame_q.dropped = 0
        self.infer_q.dropped = 0
        self.decode_q.dropped = 0
        self.play_q.dropped = 0
        self.started_at = time.perf_counter()

    def workers_alive(self) -> list[str]:
        return [thread.name for thread in self.threads if thread.is_alive()]

    def snapshot(self) -> dict:
        device = self.device
        rss = current_rss_bytes()
        if rss is not None:
            self.peak_rss = max(self.peak_rss, rss)
        elapsed = 0.0 if self.started_at is None else time.perf_counter() - self.started_at
        underruns = 0 if device is None else int(getattr(device, "output_underruns", 0))
        return {
            "loaded": True,
            "codec_loaded": self.encoder is not None,
            "trained": False,
            "natural_speech": False,
            "experimental_model_output": True,
            "language_competence": False,
            "full_duplex_conversation": False,
            "context": self.max_context,
            "stage": self.stage,
            "input_frames": self.framed_hops,
            "encoded_frames": self.input_frames,
            "tokens": self.tokens,
            "encode_failures": self.encode_failures,
            "validated_outputs": self.validated_outputs,
            "invalid_inputs": self.invalid_inputs,
            "invalid_outputs": self.invalid_outputs,
            "inference_errors": self.inference_errors,
            "decoder_failures": self.decoder_failures,
            "empty_decodes": self.empty_decodes,
            "dropped_frames": self.frame_q.dropped + self.infer_q.dropped + self.decode_q.dropped + self.play_q.dropped,
            "playback_drops": self.playback_drops,
            "played": self.played,
            "played_samples": self.played_samples,
            "deadline_misses": self.deadline_misses,
            "deadline_ms": FRAME_DEADLINE_MS,
            "cancelled": self.cancel_count,
            "stale_rejected": self.stale_rejected,
            "underruns": underruns,
            "session_seconds": elapsed,
            "cpu_percent": current_cpu_percent(),
            "rss_bytes": rss,
            "peak_rss_bytes": self.peak_rss,
            "queue_depths": {
                "frames": self.frame_q.depth(),
                "inference": self.infer_q.depth(),
                "decode": self.decode_q.depth(),
                "playback": self.play_q.depth(),
            },
            "queue_limits": {
                "frames": self.frame_q.maxsize,
                "inference": self.infer_q.maxsize,
                "decode": self.decode_q.maxsize,
                "playback": self.play_q.maxsize,
            },
            "backpressure_drops": {
                "frames": self.frame_q.dropped,
                "inference": self.infer_q.dropped,
                "decode": self.decode_q.dropped,
                "playback": self.play_q.dropped,
            },
            "pending_hop_samples": self.framer.pending_samples(),
            "pending_codec_samples": self.pending_codec_samples,
            "tail_policy": "A remainder shorter than one 320-sample hop stays pending. The frozen adapter is not given zero-fill.",
            "capture_reads": self.capture_reads,
            "generation": self._generation(),
            "workers": self.workers_alive(),
            "playing": self.playing,
            "playback_enabled": self.playback_enabled,
            "energy_barge_in": self.energy_barge_in,
            "optimizer_steps": self.candidate.optimizer_steps,
            "parameters": self.candidate.parameters,
            "incremental_inference": True,
            "incremental_method": "existing TransformerBlock cache, one new frame, no full-sequence recompute",
            "matches_sequence_forward": None if self.equivalence is None else bool(self.equivalence.get("matches")),
            "equivalence": self.equivalence,
            "latency": {name: summarize(values) for name, values in self._latency.items()},
            "errors": list(self.errors),
            "last_interrupt": self.last_interrupt,
            "callback_invokes_model": False,
        }
