"""Microphone to speaker workers for untrained Candidate C.

Audio callbacks never enter this module. Capture, encode, inference, decode,
and playback each run on their own thread. Queues are bounded. A generation
id drops work that belongs to an older turn after barge-in.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import threading
import time
from collections import deque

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
EXCHANGE_QUANTA = (1, 2, 4, 8, 16)


def interruption_decision(*, enabled: bool, playing: bool, peak: float, threshold: float) -> dict:
    """Energy gate used by the capture worker. This is not echo cancellation or a VAD."""
    if not enabled:
        return {"interrupt": False, "reason": "disabled"}
    if not playing:
        return {"interrupt": False, "reason": "playback_not_active"}
    if not np.isfinite(peak):
        return {"interrupt": False, "reason": "non_finite_peak"}
    if float(peak) >= float(threshold):
        return {"interrupt": True, "reason": "amplitude_threshold"}
    return {"interrupt": False, "reason": "below_threshold"}


def read_device_counters(device, boundary: str) -> dict:
    """One read of the audio counters. Start and end must use this same function."""
    from datetime import datetime, timezone

    stamp = time.perf_counter()
    wall = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    fields = (
        ("output_underruns", "MacAudioDevice.output_underruns"),
        ("output_callbacks", "MacAudioDevice.output_callbacks"),
        ("input_callbacks", "MacAudioDevice.input_callbacks"),
        ("dropped_input_chunks", "MacAudioDevice.dropped_input_chunks"),
        ("dropped_output_chunks", "MacAudioDevice.dropped_output_chunks"),
        ("late_output_callbacks", "MacAudioDevice.late_output_callbacks"),
    )
    counters = []
    for name, source in fields:
        value = 0 if device is None else int(getattr(device, name, 0))
        counters.append(
            {
                "name": name,
                "source": source,
                "value": value,
                "perf_counter": stamp,
                "wall_utc": wall,
                "boundary": boundary,
            }
        )
    return {"boundary": boundary, "perf_counter": stamp, "wall_utc": wall, "counters": counters}


def counter_delta(start: dict, end: dict) -> list[dict]:
    before = {item["name"]: item for item in start["counters"]}
    rows = []
    for item in end["counters"]:
        origin = before[item["name"]]
        rows.append(
            {
                "name": item["name"],
                "source": item["source"],
                "start": origin["value"],
                "end": item["value"],
                "delta": item["value"] - origin["value"],
                "start_wall_utc": start["wall_utc"],
                "end_wall_utc": end["wall_utc"],
                "start_boundary": start["boundary"],
                "end_boundary": end["boundary"],
                "sampling_boundary": f"{start['boundary']} -> {end['boundary']}",
            }
        )
    return rows


# Previous process CPU sample. The first current_cpu_percent() call stores a
# baseline and returns None. A reported 0 would mean "no time has passed yet",
# which is not a measurement.
_CPU_BASELINE = {"wall": None, "process": None}


def reset_process_cpu_baseline() -> None:
    """Drop the CPU sample baseline. The next reading returns None."""
    _CPU_BASELINE["wall"] = None
    _CPU_BASELINE["process"] = None


def _positive_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if value <= 0:
        return None
    return value


def _rss_from_psutil() -> int | None:
    import psutil

    return _positive_int(int(psutil.Process().memory_info().rss))


def _rss_from_windows() -> int | None:
    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(ProcessMemoryCounters)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = getattr(kernel, "K32GetProcessMemoryInfo", None)
    if query is None:
        return None
    query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong]
    query.restype = ctypes.c_int
    if not query(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return _positive_int(int(counters.WorkingSetSize))


def _rss_from_ps() -> int | None:
    """Unix `ps` resident set, converted from KiB to bytes. Never used on Windows."""
    if sys.platform == "win32":
        return None
    try:
        text = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
        kibibytes = int(text)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None
    if kibibytes <= 0:
        return None
    return kibibytes * 1024


def current_rss_bytes() -> int | None:
    """Resident set size of this process in bytes.

    Returns None when the operating system does not provide a measurement.
    Zero is not used as a stand-in for a missing reading.
    """
    readers = [_rss_from_psutil, _rss_from_windows if sys.platform == "win32" else _rss_from_ps]
    for reader in readers:
        try:
            value = reader()
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def _cpu_seconds_from_psutil() -> float | None:
    import psutil

    times = psutil.Process().cpu_times()
    return float(times.user + times.system)


def _cpu_seconds_from_windows() -> float | None:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_ulonglong),
    ]
    kernel.GetProcessTimes.restype = ctypes.c_int
    created = ctypes.c_ulonglong()
    exited = ctypes.c_ulonglong()
    kernel_time = ctypes.c_ulonglong()
    user_time = ctypes.c_ulonglong()
    if not kernel.GetProcessTimes(
        kernel.GetCurrentProcess(),
        ctypes.byref(created),
        ctypes.byref(exited),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        return None
    return (int(kernel_time.value) + int(user_time.value)) / 10_000_000


def _cpu_seconds_from_resource() -> float | None:
    if sys.platform == "win32":
        return None
    try:
        import resource
    except ImportError:
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _process_cpu_seconds() -> float | None:
    for reader in (_cpu_seconds_from_psutil, _cpu_seconds_from_windows if sys.platform == "win32" else _cpu_seconds_from_resource):
        try:
            value = reader()
        except Exception:
            value = None
        if value is not None:
            return value
    return None


def current_cpu_percent() -> float | None:
    """Process CPU utilization since the previous call, not system utilization.

    The value uses the same scale as Unix `ps %cpu`: 100 means one full core,
    and more than one core can push it above 100. The first call after import
    or reset_process_cpu_baseline() establishes a baseline and returns None.
    The reading does not wait or spawn a process when psutil or the platform
    clock is available.
    """
    process_seconds = _process_cpu_seconds()
    now = time.monotonic()
    previous_wall = _CPU_BASELINE["wall"]
    previous_process = _CPU_BASELINE["process"]
    _CPU_BASELINE["wall"] = now
    _CPU_BASELINE["process"] = process_seconds
    if process_seconds is None or previous_wall is None or previous_process is None:
        return None
    elapsed = now - previous_wall
    if elapsed <= 0:
        return None
    return (process_seconds - previous_process) / elapsed * 100.0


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
        self.exchange_frames = 1
        self.capture_from_device = True
        self.experiment_status = "idle"
        self.flush_partial = False
        self.tail_flushes = 0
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
        self.decode_model = None
        self.schedule = "shared_lock"
        self.batch_decode = False
        self.playback_low_water = 2
        self.codec_lock = threading.Lock()
        self.encode_lock = self.codec_lock
        self.decode_lock = self.codec_lock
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
                "input_to_playback_ring_enqueue_ms",
                "infer_cancel",
                "output_cancel",
                "stale_reject",
                "codec_lock",
                "codec_lock_hold",
                "encode_lock_wait",
                "encode_lock_hold",
                "decode_lock_wait",
                "decode_lock_hold",
                "first_output_frame_ms",
                "batch_complete_ms",
                "schedule_to_encode",
            )
        }
        self._encode_batch: list[dict] = []
        self._decode_batch: list[dict] = []
        self._capture_times: deque = deque()
        self.incomplete_quantum_drops = 0
        self.duplicate_played = 0
        self.gap_played = 0
        self.non_hop_audio = 0
        self._last_played_index: int | None = None
        self._play_generation: int | None = None
        self.last_events = {
            "input_capture": None,
            "input_frame_ready": None,
            "encode_complete": None,
            "inference_complete": None,
            "decode_complete": None,
            "playback_ring_enqueue": None,
        }
        self.last_frame_events = {}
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

    def load_codec(self, codec=None):
        if self.encoder is not None:
            return self.codec
        from microduplex.live_pipeline import StreamingDecoder, StreamingEncoder, load_frozen_codec

        if codec is None:
            codec = load_frozen_codec()
        if int(codec.sample_rate) != 24000 or float(codec.bandwidth) != 6.0:
            raise RuntimeError("codec is not the frozen 24 kHz 6 kbps model")
        encoder = StreamingEncoder(codec)
        decode_model = codec
        if self.schedule in ("independent_decoder", "bounded_concurrent"):
            from microduplex.md025_decoder import tied_decoder_shell

            decode_model = tied_decoder_shell(codec)
            self.encode_lock = threading.Lock()
            self.decode_lock = threading.Lock()
        elif self.schedule == "separate_locks":
            self.encode_lock = threading.Lock()
            self.decode_lock = threading.Lock()
        else:
            self.encode_lock = self.codec_lock
            self.decode_lock = self.codec_lock
        decoder = StreamingDecoder(decode_model)
        if int(encoder.session.hop) != HOP or int(encoder.session.prime) != PRIME:
            raise RuntimeError("streaming adapter timing changed")
        self.codec = codec
        self.decode_model = decode_model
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
        if self.device is not None and self.capture_from_device:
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
        self._encode_batch = []
        self._decode_batch = []
        self.playing = False
        self.stage = "stopped"
        if self.experiment_status == "running":
            self.experiment_status = "stopped"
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
            self._last_played_index = None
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
            self.last_events["input_frame_ready"] = framed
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
                self.last_events["input_capture"] = chunk.perf_counter
                peak = float(np.max(np.abs(audio)))
                decision = interruption_decision(
                    enabled=self.energy_barge_in,
                    playing=self.playing,
                    peak=peak,
                    threshold=self.threshold,
                )
                if decision["interrupt"]:
                    self.request_cancel()
                self.push_samples(audio, chunk.perf_counter)

    def _encode_loop(self) -> None:
        while not self.stop_event.is_set():
            if self._encode_batch and self._encode_batch[0]["generation"] != self._generation():
                self.incomplete_quantum_drops += len(self._encode_batch)
                self._encode_batch = []
            packet = self.frame_q.get(0.05)
            if packet is None:
                if self.flush_partial and self._encode_batch:
                    batch = self._encode_batch
                    self._encode_batch = []
                    self.tail_flushes += 1
                    self._mark_busy(1)
                    try:
                        self._flush_encode(batch)
                    except Exception as exc:
                        self.encode_failures += 1
                        self._remember(exc)
                    finally:
                        self._mark_busy(-1)
                continue
            self._mark_busy(1)
            try:
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                if self._encode_batch and packet["generation"] != self._encode_batch[0]["generation"]:
                    self._flush_encode(self._encode_batch)
                    self._encode_batch = []
                self._encode_batch.append(packet)
                if len(self._encode_batch) >= self.exchange_frames:
                    batch = self._encode_batch
                    self._encode_batch = []
                    self._flush_encode(batch)
            except Exception as exc:
                self.encode_failures += 1
                self._remember(exc)
            finally:
                self._mark_busy(-1)
        if self._encode_batch:
            self.incomplete_quantum_drops += len(self._encode_batch)
            self._encode_batch = []

    def _flush_encode(self, batch: list[dict]) -> None:
        if not batch:
            return
        if batch[0]["generation"] != self._generation():
            self.incomplete_quantum_drops += len(batch)
            return
        samples = np.concatenate([packet["samples"] for packet in batch])
        for packet in batch:
            self._capture_times.append((packet["t_capture"], packet["t_framed"], packet["generation"]))
        self.stage = "encode"
        if self.schedule == "decoder_priority":
            while (
                not self.stop_event.is_set()
                and self.decode_q.depth() > 0
                and self.play_q.depth() < self.playback_low_water
            ):
                time.sleep(0.001)
        wait_started = time.perf_counter()
        with self.encode_lock:
            acquired = time.perf_counter()
            waited = (acquired - wait_started) * 1000.0
            self._latency["codec_lock"].append(waited)
            self._latency["encode_lock_wait"].append(waited)
            self._latency["schedule_to_encode"].append((acquired - batch[0]["t_framed"]) * 1000.0)
            frames, elapsed = self.encoder.push(samples)
            released = time.perf_counter()
            self.pending_codec_samples = int(self.encoder.pending())
        held = (released - acquired) * 1000.0
        self._latency["codec_lock_hold"].append(held)
        self._latency["encode_lock_hold"].append(held)
        self._latency["encode"].append(elapsed * 1000.0)
        self.last_events["encode_complete"] = released
        if not frames:
            return
        share = elapsed / len(frames)
        for frame in frames:
            codes = frame.reshape(CODEBOOKS).to(dtype=torch.long)
            verdict = validate_input_frame(codes)
            self.input_frames += 1
            self.tokens += CODEBOOKS
            t_capture, _t_framed, generation = self._capture_times.popleft() if self._capture_times else (batch[0]["t_capture"], batch[0]["t_framed"], batch[0]["generation"])
            if not verdict["ok"]:
                self.invalid_inputs += 1
                continue
            now = time.perf_counter()
            item = {
                "codes": codes.clone(),
                "generation": generation,
                "t_capture": t_capture,
                "t_framed": _t_framed,
                "t_encoded": now,
                "encode_seconds": share,
            }
            if not self.infer_q.put(item):
                self.dropped_frames += 1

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
                inferred = time.perf_counter()
                self.last_events["inference_complete"] = inferred
                item = {
                    "codes": result["codes"].clone(),
                    "generation": packet["generation"],
                    "t_capture": packet["t_capture"],
                    "t_framed": packet.get("t_framed"),
                    "t_encoded": packet.get("t_encoded"),
                    "t_inferred": inferred,
                    "frame_index": int(result["frame_index"]),
                }
                if not self.decode_q.put(item):
                    self.dropped_frames += 1
            finally:
                self._mark_busy(-1)

    def _decode_loop(self) -> None:
        while not self.stop_event.is_set():
            if self.decoder_reset_pending:
                with self.decode_lock:
                    self.decoder.session.reset()
                self.decoder_reset_pending = False
                self._decode_batch = []
            if self._decode_batch and self._decode_batch[0]["generation"] != self._generation():
                self.incomplete_quantum_drops += len(self._decode_batch)
                self._decode_batch = []
            packet = self.decode_q.get(0.05)
            if packet is None:
                if self.flush_partial and self._decode_batch:
                    batch = self._decode_batch
                    self._decode_batch = []
                    self.tail_flushes += 1
                    self._mark_busy(1)
                    try:
                        self._flush_decode(batch)
                    except Exception as exc:
                        self.decoder_failures += 1
                        self._remember(exc)
                    finally:
                        self._mark_busy(-1)
                continue
            self._mark_busy(1)
            try:
                if packet["generation"] != self._generation():
                    self._reject_stale()
                    continue
                if self._decode_batch and packet["generation"] != self._decode_batch[0]["generation"]:
                    self._flush_decode(self._decode_batch)
                    self._decode_batch = []
                self._decode_batch.append(packet)
                if len(self._decode_batch) >= self.exchange_frames:
                    batch = self._decode_batch
                    self._decode_batch = []
                    self._flush_decode(batch)
            finally:
                self._mark_busy(-1)
        if self._decode_batch:
            self.incomplete_quantum_drops += len(self._decode_batch)
            self._decode_batch = []

    def _flush_decode(self, batch: list[dict]) -> None:
        if not batch or batch[0]["generation"] != self._generation():
            self.incomplete_quantum_drops += len(batch)
            return
        ready = []
        for packet in batch:
            verdict = validate_output_tokens(packet["codes"])
            if not verdict["ok"]:
                self.invalid_outputs += 1
                continue
            ready.append(packet)
        if not ready:
            return
        self.stage = "decode"
        wait_started = time.perf_counter()
        first_done = None
        last_done = None
        try:
            with self.decode_lock:
                acquired = time.perf_counter()
                waited = (acquired - wait_started) * 1000.0
                self._latency["codec_lock"].append(waited)
                self._latency["decode_lock_wait"].append(waited)
                pieces = self._decode_ready(ready)
                for packet, audio, finished in pieces:
                    if first_done is None:
                        first_done = finished
                    last_done = finished
                    if audio.size == 0:
                        self.empty_decodes += 1
                        continue
                    if int(audio.size) != HOP:
                        self.non_hop_audio += 1
                    item = {
                        "audio": audio,
                        "generation": packet["generation"],
                        "t_capture": packet["t_capture"],
                        "t_framed": packet.get("t_framed"),
                        "t_encoded": packet.get("t_encoded"),
                        "t_inferred": packet.get("t_inferred"),
                        "t_decoded": finished,
                        "frame_index": packet.get("frame_index"),
                    }
                    self._latency["input_to_decoded"].append((finished - packet["t_capture"]) * 1000.0)
                    if not self.play_q.put(item):
                        self.dropped_frames += 1
                released = time.perf_counter()
            held = (released - acquired) * 1000.0
            self._latency["codec_lock_hold"].append(held)
            self._latency["decode_lock_hold"].append(held)
        except Exception as exc:
            self.decoder_failures += 1
            self._remember(exc)
            return
        if first_done is not None and last_done is not None:
            first_capture = ready[0]["t_capture"]
            self._latency["first_output_frame_ms"].append((first_done - first_capture) * 1000.0)
            self._latency["batch_complete_ms"].append((last_done - first_capture) * 1000.0)
            self.last_events["decode_complete"] = last_done

    def _decode_ready(self, ready: list[dict]) -> list[tuple]:
        current = [packet for packet in ready if packet["generation"] == self._generation()]
        for packet in ready:
            if packet["generation"] != self._generation():
                self._reject_stale()
        if not current:
            return []
        if self.batch_decode and len(current) > 1:
            from microduplex.md025_decoder import decode_many

            started = time.perf_counter()
            audio = np.asarray(decode_many(self.decoder, [packet["codes"] for packet in current]), dtype=np.float32).reshape(-1)
            finished = time.perf_counter()
            self._latency["decode"].append((finished - started) * 1000.0)
            pieces = []
            for index, packet in enumerate(current):
                piece = audio[index * HOP : (index + 1) * HOP]
                pieces.append((packet, piece, finished))
            return pieces
        pieces = []
        for packet in current:
            started = time.perf_counter()
            audio = np.asarray(self.decoder.decode_frame(packet["codes"]), dtype=np.float32).reshape(-1)
            finished = time.perf_counter()
            self._latency["decode"].append((finished - started) * 1000.0)
            pieces.append((packet, audio, finished))
        return pieces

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
                    index = packet.get("frame_index")
                    if index is not None:
                        if self._play_generation != packet["generation"]:
                            self._play_generation = packet["generation"]
                            self._last_played_index = None
                        if self._last_played_index is not None:
                            if int(index) == self._last_played_index:
                                self.duplicate_played += 1
                            elif int(index) != self._last_played_index + 1:
                                self.gap_played += 1
                        self._last_played_index = int(index)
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
                self.last_events["playback_ring_enqueue"] = written
                self.last_frame_events = {
                    "input_capture": packet.get("t_capture"),
                    "input_frame_ready": packet.get("t_framed"),
                    "encode_complete": packet.get("t_encoded"),
                    "inference_complete": packet.get("t_inferred"),
                    "decode_complete": packet.get("t_decoded"),
                    "playback_ring_enqueue": written,
                }
                self._latency["speaker"].append((written - write_started) * 1000.0)
                self._latency["input_to_playback_ring_enqueue_ms"].append((written - packet["t_capture"]) * 1000.0)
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
            pending = (
                self.frame_q.depth()
                + self.infer_q.depth()
                + self.decode_q.depth()
                + self.play_q.depth()
                + len(self._encode_batch)
                + len(self._decode_batch)
            )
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
        self.incomplete_quantum_drops = 0
        self.duplicate_played = 0
        self.gap_played = 0
        self.non_hop_audio = 0
        self._last_played_index = None
        self._capture_times.clear()
        self.started_at = time.perf_counter()

    def workers_alive(self) -> list[str]:
        return [thread.name for thread in self.threads if thread.is_alive()]

    def snapshot(self) -> dict:
        device = self.device
        rss = current_rss_bytes()
        if rss is not None:
            self.peak_rss = max(self.peak_rss, rss)
        elapsed = 0.0 if self.started_at is None else time.perf_counter() - self.started_at
        audio_counters = read_device_counters(device, "pipeline_snapshot")
        underruns = next(item["value"] for item in audio_counters["counters"] if item["name"] == "output_underruns")
        callback_delay = None if device is None else summarize(list(getattr(device, "ring_to_callback_ms", [])))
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
            "audio_counters": audio_counters,
            "exchange_frames": self.exchange_frames,
            "schedule": self.schedule,
            "batch_decode": self.batch_decode,
            "experiment_status": self.experiment_status,
            "incomplete_quantum_drops": self.incomplete_quantum_drops,
            "tail_flushes": self.tail_flushes,
            "duplicate_played": self.duplicate_played,
            "missing_frame_gaps": self.gap_played,
            "non_hop_audio": self.non_hop_audio,
            "playback_ring_to_callback": callback_delay,
            "first_output_callback_after_interrupt_ms": None if device is None else getattr(device, "first_callback_after_interrupt_ms", None),
            "acoustic_output_latency_ms": None,
            "acoustic_interruption_tail_ms": None,
            "latency_events": dict(self.last_events),
            "last_frame_events": dict(self.last_frame_events),
            "input_to_playback_ring_enqueue_is_acoustic": False,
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
