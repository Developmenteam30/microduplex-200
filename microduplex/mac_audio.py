"""Default-device capture and playback through AudioToolbox.

Callbacks only copy samples into bounded queues. They do not run the codec
or the dialogue model. A 24 kHz queue is requested first so the pipeline does
not resample. If the device rejects that rate, one 2:1 conversion is used
because the built-in hardware is 48 kHz.
"""

from __future__ import annotations

import ctypes
import queue
import threading
import time
from collections import deque
from ctypes import (
    POINTER,
    c_double,
    c_int16,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
)
from dataclasses import dataclass

import numpy as np

from microduplex.md022_ring import SampleRing

MODEL_RATE = 24_000
EXPERIMENT_BUFFER_MS = (5.0, 10.0, 20.0, 40.0, 80.0)
HOP = 320
_DEVICES: dict[int, "MacAudioDevice"] = {}


class AudioHardwareError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class AudioStreamBasicDescription(ctypes.Structure):
    _fields_ = [
        ("mSampleRate", c_double),
        ("mFormatID", c_uint32),
        ("mFormatFlags", c_uint32),
        ("mBytesPerPacket", c_uint32),
        ("mFramesPerPacket", c_uint32),
        ("mBytesPerFrame", c_uint32),
        ("mChannelsPerFrame", c_uint32),
        ("mBitsPerChannel", c_uint32),
        ("mReserved", c_uint32),
    ]


class SMPTETime(ctypes.Structure):
    _fields_ = [
        ("mSubframes", c_int16),
        ("mSubframeDivisor", c_int16),
        ("mCounter", c_uint32),
        ("mType", c_uint32),
        ("mFlags", c_uint32),
        ("mHours", c_int16),
        ("mMinutes", c_int16),
        ("mSeconds", c_int16),
        ("mFrames", c_int16),
    ]


class AudioTimeStamp(ctypes.Structure):
    _fields_ = [
        ("mSampleTime", c_double),
        ("mHostTime", c_uint64),
        ("mRateScalar", c_double),
        ("mWordClockTime", c_uint64),
        ("mSMPTETime", SMPTETime),
        ("mFlags", c_uint32),
        ("mReserved", c_uint32),
    ]


class AudioQueueBuffer(ctypes.Structure):
    _fields_ = [
        ("mAudioDataBytesCapacity", c_uint32),
        ("mAudioData", c_void_p),
        ("mAudioDataByteSize", c_uint32),
        ("mUserData", c_void_p),
        ("mPacketDescriptionCapacity", c_uint32),
        ("mPacketDescriptions", c_void_p),
        ("mPacketDescriptionCount", c_uint32),
    ]


def _status_text(status: int) -> str:
    code = ctypes.c_int32(status).value
    if code == 0:
        return "ok"
    chars = [(code >> shift) & 0xFF for shift in (24, 16, 8, 0)]
    if all(32 <= item < 127 for item in chars):
        return f"{code} '{''.join(chr(item) for item in chars)}'"
    return str(code)


def _load_toolbox():
    if ctypes.sizeof(AudioStreamBasicDescription) != 40:
        raise AudioHardwareError("AudioStreamBasicDescription size is not 40")
    if ctypes.sizeof(AudioTimeStamp) != 64:
        raise AudioHardwareError("AudioTimeStamp size is not 64")
    if ctypes.sizeof(AudioQueueBuffer) != 56:
        raise AudioHardwareError("AudioQueueBuffer size is not 56")
    library = ctypes.CDLL("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox")
    library.AudioQueueNewInput.argtypes = [
        POINTER(AudioStreamBasicDescription),
        c_void_p,
        c_void_p,
        c_void_p,
        c_void_p,
        c_uint32,
        POINTER(c_void_p),
    ]
    library.AudioQueueNewInput.restype = c_int32
    library.AudioQueueNewOutput.argtypes = library.AudioQueueNewInput.argtypes
    library.AudioQueueNewOutput.restype = c_int32
    library.AudioQueueDispose.argtypes = [c_void_p, c_uint32]
    library.AudioQueueDispose.restype = c_int32
    library.AudioQueueAllocateBuffer.argtypes = [c_void_p, c_uint32, POINTER(c_void_p)]
    library.AudioQueueAllocateBuffer.restype = c_int32
    library.AudioQueueEnqueueBuffer.argtypes = [c_void_p, c_void_p, c_uint32, c_void_p]
    library.AudioQueueEnqueueBuffer.restype = c_int32
    library.AudioQueueStart.argtypes = [c_void_p, c_void_p]
    library.AudioQueueStart.restype = c_int32
    library.AudioQueueStop.argtypes = [c_void_p, c_uint32]
    library.AudioQueueStop.restype = c_int32
    return library


_INPUT_CALLBACK = ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p, POINTER(AudioTimeStamp), c_uint32, c_void_p)
_OUTPUT_CALLBACK = ctypes.CFUNCTYPE(None, c_void_p, c_void_p, c_void_p)


def _on_input(user, queue, buffer, start_time, _packets, _descriptions):
    device = _DEVICES.get(int(user) if user else 0)
    if device is None:
        return
    device._on_input(queue, buffer, start_time)


def _on_output(user, queue, buffer):
    device = _DEVICES.get(int(user) if user else 0)
    if device is None:
        return
    device._on_output(queue, buffer)


_INPUT_REF = _INPUT_CALLBACK(_on_input)
_OUTPUT_REF = _OUTPUT_CALLBACK(_on_output)


@dataclass
class CapturedChunk:
    samples: np.ndarray
    sample_time: float | None
    host_time: int | None
    perf_counter: float
    sequence: int


def convert_to_model_rate(samples: np.ndarray, device_rate: int, held: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return 24 kHz audio and any odd sample still waiting for its pair."""
    incoming = np.concatenate((held, np.asarray(samples, dtype=np.float32).reshape(-1)))
    if device_rate == MODEL_RATE:
        return incoming, np.zeros(0, dtype=np.float32)
    if device_rate != MODEL_RATE * 2:
        raise AudioHardwareError(f"unsupported device rate {device_rate}")
    even = incoming.size - (incoming.size % 2)
    if even == 0:
        return np.zeros(0, dtype=np.float32), incoming
    paired = incoming[:even].reshape(-1, 2).mean(axis=1).astype(np.float32, copy=False)
    return paired, incoming[even:]


def account_consumed(pending: deque, samples: int, now: float, delays: list[float]) -> None:
    """Pair pulled samples with earlier ring enqueues. No delay is invented if the queue is empty."""
    remaining = int(samples)
    while remaining > 0 and pending:
        count, enqueued = pending[0]
        take = min(int(count), remaining)
        delays.append((now - float(enqueued)) * 1000.0)
        remaining -= take
        if take == int(count):
            pending.popleft()
        else:
            pending[0] = (int(count) - take, enqueued)


def convert_to_device_rate(samples: np.ndarray, device_rate: int) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if device_rate == MODEL_RATE:
        return audio
    if device_rate != MODEL_RATE * 2:
        raise AudioHardwareError(f"unsupported device rate {device_rate}")
    return np.repeat(audio, 2)


class MacAudioDevice:
    """One input queue and one output queue on the default devices."""

    def __init__(self, max_input_chunks: int = 8, output_buffer_ms: float = 13.333):
        self.max_input_chunks = max_input_chunks
        self.output_buffer_ms = float(output_buffer_ms)
        self.inputs: queue.Queue[CapturedChunk] = queue.Queue(maxsize=max_input_chunks)
        self._ring = SampleRing(MODEL_RATE * 4)
        self.device_rate = MODEL_RATE
        self.rate_conversion = "none"
        self.started = False
        self.input_callbacks = 0
        self.output_callbacks = 0
        self.dropped_input_chunks = 0
        self.dropped_output_chunks = 0
        self.output_underruns = 0
        self.input_overruns = 0
        self.duplicated_input_chunks = 0
        self.device_input_gaps = 0
        self.input_sequences = 0
        self.last_sample_time: float | None = None
        self.held_input = np.zeros(0, dtype=np.float32)
        self.playback_armed = False
        self._silence = False
        self._library = None
        self._input_queue = c_void_p()
        self._output_queue = c_void_p()
        self._output_buffers: list[c_void_p] = []
        self._id = id(self)
        self._errors: list[str] = []
        self._tone = np.zeros(0, dtype=np.float32)
        self._tone_pos = 0
        self._tone_stop = threading.Event()
        self._tone_thread: threading.Thread | None = None
        self._scratch = np.zeros(MODEL_RATE // 5, dtype=np.float32)
        self._last_output_cb: float | None = None
        self.output_gap_ms: list[float] = []
        self.output_callback_ms: list[float] = []
        self.input_callback_ms: list[float] = []
        self.max_output_gap_ms = 0.0
        self.late_output_callbacks = 0
        self.last_interrupt: dict = {}
        self._hop = HOP
        self._output_frames = HOP
        self._enqueue_lock = threading.Lock()
        self._pending_enqueues: deque = deque()
        self.ring_to_callback_ms: list[float] = []
        self.ring_pairing_breaks = 0
        self.interrupt_mark_perf: float | None = None
        self.first_callback_after_interrupt_ms: float | None = None
        self.acoustic_output_ms = None
        self.acoustic_tail_ms = None

    def start(self) -> None:
        if self.started:
            return
        library = _load_toolbox()
        self._library = library
        last_error = None
        for rate in (MODEL_RATE, MODEL_RATE * 2):
            status = self._open(library, rate)
            if status == 0:
                self.device_rate = rate
                self.rate_conversion = "none" if rate == MODEL_RATE else "one_2_to_1"
                break
            last_error = status
            self._dispose()
        else:
            raise AudioHardwareError(f"AudioQueue open failed: {_status_text(last_error or -1)}", last_error)
        _DEVICES[self._id] = self
        self._prime_output()
        input_status = library.AudioQueueStart(self._input_queue, None)
        output_status = library.AudioQueueStart(self._output_queue, None)
        if input_status != 0 or output_status != 0:
            self.close()
            failed = input_status or output_status
            raise AudioHardwareError(
                f"AudioQueue start failed input={_status_text(input_status)} output={_status_text(output_status)}",
                failed,
            )
        self.started = True

    def close(self) -> None:
        self.stop_continuous_tone()
        library = self._library
        if library is not None:
            if self._input_queue:
                library.AudioQueueStop(self._input_queue, 1)
            if self._output_queue:
                library.AudioQueueStop(self._output_queue, 1)
            time.sleep(0.05)
            self._dispose()
        self.started = False
        self._output_buffers = []
        _DEVICES.pop(self._id, None)
        self._library = None

    def read(self, timeout: float) -> CapturedChunk | None:
        try:
            return self.inputs.get(timeout=timeout)
        except queue.Empty:
            return None

    def write(self, samples_24k: np.ndarray) -> bool:
        audio = convert_to_device_rate(samples_24k, self.device_rate)
        if audio.size == 0:
            return True
        self.playback_armed = True
        accepted, discarded = self._ring.push_drop_oldest(audio)
        enqueued = time.perf_counter()
        with self._enqueue_lock:
            if discarded:
                self._pending_enqueues.clear()
                self.ring_pairing_breaks += 1
            elif accepted:
                self._pending_enqueues.append((int(accepted), enqueued))
        if discarded:
            self.dropped_output_chunks += 1
            return False
        return True

    def drop_output(self) -> int:
        """Discard audio still in the application ring.

        Samples already copied into an AudioQueue buffer keep playing until
        interrupt_output stops that queue.
        """
        self.stop_continuous_tone()
        self.playback_armed = False
        with self._enqueue_lock:
            self._pending_enqueues.clear()
        return self._ring.clear()

    def input_depth(self) -> int:
        return self.inputs.qsize()

    def output_depth(self) -> int:
        hop = self._hop if self._hop else HOP
        return self._ring.size() // hop

    def _open(self, library, rate: int) -> int:
        description = self._description(rate)
        input_status = library.AudioQueueNewInput(
            ctypes.byref(description),
            ctypes.cast(_INPUT_REF, c_void_p),
            c_void_p(self._id),
            None,
            None,
            0,
            ctypes.byref(self._input_queue),
        )
        if input_status != 0:
            return input_status
        output_status = library.AudioQueueNewOutput(
            ctypes.byref(description),
            ctypes.cast(_OUTPUT_REF, c_void_p),
            c_void_p(self._id),
            None,
            None,
            0,
            ctypes.byref(self._output_queue),
        )
        if output_status != 0:
            return output_status
        self._hop = HOP if rate == MODEL_RATE else HOP * 2
        self._output_frames = max(1, int(round(rate * self.output_buffer_ms / 1000.0)))
        input_bytes = self._hop * 4
        output_bytes = self._output_frames * 4
        if self._scratch.size < self._output_frames:
            self._scratch = np.zeros(self._output_frames, dtype=np.float32)
        for _ in range(3):
            buffer = c_void_p()
            status = library.AudioQueueAllocateBuffer(self._input_queue, input_bytes, ctypes.byref(buffer))
            if status != 0:
                return status
            status = library.AudioQueueEnqueueBuffer(self._input_queue, buffer, 0, None)
            if status != 0:
                return status
        self._buffer_bytes = input_bytes
        self._output_bytes = output_bytes
        return 0

    def _prime_output(self) -> None:
        library = self._library
        self._output_buffers = []
        for _ in range(3):
            buffer = c_void_p()
            status = library.AudioQueueAllocateBuffer(self._output_queue, self._output_bytes, ctypes.byref(buffer))
            if status != 0:
                self._errors.append(_status_text(status))
                return
            kept = c_void_p(buffer.value)
            self._output_buffers.append(kept)
            self._enqueue_silence(kept)

    def _dispose(self) -> None:
        library = self._library
        if library is None:
            return
        if self._input_queue:
            library.AudioQueueDispose(self._input_queue, 1)
            self._input_queue = c_void_p()
        if self._output_queue:
            library.AudioQueueDispose(self._output_queue, 1)
            self._output_queue = c_void_p()

    def _description(self, rate: int) -> AudioStreamBasicDescription:
        description = AudioStreamBasicDescription()
        description.mSampleRate = float(rate)
        description.mFormatID = 1819304813
        description.mFormatFlags = 1 | 8
        description.mBytesPerPacket = 4
        description.mFramesPerPacket = 1
        description.mBytesPerFrame = 4
        description.mChannelsPerFrame = 1
        description.mBitsPerChannel = 32
        description.mReserved = 0
        return description

    def _on_input(self, queue_ref, buffer, start_time) -> None:
        started = time.perf_counter()
        view = ctypes.cast(buffer, POINTER(AudioQueueBuffer)).contents
        size = int(view.mAudioDataByteSize)
        if size:
            raw = ctypes.string_at(view.mAudioData, size)
            samples = np.frombuffer(raw, dtype=np.float32).copy()
            sample_time = None
            host_time = None
            if start_time and int(start_time.contents.mFlags) & 1:
                sample_time = float(start_time.contents.mSampleTime)
            if start_time and int(start_time.contents.mFlags) & 2:
                host_time = int(start_time.contents.mHostTime)
            self._note_input_time(sample_time, samples.size)
            chunk = CapturedChunk(samples, sample_time, host_time, time.perf_counter(), self.input_sequences)
            self.input_sequences += 1
            self.input_callbacks += 1
            try:
                self.inputs.put_nowait(chunk)
            except queue.Full:
                try:
                    self.inputs.get_nowait()
                except queue.Empty:
                    pass
                self.dropped_input_chunks += 1
                try:
                    self.inputs.put_nowait(chunk)
                except queue.Full:
                    self.dropped_input_chunks += 1
                self.input_overruns += 1
        view.mAudioDataByteSize = view.mAudioDataBytesCapacity
        if self._library is not None and queue_ref:
            self._library.AudioQueueEnqueueBuffer(queue_ref, buffer, 0, None)
        self._remember(self.input_callback_ms, (time.perf_counter() - started) * 1000.0)

    def _note_input_time(self, sample_time: float | None, frames: int) -> None:
        if sample_time is None:
            return
        if self.last_sample_time is not None:
            gap = sample_time - self.last_sample_time
            if gap < -1:
                self.duplicated_input_chunks += 1
            elif gap > 1:
                self.device_input_gaps += 1
        self.last_sample_time = sample_time + frames

    def _on_output(self, queue_ref, buffer) -> None:
        started = time.perf_counter()
        if self._last_output_cb is not None:
            gap_ms = (started - self._last_output_cb) * 1000.0
            self._remember(self.output_gap_ms, gap_ms)
            if gap_ms > self.max_output_gap_ms:
                self.max_output_gap_ms = gap_ms
            if gap_ms > self.output_buffer_ms * 3.0:
                self.late_output_callbacks += 1
        self._last_output_cb = started
        view = ctypes.cast(buffer, POINTER(AudioQueueBuffer)).contents
        capacity = int(view.mAudioDataBytesCapacity)
        frames = capacity // 4
        self.output_callbacks += 1
        if self.interrupt_mark_perf is not None and self.first_callback_after_interrupt_ms is None:
            delay_ms = (started - self.interrupt_mark_perf) * 1000.0
            self.first_callback_after_interrupt_ms = delay_ms
            self.last_interrupt["first_output_callback_after_interrupt_ms"] = delay_ms
            self.last_interrupt["first_output_callback_is_acoustic"] = False
            self.interrupt_mark_perf = None
        if self._silence or not self.playback_armed:
            ctypes.memset(view.mAudioData, 0, capacity)
        else:
            got = self._ring.pull(self._scratch[:frames])
            if got < frames:
                self.output_underruns += 1
            if got:
                with self._enqueue_lock:
                    account_consumed(self._pending_enqueues, got, time.perf_counter(), self.ring_to_callback_ms)
            ctypes.memmove(view.mAudioData, self._scratch.ctypes.data, capacity)
        view.mAudioDataByteSize = capacity
        if self._library is not None and queue_ref:
            self._library.AudioQueueEnqueueBuffer(queue_ref, buffer, 0, None)
        self._remember(self.output_callback_ms, (time.perf_counter() - started) * 1000.0)

    def _remember(self, store: list[float], value: float) -> None:
        if len(store) < 400_000:
            store.append(value)

    def _enqueue_silence(self, buffer: c_void_p) -> None:
        view = ctypes.cast(buffer, POINTER(AudioQueueBuffer)).contents
        ctypes.memset(view.mAudioData, 0, view.mAudioDataBytesCapacity)
        view.mAudioDataByteSize = view.mAudioDataBytesCapacity
        self._library.AudioQueueEnqueueBuffer(self._output_queue, buffer, 0, None)

    def set_output_buffer_ms(self, milliseconds: float) -> None:
        if self.started:
            raise AudioHardwareError("stop the device before changing the buffer")
        chosen = float(milliseconds)
        allowed = (*EXPERIMENT_BUFFER_MS, 13.333)
        if not any(abs(chosen - item) < 0.001 for item in allowed):
            raise AudioHardwareError("buffer must be 5, 10, 20, 40, or 80 ms")
        self.output_buffer_ms = chosen

    def start_continuous_tone(self, frequency: float = 440.0, amplitude: float = 0.05) -> None:
        """Keep a bounded ring filled from a thread that is not the microphone pump."""
        self.stop_continuous_tone()
        frames = max(self._hop * 4, int(self.device_rate))
        frames -= frames % self._hop
        times = np.arange(frames, dtype=np.float32) / float(self.device_rate)
        self._tone = (amplitude * np.sin(2.0 * np.pi * frequency * times)).astype(np.float32)
        self._tone_pos = 0
        for _ in range(8):
            pos = self._tone_pos
            self._ring.push_drop_oldest(self._tone[pos : pos + self._hop])
            self._tone_pos = pos + self._hop
            if self._tone_pos >= self._tone.size:
                self._tone_pos = 0
        self._silence = False
        self.playback_armed = True
        self._tone_stop = threading.Event()
        self._tone_thread = threading.Thread(target=self._run_tone, name="md022-tone", daemon=True)
        self._tone_thread.start()

    def _run_tone(self) -> None:
        hop = self._hop
        target = max(hop * 4, self._output_frames * 2, int(self.device_rate * 0.10))
        target = min(target, self._ring.capacity - hop)
        tone = self._tone
        while not self._tone_stop.is_set():
            if self._ring.size() >= target:
                self._tone_stop.wait(0.002)
                continue
            pos = self._tone_pos
            piece = tone[pos : pos + hop]
            self._tone_pos = pos + hop
            if self._tone_pos >= tone.size:
                self._tone_pos = 0
            self._ring.push_drop_oldest(piece)

    def stop_continuous_tone(self) -> None:
        self._tone_stop.set()
        thread = self._tone_thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=0.5)
        self._tone_thread = None

    def interrupt_output(self) -> dict:
        """Stop the application ring and the buffers already inside AudioQueue."""
        detected = time.perf_counter()
        self.interrupt_mark_perf = detected
        self.first_callback_after_interrupt_ms = None
        self._silence = True
        self.stop_continuous_tone()
        self.playback_armed = False
        with self._enqueue_lock:
            self._pending_enqueues.clear()
        queued = self._ring.clear()
        application_done = time.perf_counter()
        hardware_ok = False
        hardware_status = None
        stop_ms = None
        restart_ms = None
        if self.started and self._library is not None and self._output_queue:
            stop_started = time.perf_counter()
            hardware_status = int(self._library.AudioQueueStop(self._output_queue, 1))
            stop_ms = (time.perf_counter() - stop_started) * 1000.0
            for buffer in self._output_buffers:
                self._enqueue_silence(buffer)
            restart_started = time.perf_counter()
            hardware_status = int(self._library.AudioQueueStart(self._output_queue, None))
            restart_ms = (time.perf_counter() - restart_started) * 1000.0
            hardware_ok = hardware_status == 0
        finished = time.perf_counter()
        self._silence = False
        self.last_interrupt = {
            "queued_frames": queued,
            "application_ms": (application_done - detected) * 1000.0,
            "hardware_ms": (finished - application_done) * 1000.0,
            "stop_call_ms": stop_ms,
            "restart_call_ms": restart_ms,
            "hardware_restarted": hardware_ok,
            "hardware_status": hardware_status,
            "acoustic_ms": None,
            "audible_tail_ms": None,
            "first_output_callback_after_interrupt_ms": None,
            "first_output_callback_is_acoustic": False,
        }
        return self.last_interrupt

    def reset_counters(self) -> None:
        self.input_callbacks = 0
        self.output_callbacks = 0
        self.dropped_input_chunks = 0
        self.dropped_output_chunks = 0
        self.output_underruns = 0
        self.input_overruns = 0
        self.late_output_callbacks = 0
        self.max_output_gap_ms = 0.0
        self.output_gap_ms = []
        self.output_callback_ms = []
        self.input_callback_ms = []
        self._last_output_cb = None
        with self._enqueue_lock:
            self._pending_enqueues.clear()
        self.ring_to_callback_ms = []
        self.ring_pairing_breaks = 0
        self.interrupt_mark_perf = None
        self.first_callback_after_interrupt_ms = None


def probe_devices(seconds: float = 1.0) -> dict:
    """Open the default devices, capture, and play a short tone."""
    device = MacAudioDevice()
    tone_n = int(MODEL_RATE * min(seconds, 0.6))
    times = np.arange(tone_n, dtype=np.float32) / MODEL_RATE
    tone = (0.05 * np.sin(2.0 * np.pi * 440.0 * times)).astype(np.float32)
    try:
        device.start()
        quiet_until = time.perf_counter() + min(0.3, seconds / 3.0)
        quiet = []
        while time.perf_counter() < quiet_until:
            chunk = device.read(0.05)
            if chunk is not None:
                quiet.append(chunk.samples)
        device.write(tone)
        play_until = time.perf_counter() + min(0.8, seconds)
        heard = []
        while time.perf_counter() < play_until:
            chunk = device.read(0.05)
            if chunk is not None:
                heard.append(chunk.samples)
        time.sleep(0.2)
    except AudioHardwareError as exc:
        device.close()
        return {
            "opened": False,
            "error": str(exc),
            "status": exc.status,
            "input_callbacks": device.input_callbacks,
            "output_callbacks": device.output_callbacks,
        }
    finally:
        device.close()
    quiet_audio = np.concatenate(quiet) if quiet else np.zeros(0, dtype=np.float32)
    heard_audio = np.concatenate(heard) if heard else np.zeros(0, dtype=np.float32)
    return {
        "opened": True,
        "device_rate": device.device_rate,
        "rate_conversion": device.rate_conversion,
        "input_callbacks": device.input_callbacks,
        "output_callbacks": device.output_callbacks,
        "dropped_input_chunks": device.dropped_input_chunks,
        "duplicated_input_chunks": device.duplicated_input_chunks,
        "device_input_gaps": device.device_input_gaps,
        "output_underruns": device.output_underruns,
        "quiet_samples": int(quiet_audio.size),
        "heard_samples": int(heard_audio.size),
        "quiet_rms": float(np.sqrt(np.mean(np.square(quiet_audio)))) if quiet_audio.size else 0.0,
        "heard_rms": float(np.sqrt(np.mean(np.square(heard_audio)))) if heard_audio.size else 0.0,
        "quiet_peak": float(np.max(np.abs(quiet_audio))) if quiet_audio.size else 0.0,
        "heard_peak": float(np.max(np.abs(heard_audio))) if heard_audio.size else 0.0,
        "non_silent_input": bool(heard_audio.size and np.max(np.abs(heard_audio)) > 1e-6)
        or bool(quiet_audio.size and np.max(np.abs(quiet_audio)) > 1e-6),
        "output_callbacks_ran": device.output_callbacks > 0,
    }
