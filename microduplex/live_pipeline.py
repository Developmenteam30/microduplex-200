"""Offline mic-to-speaker path: frozen EnCodec plus the MD-007 d1 stack.

The baseline GroupedAttention forward is not replaced. Inference uses
step_variant(..., mode="stack"). Audio callbacks never call this module.
"""

from __future__ import annotations

import hashlib
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from microduplex.dialogue_d1 import EXPECTED_PARAMETERS, INIT_SEED, DialogueD1
from microduplex.encodec_stream import _SESSION, EncodecStreamSession, priming_samples
from microduplex.mac_audio import MODEL_RATE, MacAudioDevice, convert_to_model_rate
from microduplex.md007_kernels import cache_frames, initial_cache, step_variant

HOP = 320
FRAME_MS = 1000.0 / 75.0
PRIMING_MS = 2240 / MODEL_RATE * 1000.0
UNSPECIFIED_LANGUAGE = 3
MAX_CONTEXT = 1_200
PLAYBACK_CHUNKS = 8
CHECKPOINT_DIR = Path.home() / ".cache" / "torch" / "hub" / "checkpoints"
FROZEN_ENCODEC_NAME = "encodec_24khz-d7cc33bc.th"
FROZEN_ENCODEC_SHA256 = "d7cc33bcf1aad7f2dad9836f36431530744abeace3ca033005e3290ed4fa47bf"
FROZEN_ENCODEC_BYTES = 93_171_529


@dataclass
class FrameRecord:
    encode_ms: float
    temporal_ms: float
    depth_ms: float
    decode_ms: float
    complete_ms: float
    frame_index: int
    cache_frames: int
    pending_samples: int


@dataclass
class FlushReport:
    emitted_frames: int
    pending_samples: int
    input_samples: int
    accounted: bool


@dataclass
class InterruptReport:
    clear_ms: float
    dropped_samples: int
    cache_frames_after: int
    frame_index_after: int


@dataclass
class PipelineCounters:
    input_samples: int = 0
    companion_samples: int = 0
    frames: int = 0
    dropped_playback_chunks: int = 0
    dropped_playback_samples: int = 0
    interrupts: int = 0
    records: list[FrameRecord] = field(default_factory=list)


class PlaybackBuffer:
    def __init__(self, max_chunks: int = PLAYBACK_CHUNKS):
        self.max_chunks = max_chunks
        self.chunks: deque[np.ndarray] = deque()
        self.dropped_chunks = 0
        self.dropped_samples = 0

    def write(self, audio: np.ndarray) -> None:
        if len(self.chunks) >= self.max_chunks:
            old = self.chunks.popleft()
            self.dropped_chunks += 1
            self.dropped_samples += int(old.size)
        self.chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))

    def clear(self) -> int:
        dropped = int(sum(chunk.size for chunk in self.chunks))
        self.chunks.clear()
        return dropped

    def depth(self) -> int:
        return len(self.chunks)

    def samples(self) -> int:
        return int(sum(chunk.size for chunk in self.chunks))


class StreamingEncoder:
    def __init__(self, model):
        self.model = model
        self.session = EncodecStreamSession(model)

    def push(self, samples: np.ndarray) -> tuple[list[torch.Tensor], float]:
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size:
            self.session.input_samples += int(waveform.size)
            self.session.pending = np.concatenate((self.session.pending, waveform))
        started = time.perf_counter()
        frames: list[torch.Tensor] = []
        if not self.session.primed:
            if self.session.pending.size < self.session.prime:
                return frames, 0.0
            chunk = np.ascontiguousarray(self.session.pending[: self.session.prime])
            self.session.pending = self.session.pending[self.session.prime :].copy()
            self.session.primed = True
            frames.extend(self._encode(chunk))
        take = (self.session.pending.size // self.session.hop) * self.session.hop
        if take:
            chunk = np.ascontiguousarray(self.session.pending[:take])
            self.session.pending = self.session.pending[take:].copy()
            frames.extend(self._encode(chunk))
        return frames, time.perf_counter() - started

    def pending(self) -> int:
        return int(self.session.pending.size)

    def _encode(self, waveform: np.ndarray) -> list[torch.Tensor]:
        tensor = torch.from_numpy(waveform).view(1, 1, -1)
        token = _SESSION.set(self.session)
        try:
            with torch.inference_mode():
                encoded = self.model.encode(tensor)
        finally:
            _SESSION.reset(token)
        codes = encoded[0][0]
        return [codes[:, :, index].to(dtype=torch.long) for index in range(codes.shape[-1])]


class StreamingDecoder:
    def __init__(self, model):
        self.model = model
        self.session = EncodecStreamSession(model)

    def decode_frame(self, codes: torch.Tensor) -> np.ndarray:
        frame = codes.detach().to(dtype=torch.long).view(1, 8, 1)
        token = _SESSION.set(self.session)
        try:
            with torch.inference_mode():
                wave = self.model.decode([(frame, None)])
        finally:
            _SESSION.reset(token)
        return wave[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


class DialogueRuntime:
    """MD-007 stack step. The cache is the optimized slot cache, not a second model."""

    def __init__(self, model: DialogueD1 | None = None):
        self.model = model or DialogueD1()
        if model is None:
            self.model.reset_deterministic(INIT_SEED)
        self.model.eval()
        self.model.set_max_context(MAX_CONTEXT)
        count = sum(param.numel() for param in self.model.parameters())
        if count != EXPECTED_PARAMETERS:
            raise RuntimeError(f"d1 parameter count is {count}")
        self.cache = initial_cache(self.model, "stack", MAX_CONTEXT)
        self.frame_index = 0
        self.previous = torch.zeros(1, 8, dtype=torch.long)
        self.language = torch.tensor([UNSPECIFIED_LANGUAGE], dtype=torch.long)

    def step(self, user_codes: torch.Tensor):
        user = user_codes.detach().to(dtype=torch.long).view(1, 8)
        result, self.cache, _timings = step_variant(
            self.model,
            user,
            self.previous,
            self.language,
            self.cache,
            self.frame_index,
            "stack",
        )
        self.previous = result.codes.detach().to(dtype=torch.long)
        self.frame_index += 1
        return result

    def reset(self) -> None:
        self.cache = initial_cache(self.model, "stack", MAX_CONTEXT)
        self.frame_index = 0
        self.previous = torch.zeros(1, 8, dtype=torch.long)


def frozen_encodec_path() -> Path:
    return CHECKPOINT_DIR / FROZEN_ENCODEC_NAME


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_frozen_encodec_checkpoint() -> Path:
    """Return the frozen EnCodec file after checking its size and SHA-256.

    A missing file raises FileNotFoundError whose message starts with
    ENCODEC_CHECKPOINT_MISSING. This function does not download or create
    a replacement.
    """
    path = frozen_encodec_path()
    if not path.is_file():
        raise FileNotFoundError(
            "ENCODEC_CHECKPOINT_MISSING: "
            f"copy the existing frozen checkpoint to {path}. "
            f"Expected {FROZEN_ENCODEC_BYTES} bytes and SHA-256 {FROZEN_ENCODEC_SHA256}. "
            "Do not download a replacement."
        )
    size = path.stat().st_size
    if size != FROZEN_ENCODEC_BYTES:
        raise RuntimeError(f"ENCODEC_CHECKPOINT_SIZE_MISMATCH: {path} is {size} bytes")
    digest = _sha256_file(path)
    if digest != FROZEN_ENCODEC_SHA256:
        raise RuntimeError(f"ENCODEC_CHECKPOINT_HASH_MISMATCH: {path}")
    return path


def load_frozen_codec():
    from encodec.model import EncodecModel

    require_frozen_encodec_checkpoint()
    model = EncodecModel.encodec_model_24khz(repository=CHECKPOINT_DIR)
    model.set_target_bandwidth(6.0)
    model.eval()
    return model


class MacSpeechPipeline:
    def __init__(self, codec=None, dialogue: DialogueRuntime | None = None):
        self.codec = codec or load_frozen_codec()
        if int(self.codec.sample_rate) != MODEL_RATE or float(self.codec.bandwidth) != 6.0:
            raise RuntimeError("codec is not the frozen 24 kHz 6 kbps model")
        if priming_samples(self.codec) != 2240 or int(self.codec.encoder.hop_length) != HOP:
            raise RuntimeError("codec frame timing changed")
        self.encoder = StreamingEncoder(self.codec)
        self.decoder = StreamingDecoder(self.codec)
        self.dialogue = dialogue or DialogueRuntime()
        self.playback = PlaybackBuffer()
        self.counters = PipelineCounters()
        self.last_result = None
        self.first_input_perf: float | None = None
        self.first_output_perf: float | None = None

    def process_user_audio(self, samples_24k: np.ndarray) -> list[FrameRecord]:
        waveform = np.asarray(samples_24k, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            return []
        if self.first_input_perf is None:
            self.first_input_perf = time.perf_counter()
        self.counters.input_samples += int(waveform.size)
        frames, encode_s = self.encoder.push(waveform)
        return self._emit(frames, encode_s)

    def _emit(self, frames: list[torch.Tensor], encode_s: float) -> list[FrameRecord]:
        if not frames:
            return []
        share_ms = (encode_s * 1000.0) / len(frames)
        records = []
        for frame in frames:
            result = self.dialogue.step(frame)
            self.last_result = result
            started = time.perf_counter()
            audio = self.decoder.decode_frame(result.codes)
            decode_ms = (time.perf_counter() - started) * 1000.0
            self.playback.write(audio)
            if self.first_output_perf is None:
                self.first_output_perf = time.perf_counter()
            self.counters.companion_samples += int(audio.size)
            self.counters.frames += 1
            self.counters.dropped_playback_chunks = self.playback.dropped_chunks
            self.counters.dropped_playback_samples = self.playback.dropped_samples
            temporal_ms = result.temporal_seconds * 1000.0
            depth_ms = result.depth_seconds * 1000.0
            record = FrameRecord(
                encode_ms=share_ms,
                temporal_ms=temporal_ms,
                depth_ms=depth_ms,
                decode_ms=decode_ms,
                complete_ms=share_ms + temporal_ms + depth_ms + decode_ms,
                frame_index=result.frame_index,
                cache_frames=cache_frames(self.dialogue.cache, "stack"),
                pending_samples=self.encoder.pending(),
            )
            self.counters.records.append(record)
            records.append(record)
        return records

    def flush(self) -> FlushReport:
        frames, encode_s = self.encoder.push(np.zeros(0, dtype=np.float32))
        self._emit(frames, encode_s)
        pending = self.encoder.pending()
        accounted = self.counters.input_samples == self.counters.frames * HOP + pending
        return FlushReport(
            emitted_frames=len(frames),
            pending_samples=pending,
            input_samples=self.counters.input_samples,
            accounted=accounted,
        )

    def interrupt(self) -> InterruptReport:
        started = time.perf_counter()
        dropped = self.playback.clear()
        elapsed = (time.perf_counter() - started) * 1000.0
        self.counters.interrupts += 1
        self.counters.dropped_playback_samples += dropped
        return InterruptReport(
            clear_ms=elapsed,
            dropped_samples=dropped,
            cache_frames_after=cache_frames(self.dialogue.cache, "stack"),
            frame_index_after=self.dialogue.frame_index,
        )

    def reset(self) -> None:
        self.encoder = StreamingEncoder(self.codec)
        self.decoder = StreamingDecoder(self.codec)
        self.dialogue.reset()
        self.playback = PlaybackBuffer()
        self.counters = PipelineCounters()
        self.last_result = None
        self.first_input_perf = None
        self.first_output_perf = None

    def exercise_duplex(self) -> dict:
        """Control-path checks. Untrained weights do not demonstrate conversation."""
        self.reset()
        user_noise = (0.05 * np.sin(2 * np.pi * 180 * np.arange(2240 + HOP * 4) / MODEL_RATE)).astype(np.float32)
        speech_while_silent = self.process_user_audio(user_noise)
        companion_was_generated = self.playback.samples() > 0
        both = bool(speech_while_silent) and speech_while_silent[-1].cache_frames > 0
        silence = np.zeros(HOP * 3, dtype=np.float32)
        silent_user = self.process_user_audio(silence)
        before_cache = cache_frames(self.dialogue.cache, "stack")
        before_index = self.dialogue.frame_index
        queued = self.playback.samples()
        first = self.interrupt()
        recovered = self.process_user_audio(user_noise[: HOP * 2 + 100])
        second = self.interrupt()
        third = self.interrupt()
        after = self.process_user_audio(np.zeros(HOP, dtype=np.float32))
        heads = None
        if self.last_result is not None:
            codes = self.last_result.codes
            heads = {
                "companion_codes_shape": list(codes.shape),
                "codebook_steps": int(codes.shape[-1]),
                "codes_in_range": bool(int(codes.min()) >= 0 and int(codes.max()) < 1024),
                "user_activity_shape": list(self.last_result.user_activity.shape),
                "companion_activity_shape": list(self.last_result.companion_activity.shape),
                "turn_mode_shape": list(self.last_result.turn_mode.shape),
            }
        return {
            "user_while_companion_silent_frames": len(speech_while_silent),
            "companion_audio_generated": companion_was_generated,
            "both_code_streams_present_in_step": both,
            "user_silence_frames": len(silent_user),
            "interrupt_dropped_samples": first.dropped_samples,
            "interrupt_clear_ms": first.clear_ms,
            "queued_samples_before_interrupt": queued,
            "cache_frames_before_interrupt": before_cache,
            "cache_frames_after_interrupt": first.cache_frames_after,
            "frame_index_unchanged_by_interrupt": first.frame_index_after == before_index,
            "recovery_frames": len(recovered),
            "repeated_interrupts": 3,
            "later_interrupts_clear_ms": [second.clear_ms, third.clear_ms],
            "frames_after_repeated_interrupts": len(after),
            "pending_after_partial": self.encoder.pending(),
            "heads": heads,
            "semantic_backchannel": False,
            "semantic_turn_taking": False,
            "reason": "The d1 weights are the untrained initializer. Activity and turn heads run, but their values are not conversational behavior.",
        }

    def run_live(self, seconds: float, device: MacAudioDevice | None = None) -> dict:
        owned = device is None
        audio = device or MacAudioDevice()
        if owned:
            audio.start()
        held = np.zeros(0, dtype=np.float32)
        started = time.perf_counter()
        deadline = started + seconds
        stage_marks = []
        tail = FlushReport(0, self.encoder.pending(), self.counters.input_samples, False)
        try:
            while time.perf_counter() < deadline:
                chunk = audio.read(0.05)
                if chunk is None:
                    continue
                model_audio, held = convert_to_model_rate(chunk.samples, audio.device_rate, held)
                mark = time.perf_counter()
                records = self.process_user_audio(model_audio)
                produced = time.perf_counter()
                for record in records:
                    stage_marks.append(
                        {
                            "input_perf": chunk.perf_counter,
                            "input_sample_time": chunk.sample_time,
                            "input_host_time": chunk.host_time,
                            "processed_perf": mark,
                            "companion_ready_perf": produced,
                            "complete_ms": record.complete_ms,
                        }
                    )
                while self.playback.chunks:
                    audio.write(self.playback.chunks.popleft())
            tail = self.flush()
            while self.playback.chunks:
                audio.write(self.playback.chunks.popleft())
            time.sleep(0.05)
        finally:
            if owned:
                audio.close()
        audio.held_input = held
        return {
            "seconds_requested": seconds,
            "wall_seconds": time.perf_counter() - started,
            "device_rate": audio.device_rate,
            "rate_conversion": audio.rate_conversion,
            "input_callbacks": audio.input_callbacks,
            "output_callbacks": audio.output_callbacks,
            "dropped_input_chunks": audio.dropped_input_chunks,
            "dropped_output_chunks": audio.dropped_output_chunks,
            "duplicated_input_chunks": audio.duplicated_input_chunks,
            "device_input_gaps": audio.device_input_gaps,
            "output_underruns": audio.output_underruns,
            "input_queue_depth": audio.input_depth(),
            "output_queue_depth": audio.output_depth(),
            "held_device_samples": int(held.size),
            "pending_samples": tail.pending_samples,
            "pending_accounted": tail.accounted,
            "frames": self.counters.frames,
            "stage_marks": stage_marks[-8:],
            "stage_mark_count": len(stage_marks),
        }
