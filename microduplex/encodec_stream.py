"""Stateful streaming adapter for the installed EnCodec 24 kHz model.

Official source files are not modified. Convolution context and LSTM state
live on the session. The installed forward is used when no session is active.
"""

from __future__ import annotations

import math
from contextvars import ContextVar

import numpy as np
import torch
from torch import nn

from encodec.modules.conv import SConv1d, SConvTranspose1d, pad1d, unpad1d
from encodec.modules.lstm import SLSTM
from encodec.modules.seanet import SEANetResnetBlock


_SESSION: ContextVar = ContextVar("encodec_stream_session", default=None)


class EncodecStreamSession:
    """One isolated stream. A second session does not read this session's caches."""

    def __init__(self, model):
        prepare(model)
        self.model = model
        self.conv_state: dict = {}
        self.lstm_state: dict = {}
        self.pending = np.zeros(0, dtype=np.float32)
        self.primed = False
        self.hop = int(model.encoder.hop_length)
        self.prime = priming_samples(model)
        self.input_samples = 0
        self.output_samples = 0
        self.first_output_input_samples: int | None = None

    def reset(self) -> None:
        self.conv_state.clear()
        self.lstm_state.clear()
        self.pending = np.zeros(0, dtype=np.float32)
        self.primed = False
        self.input_samples = 0
        self.output_samples = 0
        self.first_output_input_samples = None

    def push(self, samples) -> np.ndarray:
        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            return np.zeros(0, dtype=np.float32)
        self.input_samples += int(waveform.size)
        self.pending = np.concatenate((self.pending, waveform))
        pieces = self._drain()
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(pieces)
        if self.first_output_input_samples is None and audio.size:
            self.first_output_input_samples = self.input_samples
        self.output_samples += int(audio.size)
        return audio

    def flush(self) -> np.ndarray:
        """Emit complete frames still held.

        A trailing fragment shorter than one hop is left pending. Filling it
        with zeros does not match the official tail, so flush does not do that.
        """
        pieces = self._drain()
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(pieces)
        self.output_samples += int(audio.size)
        return audio

    def _drain(self) -> list[np.ndarray]:
        pieces = []
        if not self.primed:
            if self.pending.size < self.prime:
                return pieces
            pieces.append(self._run(self.pending[: self.prime]))
            self.pending = self.pending[self.prime :].copy()
            self.primed = True
        take = (self.pending.size // self.hop) * self.hop
        if take:
            pieces.append(self._run(self.pending[:take]))
            self.pending = self.pending[take:].copy()
        return pieces

    def _run(self, waveform: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.ascontiguousarray(waveform)).view(1, 1, -1)
        token = _SESSION.set(self)
        try:
            with torch.no_grad():
                decoded = self.model.decode(self.model.encode(tensor))
        finally:
            _SESSION.reset(token)
        return decoded[0, 0].detach().cpu().numpy().astype(np.float32, copy=False)


def prepare(model) -> None:
    """Point this model's modules at the session-aware forward."""
    if getattr(model, "_md004b_streaming_ready", False):
        return
    for module in model.modules():
        if isinstance(module, SConv1d):
            module.forward = _sconv_forward.__get__(module, SConv1d)
        elif isinstance(module, SConvTranspose1d):
            module.forward = _stranspose_forward.__get__(module, SConvTranspose1d)
        elif isinstance(module, SLSTM):
            module.forward = _slstm_forward.__get__(module, SLSTM)
    model._md004b_streaming_ready = True


def priming_samples(model) -> int:
    """Samples required before the first frame matches the offline prefix.

    The final encoder convolution is causal, but its reflect pad copies the
    next `padding_total` latent frames into the left context of frame 0.
    """
    hop = int(model.encoder.hop_length)
    final = None
    for module in model.encoder.model:
        if isinstance(module, SConv1d):
            final = module
    if final is None:
        return hop
    convolution = final.conv.conv
    kernel = int(convolution.kernel_size[0])
    stride = int(convolution.stride[0])
    dilation = int(convolution.dilation[0])
    padding_total = (kernel - 1) * dilation - (stride - 1)
    return (padding_total + 1) * hop


def _sconv_forward(self, x):
    session = _SESSION.get()
    if session is None or not self.causal:
        return SConv1d.forward(self, x)
    convolution = self.conv.conv
    kernel = int(convolution.kernel_size[0])
    stride = int(convolution.stride[0])
    dilation = int(convolution.dilation[0])
    padding_total = (kernel - 1) * dilation - (stride - 1)
    key = id(self)
    pending = session.conv_state.get(key)
    if pending is None:
        incoming = pad1d(x, (padding_total, 0), mode=self.pad_mode) if padding_total else x
    else:
        incoming = torch.cat((pending, x), dim=-1)
    output = self.conv(incoming)
    if padding_total:
        session.conv_state[key] = incoming[..., int(output.shape[-1]) * stride :].detach()
    return output


def _stranspose_forward(self, x):
    session = _SESSION.get()
    if session is None or not self.causal:
        return SConvTranspose1d.forward(self, x)
    convolution = self.convtr.convtr
    kernel = int(convolution.kernel_size[0])
    stride = int(convolution.stride[0])
    padding_total = kernel - stride
    trim_right = math.ceil(padding_total * self.trim_right_ratio)
    trim_left = padding_total - trim_right
    past_frames = max(0, math.ceil(kernel / stride) - 1)
    key = id(self)
    past = session.conv_state.get(key)
    if past is None or past.shape[-1] == 0:
        raw = self.convtr(x)
        output = unpad1d(raw, (trim_left, trim_right))
        if past_frames:
            session.conv_state[key] = x[..., -past_frames:].detach()
        return output
    window = torch.cat((past, x), dim=-1)
    raw = self.convtr(window)
    start = int(past.shape[-1]) * stride + trim_left
    output = raw[..., start : start + int(x.shape[-1]) * stride]
    if past_frames:
        session.conv_state[key] = window[..., -past_frames:].detach()
    return output


def _slstm_forward(self, x):
    sequence = x.permute(2, 0, 1)
    session = _SESSION.get()
    if session is None:
        hidden, _state = self.lstm(sequence)
    else:
        state = session.lstm_state.get(id(self))
        hidden, state = self.lstm(sequence, state)
        session.lstm_state[id(self)] = (state[0].detach(), state[1].detach())
    if self.skip:
        hidden = hidden + sequence
    return hidden.permute(1, 2, 0)


def architecture_facts(model) -> dict:
    """Inspect the loaded model. Convolutional field is past-only; the LSTM is not finite."""
    field = 1
    jump = 1
    convolutions = []

    def absorb(module, field, jump):
        if isinstance(module, SConv1d):
            convolution = module.conv.conv
            kernel = int(convolution.kernel_size[0])
            stride = int(convolution.stride[0])
            dilation = int(convolution.dilation[0])
            effective = (kernel - 1) * dilation + 1
            field = field + (effective - 1) * jump
            convolutions.append({
                "kernel": kernel,
                "stride": stride,
                "dilation": dilation,
                "causal": bool(module.causal),
                "pad_mode": module.pad_mode,
            })
            return field, jump * stride
        if isinstance(module, SEANetResnetBlock):
            branch_field, branch_jump = field, jump
            for child in module.block:
                branch_field, branch_jump = absorb(child, branch_field, branch_jump)
            shortcut_field = field
            if isinstance(module.shortcut, SConv1d):
                shortcut_field, _shortcut_jump = absorb(module.shortcut, field, jump)
            return max(branch_field, shortcut_field), jump
        if isinstance(module, nn.Sequential):
            for child in module:
                field, jump = absorb(child, field, jump)
            return field, jump
        return field, jump

    field, _jump = absorb(model.encoder.model, field, jump)
    causal_flags = sorted({item["causal"] for item in convolutions})
    return {
        "convolutional_receptive_field_samples": field,
        "convolutional_receptive_field_ms": field / model.sample_rate * 1000.0,
        "lstm_past_context": "unbounded",
        "future_samples_after_priming": 0,
        "priming_samples": priming_samples(model),
        "priming_ms": priming_samples(model) / model.sample_rate * 1000.0,
        "all_inspected_convolutions_causal": causal_flags == [True],
        "encoder_convolutions": convolutions,
    }
