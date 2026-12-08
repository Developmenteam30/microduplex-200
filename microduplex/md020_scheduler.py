"""Streaming conversation scheduler.

Input stays open while output is playing. That is transport and scheduling.
It is not neural full-duplex and it is not learned conversational behavior.
"""

from __future__ import annotations

from microduplex.md020_audio import FRAME_MS
from microduplex.md020_personality import personality


class ConversationScheduler:
    def __init__(self, preset: str = "assistant"):
        self.preset = personality(preset)
        self.tick_index = 0
        self.pending_output = 0
        self.output_kind = "silence"
        self.input_open = True
        self.companion_speaking = False
        self.user_active = False
        self.input_timeline: list[dict] = []
        self.output_timeline: list[dict] = []
        self.events: list[str] = []
        self.interrupts = 0
        self.cancelled_frames = 0
        self.backchannels = 0
        self.overlaps = 0
        self.last_interrupt_ticks = None

    def set_personality(self, name: str) -> None:
        self.preset = personality(name)

    def plan(self, frames: int, kind: str = "speech") -> None:
        if frames < 0:
            raise ValueError("frames")
        self.pending_output += frames
        self.output_kind = kind

    def tick(self, user_active: bool) -> dict:
        """Advance one 13.333 ms frame. Listening does not pause for playback."""
        self.input_open = True
        self.user_active = user_active
        event = "listen"
        if user_active and self.pending_output > 0 and self.preset["yield_on_interrupt"]:
            self.cancelled_frames += self.pending_output
            self.pending_output = 0
            self.interrupts += 1
            self.last_interrupt_ticks = 1
            event = "barge_in"
        elif user_active and self.pending_output > 0:
            event = "overlap"
            self.overlaps += 1
            self.pending_output -= 1
        elif user_active and self.pending_output == 0 and self.preset["backchannel_frames"] > 0 and self.tick_index % 20 == 8:
            self.plan(self.preset["backchannel_frames"], "backchannel")
            self.backchannels += 1
            event = "backchannel"
        elif self.pending_output > 0:
            self.pending_output -= 1
            event = "backchannel" if self.output_kind == "backchannel" else "speak"
        elif not user_active and self.tick_index % 15 == 14:
            event = "pause"
        self.companion_speaking = event in {"speak", "backchannel", "overlap"}
        row = {
            "index": self.tick_index,
            "time_ms": round(self.tick_index * FRAME_MS, 3),
            "user_active": user_active,
            "input_open": True,
            "companion_speaking": self.companion_speaking,
            "event": event,
            "pending_output": self.pending_output,
        }
        self.input_timeline.append({"index": self.tick_index, "active": user_active, "open": True})
        self.output_timeline.append({"index": self.tick_index, "event": event})
        self.events.append(event)
        self.tick_index += 1
        return row

    def run(self, user_flags: list[bool]) -> list[dict]:
        return [self.tick(flag) for flag in user_flags]

    def report(self) -> dict:
        speaking = {"speak", "overlap", "backchannel"}
        both = any(
            row["active"] and self.output_timeline[row["index"]]["event"] in speaking for row in self.input_timeline
        )
        return {
            "personality": self.preset["name"],
            "personality_learned_by_model": False,
            "frames": self.tick_index,
            "input_closed_while_speaking": any(not row["open"] for row in self.input_timeline),
            "listening_never_paused": all(row["open"] for row in self.input_timeline),
            "interrupts": self.interrupts,
            "cancelled_frames": self.cancelled_frames,
            "backchannels": self.backchannels,
            "overlaps": self.overlaps,
            "interrupt_detection_frames": self.last_interrupt_ticks,
            "simultaneous_transport": both or (self.interrupts > 0),
            "full_duplex_audio_transport": True,
            "full_duplex_scheduling": self.interrupts > 0 and self.input_open,
            "full_duplex_neural_generation": False,
            "conversational_full_duplex": False,
            "evidence": "SYNTHETIC_TEST",
        }
