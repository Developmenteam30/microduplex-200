"""Local experimental page. It does not show a production-ready mark."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from microduplex.mac_audio import AudioHardwareError
from microduplex.md020_session import PrototypeSession


def page(status: dict) -> str:
    personalities = "".join(
        f"<button data-personality=\"{name}\">{name}</button>" for name in status["personalities"]
    )
    neural = status.get("neural") or {}
    latency = neural.get("latency") or {}
    infer = (latency.get("inference") or {}).get("p50_ms")
    decode = (latency.get("decode") or {}).get("p50_ms")
    encode = (latency.get("encode") or {}).get("p50_ms")
    ring = (latency.get("input_to_playback_ring_enqueue_ms") or {}).get("p50_ms")
    lock = (latency.get("codec_lock") or {}).get("p50_ms")
    callback = (neural.get("playback_ring_to_callback") or {}).get("p50_ms")
    interrupt = (neural.get("last_interrupt") or {}).get("hardware_ms")
    depths = neural.get("queue_depths") or {}
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MicroDuplex-200 experiment</title>
<style>
body {{ font-family: sans-serif; margin: 2rem; max-width: 42rem; }}
.banner {{ background: #fff3cd; padding: 0.8rem 1rem; }}
button, select {{ margin: 0.2rem; }}
</style>
</head>
<body>
<p class="banner">Experimental session. Candidate C is untrained. This is not natural speech and not a production system.</p>
<h1>MicroDuplex-200</h1>
<p>Model {status["model"]} · trained {str(status["trained"]).lower()} · codec {status["codec"]} · {status["frame_rate_hz"]} frames/s</p>
<p>Checkpoint configuration {status["configuration_sha256"]}</p>
<p>Personality <strong id="personality">{status["personality"]}</strong></p>
<p>{personalities}</p>
<label>Language <select id="language">
<option>hindi</option><option>english</option><option>hinglish</option><option>auto</option>
</select></label>
<p>Microphone <strong id="mic">{status["live_microphone"]}</strong>. Playback {str(status["playback"]).lower()}.</p>
<p>
<button id="mic-start">Start microphone</button>
<button id="mic-stop">Stop microphone</button>
<button id="play-start">Start playback</button>
<button id="play-stop">Stop playback</button>
<button id="barge">Barge-in test</button>
</p>
<p>Drops {status["input_drops"]}. Overruns {status["audio"]["input_overruns"]}. Underruns {status["output_underruns"]}. Interruptions {status["interrupts"]}.</p>
<p>Device default. Rate {status["audio"]["sample_rate"]}. Buffer {status["audio"]["output_buffer_ms"]} ms.
Input depth {status["audio"]["input_depth"]}. Output depth {status["audio"]["output_depth"]}.
Callback gap max {status["audio"]["max_output_gap_ms"]} ms.</p>
<p>
<label>Buffer ms <select id="buffer">
<option>5</option><option>10</option><option>20</option><option>40</option><option>80</option>
</select></label>
<button id="diag-start">Start diagnostic test</button>
<button id="diag-stop">Stop diagnostic test</button>
<button id="reset">Reset counters</button>
<a href="/api/export">Export JSON</a>
</p>
<p>Application cancellation and acoustic stop are separate measurements. Acoustic latency stays empty until a local loopback test records it.</p>
<p>Context limit {status["context_length"]}. Package {status["package_bytes"]} bytes.</p>
<button id="synthetic">Run synthetic exchange</button>
<h2>Neural streaming</h2>
<p class="banner">UNTRAINED EXPERIMENTAL MODEL — NOT A CONVERSATIONAL AI</p>
<p>Candidate C is untrained. Any audio from these controls is experimental model output. It is not conversational speech and it is not Hindi, English, or Hinglish competence. Ring-enqueue time is not acoustic latency.</p>
<p>Loaded <strong id="n-loaded">{str(neural.get("loaded", False)).lower()}</strong>.
Trained <strong id="n-trained">{str(neural.get("trained", False)).lower()}</strong>.
Context <span id="n-context">{neural.get("context", status["context_length"])}</span>.
Stage <span id="n-stage">{neural.get("stage", "idle")}</span>.</p>
<p>Input frames <span id="n-frames">{neural.get("input_frames", 0)}</span>.
Tokens <span id="n-tokens">{neural.get("tokens", 0)}</span>.
Inference p50 ms <span id="n-infer">{infer}</span>.
Decode p50 ms <span id="n-decode">{decode}</span>.</p>
<p>Queues <span id="n-queues">{depths}</span>. Drops <span id="n-drops">{neural.get("dropped_frames", 0)}</span>. Deadline misses <span id="n-misses">{neural.get("deadline_misses", 0)}</span>.
Cancelled <span id="n-cancel">{neural.get("cancelled", 0)}</span>. Stale rejects <span id="n-stale">{neural.get("stale_rejected", 0)}</span>.
Underruns <span id="n-underrun">{neural.get("underruns", 0)}</span>.</p>
<p>Encode p50 ms <span id="n-encode">{encode}</span>.
Pipeline ring-enqueue p50 ms <span id="n-ring">{ring}</span>.
Callback delay p50 ms <span id="n-callback">{callback}</span>.
Interrupt API ms <span id="n-interrupt">{interrupt}</span>.</p>
<p>Session seconds <span id="n-session">{neural.get("session_seconds", 0)}</span>. CPU <span id="n-cpu">{neural.get("cpu_percent")}</span>. Peak RSS <span id="n-rss">{neural.get("peak_rss_bytes")}</span>.
Quantum <span id="n-quantum">{neural.get("exchange_frames", 1)}</span>.
Schedule <span id="n-schedule">{neural.get("schedule", "shared_lock")}</span>.
Lock wait p50 ms <span id="n-lock">{lock}</span>.
Experiment <span id="n-experiment">{neural.get("experiment_status", "idle")}</span>.</p>
<p>Asset check runs in the exported report. This page does not call a cloud service.</p>
<p>
<label>Decoder schedule
<select id="schedule">
<option value="shared_lock">Shared lock</option>
<option value="separate_locks">Separate locks</option>
<option value="independent_decoder">Independent decoder</option>
<option value="decoder_priority">Decoder priority</option>
<option value="bounded_concurrent">Bounded concurrent</option>
</select>
</label>
<label>Threads
<select id="threads">
<option value="1">1</option>
<option value="2">2</option>
<option value="4" selected>4</option>
</select>
</label>
<label>Exchange quantum
<select id="quantum">
<option value="1">1 frame / 13.333 ms</option>
<option value="2">2 frames / 26.667 ms</option>
<option value="4">4 frames / 53.333 ms</option>
<option value="8">8 frames / 106.667 ms</option>
<option value="16">16 frames / 213.333 ms</option>
</select>
</label>
<button id="neural-experiment">Start experiment</button>
<button id="neural-load">Load Candidate C</button>
<button id="neural-synthetic">Start synthetic pipeline test</button>
<button id="neural-live">Start live pipeline test</button>
<button id="neural-stop">Stop pipeline</button>
<button id="neural-interrupt">Trigger controlled interruption</button>
<button id="neural-reset">Reset diagnostics</button>
<a id="neural-export" href="/api/export">Export JSON results</a>
</p>
<pre id="log"></pre>
<script>
const log = document.getElementById("log");
async function post(path, body) {{
  const response = await fetch(path, {{method: "POST", headers: {{"Content-Type": "application/json"}}, body: JSON.stringify(body || {{}})}});
  const payload = await response.json();
  log.textContent = JSON.stringify(payload, null, 2);
  return payload;
}}
document.querySelectorAll("[data-personality]").forEach((button) => {{
  button.addEventListener("click", () => post("/api/personality", {{name: button.dataset.personality}}).then((payload) => {{
    document.getElementById("personality").textContent = payload.name;
  }}));
}});
document.getElementById("language").addEventListener("change", (event) => post("/api/language", {{language: event.target.value}}));
document.getElementById("synthetic").addEventListener("click", () => post("/api/synthetic", {{}}));
document.getElementById("mic-start").addEventListener("click", () => post("/api/microphone/start", {{}}).then((payload) => {{
  document.getElementById("mic").textContent = payload.state;
}}));
document.getElementById("mic-stop").addEventListener("click", () => post("/api/microphone/stop", {{}}).then((payload) => {{
  document.getElementById("mic").textContent = payload.state;
}}));
document.getElementById("play-start").addEventListener("click", () => post("/api/playback/start", {{}}));
document.getElementById("play-stop").addEventListener("click", () => post("/api/playback/stop", {{}}));
document.getElementById("barge").addEventListener("click", () => post("/api/barge", {{}}));
document.getElementById("buffer").addEventListener("change", (event) => post("/api/buffer", {{ms: Number(event.target.value)}}));
document.getElementById("diag-start").addEventListener("click", async () => {{
  const opened = await post("/api/microphone/start", {{}});
  document.getElementById("mic").textContent = opened.state;
  if (opened.state === "listening") await post("/api/playback/start", {{mode: "continuous"}});
}});
document.getElementById("diag-stop").addEventListener("click", async () => {{
  await post("/api/playback/stop", {{}});
  const closed = await post("/api/microphone/stop", {{}});
  document.getElementById("mic").textContent = closed.state;
}});
document.getElementById("reset").addEventListener("click", () => post("/api/reset", {{}}));
document.getElementById("neural-experiment").addEventListener("click", () => post("/api/neural/experiment", {{
  quantum: Number(document.getElementById("quantum").value),
  schedule: document.getElementById("schedule").value,
  threads: Number(document.getElementById("threads").value)
}}));
document.getElementById("neural-load").addEventListener("click", () => post("/api/neural/load", {{}}));
document.getElementById("neural-synthetic").addEventListener("click", () => post("/api/neural/synthetic", {{}}));
document.getElementById("neural-live").addEventListener("click", () => post("/api/neural/live", {{}}));
document.getElementById("neural-stop").addEventListener("click", () => post("/api/neural/stop", {{}}));
document.getElementById("neural-interrupt").addEventListener("click", () => post("/api/neural/interrupt", {{}}));
document.getElementById("neural-reset").addEventListener("click", () => post("/api/neural/reset", {{}}));
function show(id, value) {{
  const node = document.getElementById(id);
  if (node) node.textContent = value;
}}
async function refresh() {{
  try {{
    const response = await fetch("/api/status");
    const payload = await response.json();
    const neural = payload.neural || {{}};
    const latency = neural.latency || {{}};
    show("n-loaded", String(neural.loaded));
    show("n-trained", String(neural.trained));
    show("n-context", neural.context);
    show("n-stage", neural.stage);
    show("n-frames", neural.input_frames);
    show("n-tokens", neural.tokens);
    const callback = neural.playback_ring_to_callback || {{}};
    const interrupt = neural.last_interrupt || {{}};
    show("n-infer", latency.inference ? latency.inference.p50_ms : "");
    show("n-decode", latency.decode ? latency.decode.p50_ms : "");
    show("n-encode", latency.encode ? latency.encode.p50_ms : "");
    show("n-ring", latency.input_to_playback_ring_enqueue_ms ? latency.input_to_playback_ring_enqueue_ms.p50_ms : "");
    show("n-callback", callback.p50_ms);
    show("n-interrupt", interrupt.hardware_ms);
    show("n-quantum", neural.exchange_frames);
    show("n-schedule", neural.schedule);
    show("n-lock", latency.codec_lock ? latency.codec_lock.p50_ms : "");
    show("n-experiment", neural.experiment_status);
    show("n-queues", JSON.stringify(neural.queue_depths || {{}}));
    show("n-drops", neural.dropped_frames);
    show("n-misses", neural.deadline_misses);
    show("n-cancel", neural.cancelled);
    show("n-stale", neural.stale_rejected);
    show("n-underrun", neural.underruns);
    show("n-session", neural.session_seconds);
    show("n-cpu", neural.cpu_percent);
    show("n-rss", neural.peak_rss_bytes);
    show("mic", payload.live_microphone);
  }} catch (error) {{
    return error;
  }}
}}
setInterval(refresh, 1000);
</script>
</body>
</html>
"""


class PrototypeHandler(BaseHTTPRequestHandler):
    session: PrototypeSession

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/api/status", "/api/export"):
            body = json.dumps(self.session.diagnostics()).encode("utf-8")
            self._send(200, body, "application/json")
            return
        if self.path == "/":
            self._send(200, page(self.session.diagnostics()).encode("utf-8"), "text/html; charset=utf-8")
            return
        self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        try:
            payload = self._read_json()
            if self.path == "/api/personality":
                chosen = self.session.set_personality(payload["name"])
                self._send(200, json.dumps(chosen).encode("utf-8"), "application/json")
                return
            if self.path == "/api/language":
                language = self.session.set_language(payload["language"])
                self._send(200, json.dumps({"language": language}).encode("utf-8"), "application/json")
                return
            if self.path == "/api/microphone/start":
                if self.session.io.device is None:
                    from microduplex.mac_audio import MacAudioDevice

                    self.session.io.device = MacAudioDevice(output_buffer_ms=self.session.io.output_buffer_ms)
                self._send(200, json.dumps(self.session.io.start_microphone()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/buffer":
                from microduplex.mac_audio import EXPERIMENT_BUFFER_MS, AudioHardwareError

                ms = float(payload["ms"])
                if self.session.io.state == "listening":
                    self._send(400, json.dumps({"error": "stop the microphone before changing the buffer"}).encode("utf-8"), "application/json")
                    return
                if not any(abs(ms - item) < 0.001 for item in EXPERIMENT_BUFFER_MS):
                    raise AudioHardwareError("buffer must be 5, 10, 20, 40, or 80 ms")
                self.session.io.output_buffer_ms = ms
                self.session.io.device = None
                self._send(200, json.dumps({"output_buffer_ms": ms}).encode("utf-8"), "application/json")
                return
            if self.path == "/api/reset":
                if self.session.io.device is not None and hasattr(self.session.io.device, "reset_counters"):
                    self.session.io.device.reset_counters()
                self.session.io.interrupts = 0
                self.session.io.cancellation_ms = []
                self.session.io.hardware_stop_ms = []
                self._send(200, json.dumps(self.session.io.status()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/playback/start":
                mode = payload.get("mode", "continuous")
                self._send(200, json.dumps(self.session.io.start_playback(mode)).encode("utf-8"), "application/json")
                return
            if self.path == "/api/microphone/stop":
                self._send(200, json.dumps(self.session.io.stop_microphone()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/playback/stop":
                self._send(200, json.dumps(self.session.io.stop_playback()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/barge":
                if self.session.io.state != "listening":
                    self._send(200, json.dumps({"ignored": True, "state": self.session.io.state}).encode("utf-8"), "application/json")
                    return
                self.session.io.playing = True
                if self.session.io.device is not None:
                    self.session.io.device.started = True
                observed = self.session.io.observe(__import__("numpy").full(320, 0.5, dtype="float32"))
                self._send(200, json.dumps(observed).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/experiment":
                self._send(200, json.dumps(self.session.start_quantum_experiment(int(payload.get("quantum", 1)), str(payload.get("schedule", "shared_lock")), int(payload.get("threads", 4)))).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/load":
                self._send(200, json.dumps(self.session.load_neural()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/synthetic":
                self._send(200, json.dumps(self.session.start_synthetic_neural(float(payload.get("seconds", 1.0)))).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/live":
                self._send(200, json.dumps(self.session.start_live_neural()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/stop":
                self._send(200, json.dumps(self.session.stop_neural()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/interrupt":
                self._send(200, json.dumps(self.session.interrupt_neural()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/neural/reset":
                self._send(200, json.dumps(self.session.reset_neural()).encode("utf-8"), "application/json")
                return
            if self.path == "/api/synthetic":
                exchange = self.session.synthetic_exchange()
                infer = self.session.candidate.infer(2, self.session.language)
                self.session.last_infer = {"frames": infer["frames"], "forward_seconds": infer["forward_seconds"], "natural_speech": False}
                exchange["infer"] = infer
                self._send(200, json.dumps(exchange).encode("utf-8"), "application/json")
                return
        except (KeyError, ValueError, json.JSONDecodeError, AudioHardwareError, RuntimeError) as exc:
            self._send(400, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
            return
        self._send(404, b"not found", "text/plain")


def serve(session: PrototypeSession, port: int = 0) -> ThreadingHTTPServer:
    PrototypeHandler.session = session
    server = ThreadingHTTPServer(("127.0.0.1", port), PrototypeHandler)
    return server
