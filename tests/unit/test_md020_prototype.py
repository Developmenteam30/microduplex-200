"""MD-020 prototype checks. Candidate C is not trained."""

import json
import os
import threading
import unittest
import urllib.request

import numpy as np

from microduplex.md020_audio import HOP, FrameQueue, frame_activity
from microduplex.md020_candidate import UntrainedCandidate
from microduplex.md020_mobile import feasibility
from microduplex.md020_scheduler import ConversationScheduler
from microduplex.md020_session import PrototypeSession
from microduplex.md020_ui import serve
from microduplex.project_gate import project_status
from microduplex.training_gate import evaluate


class Md020PrototypeTests(unittest.TestCase):
    def test_scheduler_keeps_listening_and_yields(self):
        scheduler = ConversationScheduler("friend")
        scheduler.plan(4, "speech")
        rows = scheduler.run([False, True])
        self.assertEqual(rows[0]["event"], "speak")
        self.assertEqual(rows[1]["event"], "barge_in")
        self.assertTrue(rows[1]["input_open"])
        report = scheduler.report()
        self.assertTrue(report["listening_never_paused"])
        self.assertFalse(report["full_duplex_neural_generation"])
        self.assertFalse(report["conversational_full_duplex"])
        self.assertFalse(report["personality_learned_by_model"])
        self.assertGreater(report["interrupts"], 0)

    def test_buffers_drop_and_underrun(self):
        queue = FrameQueue("input", limit=1)
        loud = np.full(HOP, 0.5, dtype=np.float32)
        queue.push(loud, 0.0)
        queue.push(loud, 13.3)
        self.assertEqual(queue.dropped, 1)
        self.assertTrue(frame_activity(loud))
        self.assertFalse(frame_activity(np.zeros(HOP)))
        self.assertTrue(queue.pull(0.0)["active"])
        self.assertTrue(queue.pull(13.3)["underrun"])
        self.assertEqual(queue.underruns, 1)

    def test_untrained_forward_and_local_page(self):
        os.environ["MD020_AUTHORIZE_TRAINING"] = "1"
        session = PrototypeSession()
        status = session.candidate.status()
        self.assertFalse(status["trained"])
        self.assertEqual(status["parameters"], 3_982_720)
        self.assertEqual(status["package_bytes"], 109_102_409)
        self.assertEqual(session.candidate.optimizer_steps, 0)
        infer = session.candidate.infer(2, "hinglish")
        self.assertEqual(infer["codebooks"], 8)
        self.assertFalse(infer["natural_speech"])
        server = serve(session, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            page = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
            self.assertIn("untrained", page)
            self.assertNotIn("production-ready", page.lower())
            request = urllib.request.Request(
                base + "/api/personality",
                data=json.dumps({"name": "wife"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            chosen = json.loads(urllib.request.urlopen(request, timeout=5).read().decode("utf-8"))
            self.assertEqual(chosen["name"], "wife")
            self.assertFalse(chosen["learned_by_candidate_c"])
            synthetic = json.loads(
                urllib.request.urlopen(
                    urllib.request.Request(base + "/api/synthetic", data=b"{}", headers={"Content-Type": "application/json"}),
                    timeout=10,
                ).read().decode("utf-8")
            )
            self.assertFalse(synthetic["infer"]["natural_speech"])
            self.assertIn("barge_in", [row["event"] for row in synthetic["ticks"]])
        finally:
            server.shutdown()
            server.server_close()
        gate = evaluate(__import__("pathlib").Path(__file__).resolve().parents[2])
        self.assertEqual(gate["decision"], "DENY")
        self.assertEqual(project_status()["status"], "PROJECT_ACTIVE")
        self.assertEqual(feasibility()["android"]["status"], "NOT_TESTED")
        self.assertIsInstance(UntrainedCandidate, type)


if __name__ == "__main__":
    unittest.main()
