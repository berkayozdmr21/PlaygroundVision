"""
Çekirdek mantık testleri (kamera/model gerektirmez).

Çalıştırma:   python -m unittest discover -s tests -v
"""
import json
import os
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tracking_core import SafetyMonitor, SimpleTracker, TargetTracker, Track  # noqa: E402
from notifier import AlertDispatcher, NtfyChannel, build_alert  # noqa: E402


def hist(seed):
    rng = np.random.RandomState(seed)
    return rng.rand(30, 32).astype(np.float32)


def track(tid, bbox=(100, 100, 160, 300), seed=1, born=None, lost=0):
    t = Track(track_id=tid, bbox=bbox, histogram=hist(seed), lost_frames=lost)
    if born is not None:
        t.born = born
    return t


class FakeTracker:
    def __init__(self, tracks=()):
        self.tracks = {t.track_id: t for t in tracks}


class TargetReidTests(unittest.TestCase):
    def make_target(self, name="Ayşe"):
        target = TargetTracker(missing_alarm_seconds=10)
        t = track(1, seed=1)
        target.select(t, name=name)
        return target

    def test_present_while_track_alive(self):
        target = self.make_target()
        self.assertEqual(target.update(FakeTracker([track(1, seed=1)])), "present")

    def test_missing_then_alarm(self):
        target = self.make_target()
        self.assertEqual(target.update(FakeTracker([])), "missing")
        target.missing_since -= 11
        self.assertEqual(target.update(FakeTracker([])), "alarm")

    def test_reid_late_arrival_is_found_on_later_frames(self):
        """Çocuk kadraja yarım girip birkaç kare sonra tam görününce tanınmalı."""
        target = self.make_target()
        target.update(FakeTracker([]))                      # kayboldu
        newcomer = track(2, seed=1, born=time.time())       # aynı kıyafet
        # ilk kare: yarım görünüyor, benzerlik düşük
        half = track(2, seed=99, born=newcomer.born)
        self.assertEqual(target.update(FakeTracker([half])), "missing")
        # sonraki kare: tam görünüyor -> artık eşleşir (eskiden yalnızca doğduğu kareye bakılırdı)
        self.assertEqual(target.update(FakeTracker([newcomer])), "present")
        self.assertEqual(target.target_id, 2)
        self.assertEqual(target.name, "Ayşe")

    def test_reid_rejects_different_clothes_even_if_same_shape(self):
        target = self.make_target()
        target.update(FakeTracker([]))
        stranger = track(2, seed=7, born=time.time())       # farklı kıyafet, aynı boy/en
        self.assertEqual(target.update(FakeTracker([stranger])), "missing")

    def test_reid_picks_best_match_when_two_newcomers_return_together(self):
        target = self.make_target()
        target.update(FakeTracker([]))
        now = time.time()
        weaker = track(2, seed=1, born=now)
        weaker.histogram = 0.7 * hist(1) + 0.3 * hist(50)      # benzer ama daha az
        exact = track(3, seed=1, born=now)
        self.assertEqual(target.update(FakeTracker([weaker, exact])), "present")
        self.assertEqual(target.target_id, 3)

    def test_reid_ignores_people_who_were_already_in_frame(self):
        """Benzer kıyafetli arkadaş zaten kadrajdaysa hedef sanılmamalı."""
        target = self.make_target()
        old_friend = track(2, seed=1, born=time.time() - 60)
        target.update(FakeTracker([old_friend]))
        self.assertEqual(target.update(FakeTracker([old_friend])), "missing")


class TagPersistenceTests(unittest.TestCase):
    def test_armed_target_searches_then_binds_after_consecutive_frames(self):
        target = TargetTracker()
        target.arm(hist(1), 3.3, name="Ali")
        stranger = FakeTracker([track(5, seed=9)])
        self.assertEqual(target.update(stranger), "searching")
        self.assertIsNone(target.target_id)

        match = FakeTracker([track(6, seed=1)])
        for _ in range(TargetTracker.REACQUIRE_FRAMES - 1):
            self.assertEqual(target.update(match), "searching")
        self.assertEqual(target.update(match), "present")
        self.assertEqual(target.target_id, 6)
        self.assertEqual(target.name, "Ali")
        self.assertFalse(target.armed)

    def test_armed_search_never_raises_alarm(self):
        target = TargetTracker(missing_alarm_seconds=0)
        target.arm(hist(1), 3.3)
        for _ in range(50):
            self.assertEqual(target.update(FakeTracker([])), "searching")

    def test_reset_clears_everything(self):
        target = TargetTracker()
        target.arm(hist(1), 3.3, name="Ali")
        target.reset()
        self.assertEqual(target.update(FakeTracker([track(1, seed=1)])), "no_target")
        self.assertIsNone(target.name)
        self.assertIsNone(target.signature())


class SelectionTests(unittest.TestCase):
    def monitor_with(self, *tracks):
        m = SafetyMonitor.__new__(SafetyMonitor)      # modeli yüklemeden
        m.tracker = SimpleTracker()
        m.tracker.tracks = {t.track_id: t for t in tracks}
        m.target = TargetTracker()
        from tracking_core import FallMonitor
        m.fall = FallMonitor()
        return m

    def test_picks_smallest_box_when_overlapping(self):
        big = track(1, bbox=(0, 0, 400, 400))
        small = track(2, bbox=(150, 150, 250, 350))
        m = self.monitor_with(big, small)
        self.assertTrue(m.select_target_at(200, 200, name="Zeynep"))
        self.assertEqual(m.target.target_id, 2)
        self.assertEqual(m.target.name, "Zeynep")

    def test_ignores_ghost_tracks_and_empty_space(self):
        ghost = track(1, bbox=(0, 0, 100, 100), lost=3)
        m = self.monitor_with(ghost)
        self.assertFalse(m.select_target_at(50, 50))
        self.assertFalse(m.select_target_at(900, 900))


class DispatcherTests(unittest.TestCase):
    class Recorder:
        name = "rec"

        def __init__(self):
            self.alerts = []

        def send(self, alert):
            self.alerts.append(alert)

    def run_sequence(self, steps, **kw):
        rec = self.Recorder()
        d = AlertDispatcher([rec], **kw)
        for now, reason in steps:
            d.update(reason, name="Ayşe", seconds=12, now=now)
        d.close()
        d._thread.join(2)
        return [(a["kind"], a["reason"]) for a in rec.alerts], rec.alerts

    def test_start_and_clear_once(self):
        seq, _ = self.run_sequence([(0, None), (1, "fall"), (2, "fall"), (3, "fall"), (4, None), (5, None)])
        self.assertEqual(seq, [("start", "fall"), ("clear", "fall")])

    def test_reminder_while_alarm_persists(self):
        seq, _ = self.run_sequence([(0, "missing"), (30, "missing"), (61, "missing"), (122, "missing")], remind=60)
        self.assertEqual(seq, [("start", "missing")] * 3)

    def test_reason_switch_sends_no_false_clear(self):
        seq, _ = self.run_sequence([(0, "missing"), (5, "camera")])
        self.assertEqual(seq, [("start", "missing"), ("start", "camera")])

    def test_flapping_is_rate_limited_but_persistent_alarm_still_notifies(self):
        seq, _ = self.run_sequence(
            [(0, "fight"), (2, None), (4, "fight"), (6, "fight"), (11, "fight")], cooldown=10)
        # t=4'teki tekrar bastırılır; alarm t=11'de hâlâ sürüyorsa bildirilir
        self.assertEqual(seq, [("start", "fight"), ("clear", "fight"), ("start", "fight")])

    def test_generic_message_has_no_name(self):
        alert = build_alert("start", "fall", name="Ayşe", seconds=61)
        self.assertIn("Ayşe", alert["message"])
        self.assertNotIn("Ayşe", alert["message_generic"])
        self.assertIn("61", alert["message"])


class NtfyChannelTests(unittest.TestCase):
    def setUp(self):
        self.received = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.received.append((self.path, json.loads(body.decode("utf-8")), dict(self.headers)))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()

    def test_payload_is_utf8_json_and_hides_name_by_default(self):
        ch = NtfyChannel("gizli-konu-123", server=self.url, token="tok")
        ch.send(build_alert("start", "fall", name="Ayşe", seconds=61))
        path, body, headers = self.received[0]
        self.assertEqual(body["topic"], "gizli-konu-123")
        self.assertEqual(body["title"], "Düşme alarmı")
        self.assertEqual(body["priority"], 5)
        self.assertNotIn("Ayşe", body["message"])
        self.assertEqual(headers["Authorization"], "Bearer tok")

    def test_name_included_when_enabled(self):
        ch = NtfyChannel("t", server=self.url, include_name=True)
        ch.send(build_alert("start", "missing", name="Ayşe", seconds=12))
        self.assertIn("Ayşe", self.received[0][1]["message"])


if __name__ == "__main__":
    unittest.main()
