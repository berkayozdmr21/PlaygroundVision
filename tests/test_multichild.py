"""
Çoklu çocuk + yaka numarası testleri (kamera/model gerektirmez; tespitler sahte).

Çalıştırma:   python -m unittest discover -s tests -v
"""
import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from number_reader import NumberVotes, _parse_number  # noqa: E402
from tracking_core import Detection, SafetyMonitor, TargetTracker, Track  # noqa: E402


def hist(seed):
    return np.random.RandomState(seed).rand(30, 32).astype(np.float32)


def numbered(tid, number, bbox=(100, 100, 160, 300), seed=1, born=None, lost=0):
    t = Track(track_id=tid, bbox=bbox, histogram=hist(seed), lost_frames=lost)
    if born is not None:
        t.born = born
    if number is not None:
        t.votes.number = number
        t.votes.strength = 3
    return t


class FakeTracker:
    def __init__(self, tracks=()):
        self.tracks = {t.track_id: t for t in tracks}


class NumberParsingTests(unittest.TestCase):
    def test_valid_numbers(self):
        self.assertEqual(_parse_number("7"), 7)
        self.assertEqual(_parse_number("17"), 17)
        self.assertEqual(_parse_number("1 2"), 12)
        self.assertEqual(_parse_number("l7"), 17)        # OCR 1 yerine l okursa

    def test_out_of_range_and_noise_rejected(self):
        for text in ("0", "18", "99", "117", "ABC", "NIKE", "7ab", "", "  "):
            self.assertIsNone(_parse_number(text), text)


class VotesTests(unittest.TestCase):
    def test_needs_two_matching_reads(self):
        v = NumberVotes()
        v.add(7, 1.0)
        self.assertIsNone(v.number)
        v.add(7, 2.0)
        self.assertEqual(v.number, 7)

    def test_single_misread_does_not_change_number(self):
        v = NumberVotes()
        for t in (1, 2, 3):
            v.add(7, t)
        v.add(9, 4)
        v.add(7, 5)
        self.assertEqual(v.number, 7)

    def test_none_reads_do_not_vote_but_count_as_attempts(self):
        v = NumberVotes()
        v.add(None, 10.0)
        self.assertIsNone(v.number)
        self.assertEqual(v.last_try, 10.0)

    def test_switches_quickly_when_track_slides_to_another_child(self):
        v = NumberVotes()
        for t in range(1, 6):
            v.add(7, t)
        v.add(12, 6)
        self.assertEqual(v.number, 7)          # tek farklı okuma yetmez
        v.add(12, 7)
        self.assertEqual(v.number, 12)         # art arda iki farklı okuma: yeni numara


class TargetNumberIdentityTests(unittest.TestCase):
    def make(self, number=7):
        t = TargetTracker(missing_alarm_seconds=10)
        t.select(numbered(1, number), name="Ayşe", number=number)
        return t

    def test_number_conflict_releases_wrong_binding(self):
        t = self.make(7)
        slid = numbered(1, 12)                         # aynı takip artık 12 numaralı çocukta
        self.assertEqual(t.update(FakeTracker([slid])), "missing")
        self.assertEqual(t.target_id, 0)               # bağ bırakıldı
        self.assertEqual(t.number, 7)                  # kimlik (numara) korunur

    def test_found_by_number_even_if_track_existed_before(self):
        t = self.make(7)
        t.update(FakeTracker([]))                      # kayboldu
        old = numbered(5, 7, seed=99, born=time.time() - 120)   # eskiden beri kadrajda, renk farklı
        self.assertEqual(t.update(FakeTracker([old])), "present")
        self.assertEqual(t.target_id, 5)

    def test_never_binds_to_a_child_with_another_number(self):
        t = self.make(7)
        t.update(FakeTracker([]))
        lookalike = numbered(6, 12, seed=1, born=time.time())   # kıyafet birebir aynı ama numara 12
        self.assertEqual(t.update(FakeTracker([lookalike])), "missing")

    def test_color_fallback_still_works_for_unnumbered_candidate(self):
        t = self.make(7)
        t.update(FakeTracker([]))
        back_turned = numbered(6, None, seed=1, born=time.time())   # sırtı dönük, numara okunmadı
        self.assertEqual(t.update(FakeTracker([back_turned])), "present")

    def test_claimed_tracks_are_excluded(self):
        t = self.make(7)
        t.update(FakeTracker([]))
        other_family_child = numbered(6, 7, born=time.time())
        self.assertEqual(t.update(FakeTracker([other_family_child]), claimed={6}), "missing")

    def test_armed_by_number_only_binds_when_number_is_read(self):
        t = TargetTracker()
        t.arm(None, None, name="Mert", number=12)
        self.assertEqual(t.update(FakeTracker([numbered(1, None), numbered(2, 7)])), "searching")
        self.assertEqual(t.update(FakeTracker([numbered(1, None), numbered(2, 12)])), "present")
        self.assertEqual(t.target_id, 2)


class FakeDetector:
    def __init__(self):
        self.boxes = []

    def detect(self, frame):
        return [Detection(bbox=b) for b in self.boxes]


class MultiChildMonitorTests(unittest.TestCase):
    A_BOX = (50, 100, 150, 400)
    B_BOX = (400, 100, 500, 400)

    def setUp(self):
        self.mon = SafetyMonitor(sound_enabled=False)
        self.mon.detector = FakeDetector()
        self.mon.detector.boxes = [self.A_BOX, self.B_BOX]
        self.frame = np.full((540, 960, 3), 90, np.uint8)
        self.mon.process(self.frame)
        self.tracks = self.mon.tracker.tracks

    def number_tracks(self, a_number=7, b_number=12):
        ids = sorted(self.tracks)
        self.tracks[ids[0]].votes.number = a_number
        self.tracks[ids[1]].votes.number = b_number
        return ids

    def test_two_families_tag_different_children(self):
        ids = self.number_tracks()
        self.mon.add_child("a", owner="famA")
        self.mon.add_child("b", owner="famB")
        self.assertEqual(self.mon.tag_child_at("a", 100, 250, name="Ayşe"), ("ok", 7))
        self.assertEqual(self.mon.tag_child_at("b", 450, 250, name="Mert"), ("ok", 12))
        status = self.mon.process(self.frame)
        by_id = {c["child_id"]: c for c in status["children"]}
        self.assertEqual((by_id["a"]["state"], by_id["a"]["number"], by_id["a"]["track_id"]), ("present", 7, ids[0]))
        self.assertEqual((by_id["b"]["state"], by_id["b"]["number"], by_id["b"]["track_id"]), ("present", 12, ids[1]))

    def test_cannot_tag_a_child_already_claimed_or_number_taken(self):
        self.number_tracks()
        self.mon.add_child("a", owner="famA")
        self.mon.add_child("b", owner="famB")
        self.mon.tag_child_at("a", 100, 250)
        self.assertEqual(self.mon.tag_child_at("b", 100, 250)[0], "claimed")
        self.assertEqual(self.mon.arm_child_number("b", 7), "number_taken")
        self.assertEqual(self.mon.arm_child_number("b", 12), "ok")

    def test_typed_number_must_match_what_is_read(self):
        self.number_tracks()
        self.mon.add_child("a", owner="famA")
        self.assertEqual(self.mon.tag_child_at("a", 100, 250, number=9), ("number_mismatch", 7))
        self.assertEqual(self.mon.tag_child_at("a", 100, 250, number=7), ("ok", 7))

    def test_alarm_goes_only_to_the_owning_family(self):
        ids = self.number_tracks()
        a = self.mon.add_child("a", owner="famA", missing_seconds=0.05)
        self.mon.add_child("b", owner="famB", missing_seconds=0.05)
        self.mon.tag_child_at("a", 100, 250)
        self.mon.tag_child_at("b", 450, 250)
        self.mon.process(self.frame)

        self.mon.detector.boxes = [self.B_BOX]          # A'nın çocuğu kadrajdan çıktı
        # takip, kadrajdan çıkma sayacının başlaması için birkaç kare görünmez kalmalı
        for _ in range(20):
            self.mon.process(self.frame)
        time.sleep(0.08)
        status = self.mon.process(self.frame)
        by_id = {c["child_id"]: c for c in status["children"]}
        self.assertEqual(by_id["a"]["alarm_reason"], "missing")
        self.assertIsNone(by_id["b"]["alarm_reason"])
        self.assertEqual(by_id["b"]["state"], "present")
        self.assertTrue(status["alarm_active"])          # PC sireni için genel alarm

    def test_number_is_learned_after_tagging_without_one(self):
        self.mon.add_child("a", owner="famA")
        self.assertEqual(self.mon.tag_child_at("a", 100, 250), ("ok", None))
        ids = sorted(self.tracks)
        self.tracks[ids[0]].votes.number = 7             # sonradan okundu
        status = self.mon.process(self.frame)
        self.assertEqual(status["children"][0]["number"], 7)

    def test_remove_child_frees_number_and_track(self):
        self.number_tracks()
        self.mon.add_child("a", owner="famA")
        self.mon.add_child("b", owner="famB")
        self.mon.tag_child_at("a", 100, 250)
        self.mon.remove_child("a")
        self.assertEqual(self.mon.tag_child_at("b", 100, 250), ("ok", 7))

    def test_legacy_single_target_api_still_works(self):
        self.assertTrue(self.mon.select_target_at(100, 250, name="Ayşe"))
        status = self.mon.process(self.frame)
        self.assertEqual(status["target_state"], "present")
        self.assertEqual(status["target_name"], "Ayşe")
        self.assertEqual(status["children"], [])


if __name__ == "__main__":
    unittest.main()
