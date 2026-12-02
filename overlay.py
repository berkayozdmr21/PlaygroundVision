"""
overlay.py
===========
Kare üzerine kutu / iskelet / etiket / alarm çerçevesi çizen ORTAK katman.
Hem masaüstü uygulaması (`desktop_app.py`) hem telefona yayın yapan sunucu
(`server.py`) aynı çizimi kullanır — böylece telefonda görülen görüntü ile
PC'deki görüntü birebir aynıdır.

NOT: OpenCV'nin Hershey yazı tipi Türkçe karakterleri (ş, ğ, ı, İ ...) çizemez;
bu yüzden karenin içine yazılan metinler `ascii_tr` ile sadeleştirilir.
(Türkçe metinler zaten arayüzde — masaüstü/telefon — düzgün gösterilir.)
"""

import time

import cv2

from tracking_core import KP_MIN_CONF

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]

# BGR renkler (OpenCV)
C_NORMAL = (120, 200, 100)     # yeşil
C_TARGET = (70, 120, 255)      # turuncu-kırmızı
C_FIGHT = (210, 70, 190)       # mor
C_SKELETON = (235, 200, 90)    # camgöbeği
C_ALARM = (0, 0, 255)          # kırmızı

_TR_MAP = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def ascii_tr(text):
    """Türkçe harfleri ASCII karşılığına çevirir (OpenCV yazı tipi için)."""
    return (text or "").translate(_TR_MAP)


def _center(bbox):
    return (int((bbox[0] + bbox[2]) / 2), int((bbox[1] + bbox[3]) / 2))


def _chip(frame, text, x, y, color):
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    y = max(th + 8, y)
    cv2.rectangle(frame, (x, y - th - 8), (x + tw + 10, y), color, -1)
    cv2.putText(frame, text, (x + 5, y - 5), font, scale, (20, 20, 20), thick, cv2.LINE_AA)


def _draw_skeleton(frame, keypoints):
    for a, b in SKELETON_EDGES:
        if a < len(keypoints) and b < len(keypoints):
            xa, ya, ca = keypoints[a]
            xb, yb, cb = keypoints[b]
            if ca >= KP_MIN_CONF and cb >= KP_MIN_CONF:
                cv2.line(frame, (int(xa), int(ya)), (int(xb), int(yb)), C_SKELETON, 2, cv2.LINE_AA)
    for x, y, c in keypoints:
        if c >= KP_MIN_CONF:
            cv2.circle(frame, (int(x), int(y)), 3, C_SKELETON, -1, cv2.LINE_AA)


def draw_overlay(frame, status, tracks):
    """
    frame:  BGR kare (yerinde değiştirilir)
    status: SafetyMonitor.process() sonucu
    tracks: {track_id: Track}
    """
    target_id = status["target_id"]
    target_name = ascii_tr(status.get("target_name"))
    fighters = set()
    for a, b in status.get("fighting_pairs", []):
        fighters.add(a)
        fighters.add(b)

    for track_id, track in tracks.items():
        if track.lost_frames > 0:   # kadrajdan çıkmış hayalet takipleri çizme
            continue
        x1, y1, x2, y2 = [int(v) for v in track.bbox]
        is_target = (track_id == target_id)
        is_fight = track_id in fighters
        color = C_FIGHT if is_fight else (C_TARGET if is_target else C_NORMAL)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        if is_target:
            label = f"HEDEF {target_name}" if target_name else f"HEDEF {track_id}"
        else:
            label = str(track_id)
        if track.number is not None:
            label += f" #{track.number}"
        if is_target and status["fall_state"] == "monitoring":
            label += f" - YERDE {int(status['seconds_on_ground'])}s"
        elif is_target and status["fall_state"] == "alarm":
            label += " - DUSME"
        if is_fight:
            label += " - KAVGA?"
        _chip(frame, label, x1, y1, color)

        if is_target and track.keypoints is not None:
            _draw_skeleton(frame, track.keypoints)

    for a, b in status.get("fighting_pairs", []):
        if a in tracks and b in tracks:
            cv2.line(frame, _center(tracks[a].bbox), _center(tracks[b].bbox), C_FIGHT, 2)

    if status["alarm_active"]:
        reason = status.get("alarm_reason")
        border = C_FIGHT if reason == "fight" else C_ALARM
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), border, 6)


def draw_timestamp(frame):
    """Sol alta saat damgası — yayının donmadığını telefondan anlamak için."""
    text = time.strftime("%d.%m.%Y %H:%M:%S")
    h = frame.shape[0]
    cv2.putText(frame, text, (11, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------- AİLEYE ÖZEL GÖRÜNÜM (TELEFON YAYINI) --------------------------- #

class Person:
    """Çizim için değişmez kişi özeti (kamera thread'i üretir, yayın thread'leri çizer)."""
    __slots__ = ("track_id", "bbox", "keypoints", "number")

    def __init__(self, track_id, bbox, keypoints, number):
        self.track_id = track_id
        self.bbox = bbox
        self.keypoints = keypoints
        self.number = number


def draw_family_view(frame, people, mine, alarm_reason=None):
    """
    Bir ailenin telefonunda görünen kare.
      people: [Person, ...] kadrajdaki herkes
      mine:   {track_id: etiket_metni} — bu ailenin çocukları (vurgulanır, iskelet çizilir)
      alarm_reason: bu aileye ait aktif alarm varsa kırmızı çerçeve

    Başka ailelerin çocukları sıradan kişi gibi çizilir: yalnızca üzerlerindeki yaka
    numarası görünür (ya da okunamadıysa "?"); adlar ve etiketler paylaşılmaz.
    """
    for person in people:
        x1, y1, x2, y2 = [int(v) for v in person.bbox]
        own = mine.get(person.track_id)
        color = C_TARGET if own is not None else C_NORMAL
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if own is not None else 2)
        number = f"#{person.number}" if person.number is not None else "?"
        label = f"{ascii_tr(own)} {number}".strip() if own else number
        _chip(frame, label, x1, y1, color)
        if own is not None and person.keypoints is not None:
            _draw_skeleton(frame, person.keypoints)

    if alarm_reason:
        border = C_FIGHT if alarm_reason == "fight" else C_ALARM
        cv2.rectangle(frame, (0, 0), (frame.shape[1] - 1, frame.shape[0] - 1), border, 6)
