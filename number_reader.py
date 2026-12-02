"""
number_reader.py
=================
Çocukların göğsündeki / sırtındaki yaka NUMARASINI (1–17) okur.

Akış:
  1. `torso_crop`   - kişinin iskeletinden (omuz–kalça) göğüs/sırt bölgesini keser.
  2. `read_number`  - kesitte OCR (RapidOCR, çevrimdışı) çalıştırıp 1–17 arası bir
                      sayı çıkarır. Küçük/yan sesli yazıları (logo, marka) eler.
  3. `NumberReader` - OCR'ı AYRI thread'de çalıştırır; video akışı donmaz.
                      Sonuçlar `poll()` ile ana döngüye alınır.
  4. `NumberVotes`  - her takip için son okumaları oylar: tek hatalı okuma kimliği
                      değiştirmez, aynı numara birkaç kez görülünce kesinleşir.

OCR kütüphanesi (rapidocr-onnxruntime) yoksa okuyucu devre dışı kalır; sistem
kıyafet rengi ile takibe düşerek çalışmaya devam eder.
"""

import collections
import contextlib
import queue
import re
import threading
import time

import cv2
import numpy as np

MIN_NUMBER = 1
MAX_NUMBER = 17

KP_L_SHOULDER, KP_R_SHOULDER, KP_L_HIP, KP_R_HIP = 5, 6, 11, 12
KP_CONF = 0.3

MIN_CROP_SIDE = 28          # bundan küçük kesitte numara okunamaz
MIN_TEXT_HEIGHT_FRAC = 0.16 # numara kesit yüksekliğinin en az bu kadarı olmalı (logo/yazı elensin)
MIN_OCR_SCORE = 0.55

# OCR'ın sık karıştırdığı karakterler (yalnızca kısa, sayıya benzeyen parçalar için)
_CONFUSABLE = str.maketrans({"l": "1", "I": "1", "|": "1", "i": "1", "O": "0", "o": "0"})


# --------------------------- GÖĞÜS KESİTİ --------------------------- #

def torso_crop(frame, bbox, keypoints):
    """
    Kişinin göğüs/sırt bölgesini (BGR) döndürür; yeterince büyük değilse None.
    İskelet varsa omuz-kalça kutusunu, yoksa kişi kutusunun üst-orta kısmını kullanır.
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    box = None

    if keypoints is not None and len(keypoints) > KP_R_HIP:
        def pts(ids):
            out = []
            for i in ids:
                x, y, c = keypoints[i]
                if c >= KP_CONF:
                    out.append((float(x), float(y)))
            return out

        sh = pts((KP_L_SHOULDER, KP_R_SHOULDER))
        hp = pts((KP_L_HIP, KP_R_HIP))
        if len(sh) == 2:
            sy = sum(p[1] for p in sh) / 2.0
            sxs = [p[0] for p in sh]
            if hp:
                hy = sum(p[1] for p in hp) / len(hp)
                xs = sxs + [p[0] for p in hp]
            else:
                hy = sy + 1.3 * abs(sxs[0] - sxs[1])    # kalça görünmüyorsa omuz genişliğinden tahmin
                xs = sxs
            torso_h = hy - sy
            if torso_h > 8:
                cx = (min(xs) + max(xs)) / 2.0
                half = max((max(xs) - min(xs)) / 2.0 * 1.25, torso_h * 0.45)   # yan dönük çocukta daralmasın
                box = (cx - half, sy - 0.08 * torso_h, cx + half, hy + 0.05 * torso_h)

    if box is None:
        bh, bw = y2 - y1, x2 - x1
        box = (x1 + 0.05 * bw, y1 + 0.15 * bh, x2 - 0.05 * bw, y1 + 0.65 * bh)

    bx1, by1, bx2, by2 = [int(round(v)) for v in box]
    bx1, by1 = max(0, bx1), max(0, by1)
    bx2, by2 = min(w, bx2), min(h, by2)
    if bx2 - bx1 < MIN_CROP_SIDE or by2 - by1 < MIN_CROP_SIDE:
        return None
    return frame[by1:by2, bx1:bx2]


# --------------------------- OCR --------------------------- #

def _parse_number(text):
    """OCR metninden 1–17 arası sayı çıkarır; yoksa None."""
    text = text.strip().replace(" ", "")
    if not text or len(text) > 4:
        return None
    text = text.translate(_CONFUSABLE)
    digits = re.sub(r"\D", "", text)
    if not digits or len(digits) > 2 or len(digits) < len(text) - 1:
        return None                  # metnin çoğu sayı değilse (ör. marka yazısı) yok say
    value = int(digits)
    return value if MIN_NUMBER <= value <= MAX_NUMBER else None


def read_number(engine, crop):
    """
    Kesitten numarayı okur. Döndürür: (sayı | None, güven 0-1).
    En güvenilir ve en büyük harfli aday seçilir.
    """
    if crop is None or crop.size == 0:
        return None, 0.0

    h, w = crop.shape[:2]
    scale = 1.0
    if min(h, w) < 160:                       # küçük kesiti büyüt: OCR küçük rakamlarda zayıflar
        scale = min(3.0, 160.0 / min(h, w))
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        h, w = crop.shape[:2]
    pad = int(0.08 * max(h, w))               # kenara yapışık rakamı da yakalamak için dolgu
    crop = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

    result, _ = engine(crop, use_cls=False)
    if not result:
        return None, 0.0

    best = None
    for box, text, score in result:
        score = float(score)
        if score < MIN_OCR_SCORE:
            continue
        value = _parse_number(text)
        if value is None:
            continue
        ys = [p[1] for p in box]
        text_h = (max(ys) - min(ys)) / float(h + 2 * pad)
        if text_h < MIN_TEXT_HEIGHT_FRAC:
            continue
        rank = (text_h, score)
        if best is None or rank > best[0]:
            best = (rank, value, score)
    if best is None:
        return None, 0.0
    return best[1], best[2]


# --------------------------- ARKA PLAN OKUYUCU --------------------------- #

class NumberReader:
    """OCR'ı ayrı thread'de çalıştırır. request() ile kesit ver, poll() ile sonuçları al."""

    def __init__(self, on_event=None, queue_size=4):
        self.on_event = on_event
        self.ready = False
        self.failed = False
        self._engine = None
        self._q = queue.Queue(maxsize=queue_size)
        self._results = collections.deque()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.last_ms = 0.0
        self._thread = threading.Thread(target=self._run, name="number-reader", daemon=True)
        self._thread.start()

    def _log(self, msg):
        if self.on_event:
            self.on_event(msg)

    @property
    def busy(self):
        return self._q.full()

    def request(self, track_id, crop):
        """Sıra doluysa en eski isteği düşürür (güncel kare daha değerli)."""
        if self.failed:
            return
        item = (track_id, crop.copy(), time.time())
        try:
            self._q.put_nowait(item)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._q.get_nowait()
            with contextlib.suppress(queue.Full):
                self._q.put_nowait(item)

    def poll(self):
        """Biten okumalar: [(track_id, sayı|None, güven, zaman)]"""
        with self._lock:
            out = list(self._results)
            self._results.clear()
        return out

    def stop(self):
        self._stop.set()

    def _run(self):
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._engine = RapidOCR()
            self.ready = True
            self._log("Numara okuyucu hazır (1–17)")
        except Exception as exc:
            self.failed = True
            self._log(f"Numara okuyucu yüklenemedi, kıyafet rengiyle takip sürecek: {exc}")
            return

        while not self._stop.is_set():
            try:
                track_id, crop, t_req = self._q.get(timeout=0.3)
            except queue.Empty:
                continue
            t0 = time.time()
            try:
                number, score = read_number(self._engine, crop)
            except Exception as exc:
                self._log(f"Numara okuma hatası: {exc}")
                continue
            self.last_ms = (time.time() - t0) * 1000.0
            with self._lock:
                self._results.append((track_id, number, score, t_req))


# --------------------------- OYLAMA --------------------------- #

class NumberVotes:
    """
    Bir takibin numarasını son okumaların oylamasıyla belirler.
    - Numara, penceredeki en az `min_votes` okumada aynı değerse kesinleşir.
    - Numaralı bir takip, farklı numarayı `min_votes` kez üst üste görürse değişir.
    - Okuma yok (None) oylamaya girmez ama "denendi" sayılır (`last_try`).
    """

    def __init__(self, window=8, min_votes=2):
        self.window = collections.deque(maxlen=window)
        self.min_votes = min_votes
        self.number = None
        self.strength = 0           # numaranın penceredeki oy sayısı
        self.last_try = 0.0
        self.last_seen = 0.0        # numara en son ne zaman doğrulandı

    def add(self, number, now=None):
        now = time.time() if now is None else now
        self.last_try = now
        if number is None:
            return self.number
        self.window.append(number)

        # Numaralı takip, art arda `min_votes` kez FARKLI bir numara gösteriyorsa (takip
        # başka çocuğa kaymış) eski oyları beklemeden hemen yeni numaraya geç.
        recent = list(self.window)[-self.min_votes:]
        if (self.number is not None and number != self.number
                and len(recent) == self.min_votes and all(r == number for r in recent)):
            self.window = collections.deque(recent, maxlen=self.window.maxlen)
            self.number = number
            self.strength = len(recent)
            self.last_seen = now
            return self.number

        counts = collections.Counter(self.window)
        top, votes = counts.most_common(1)[0]
        if votes >= self.min_votes:
            if top == self.number:
                self.last_seen = now
            elif self.number is None or votes > counts.get(self.number, 0):
                self.number = top
                self.last_seen = now
            self.strength = counts.get(self.number, 0)
        return self.number

    def clear(self):
        self.window.clear()
        self.number = None
        self.strength = 0
