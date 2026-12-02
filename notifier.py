"""
notifier.py
============
Alarm durumunu telefona taşıyan bildirim katmanı.

  AlertDispatcher  - her karede "şu an hangi alarm var?" bilgisini alır;
                     alarm başladığında / bittiğinde / sürerken hatırlatma
                     gerektiğinde bir bildirim (alert) üretir ve kanallara yollar.
  CallbackChannel  - alert'i bir fonksiyona verir (sunucu bunu açık telefon
                     sayfalarına WebSocket ile yayınlamak için kullanır).
  NtfyChannel      - ntfy (https://ntfy.sh ya da kendi sunucun) üzerinden
                     GERÇEK PUSH: telefonda ntfy uygulaması kuruluysa sayfa
                     kapalıyken de bildirim düşer. İsteğe bağlı (varsayılan KAPALI).

Kanallar ayrı bir thread'de çağrılır; ağ yavaşlasa bile video akışı donmaz.

Sonradan FCM / APNs gibi bir kanal eklemek için `send(alert)` metodu olan bir
sınıf yazıp `AlertDispatcher(channels=[...])` içine koymak yeterli.
"""

import json
import queue
import threading
import time
import urllib.request

# alarm nedeni -> (başlık, ayrıntı şablonu). {name} etiket adı, {sec} süre.
REASONS = {
    "missing": ("Çocuk kadraj dışında", "{name} {sec} sn'dir kameranın görüş alanında değil."),
    "fall": ("Düşme alarmı", "{name} {sec} sn'dir yerde hareketsiz."),
    "fight": ("Olası kavga / itiş-kakış", "Kadrajda yoğun temaslı hareket algılandı."),
    "camera": ("Kamera bağlantısı koptu", "İzleme durdu — kamerayı kontrol edin."),
}


def _message(kind, reason, who, sec):
    if kind == "clear":
        return {
            "missing": f"{who} tekrar görüldü.",
            "fall": f"{who} ayağa kalktı.",
            "fight": "Ortam sakinleşti.",
            "camera": "Kamera bağlantısı geri geldi.",
        }.get(reason, "Alarm sona erdi.")
    template = REASONS.get(reason, ("Alarm", "Bir uyarı var."))[1]
    return template.format(name=who, sec=sec)


def build_alert(kind, reason=None, name=None, seconds=None):
    """
    kind:   "start" | "clear" | "test"
    reason: REASONS anahtarı
    Döndürür: {"kind","reason","title","message","message_generic","priority","ts"}
      message          çocuğun adıyla (telefondaki sayfa için)
      message_generic  adsız ("Çocuk ...") — harici push servislerine varsayılan olarak bu gider
    """
    sec = int(seconds or 0)
    if kind == "test":
        text = "Bildirimler çalışıyor."
        return {"kind": "test", "reason": None, "title": "Test bildirimi",
                "message": text, "message_generic": text, "priority": 3, "ts": time.time()}

    title = "Alarm sona erdi" if kind == "clear" else REASONS.get(reason, ("Alarm", ""))[0]
    return {
        "kind": kind, "reason": reason, "title": title,
        "message": _message(kind, reason, name or "Çocuk", sec),
        "message_generic": _message(kind, reason, "Çocuk", sec),
        "priority": 3 if kind == "clear" else 5,
        "ts": time.time(),
    }


# --------------------------- KANALLAR --------------------------- #

class CallbackChannel:
    name = "telefon-sayfasi"

    def __init__(self, fn):
        self._fn = fn

    def send(self, alert):
        self._fn(alert)


class NtfyChannel:
    """
    ntfy'ye JSON ile yayın yapar (JSON, Türkçe karakterleri başlıkta bozmaz).
    Konu (topic) tahmin edilemez uzun bir değer olmalı: ntfy.sh'de konuyu
    bilen herkes bildirimleri okuyabilir. Kendi ntfy sunucunu da verebilirsin.
    """
    name = "ntfy"

    def __init__(self, topic, server="https://ntfy.sh", token=None, timeout=8.0,
                 include_name=False):
        self.include_name = include_name   # False: bildirimde çocuğun adı geçmez
        self.topic = topic
        self.server = server.rstrip("/")
        self.token = token
        self.timeout = timeout

    def send(self, alert):
        tags = {"start": ["rotating_light"], "clear": ["white_check_mark"],
                "test": ["bell"]}.get(alert["kind"], [])
        body = {
            "topic": self.topic,
            "title": alert["title"],
            "message": alert["message"] if self.include_name else alert["message_generic"],
            "priority": alert.get("priority", 3),
            "tags": tags,
        }
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self.server, data=json.dumps(body).encode("utf-8"),
            headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            resp.read()


# --------------------------- DAĞITICI --------------------------- #

class AlertDispatcher:
    """
    update(reason, ...) her karede çağrılır. reason: None | "missing" | "fall" |
    "fight" | "camera".

      - Alarm başlayınca            -> "start"  (acil)
      - Aynı alarm sürüyorsa        -> REMIND_SECONDS'te bir "start" hatırlatma
      - Alarm bitince               -> "clear"  (yalnızca start gönderildiyse)
      - Çok hızlı tekrar eden aynı alarm (titreşim) COOLDOWN_SECONDS içinde
        tekrar bildirim üretmez; ama alarm gerçekten sürüyorsa hatırlatma yine gelir.
    """

    COOLDOWN_SECONDS = 10.0
    REMIND_SECONDS = 60.0

    def __init__(self, channels, on_event=None, cooldown=None, remind=None):
        self.channels = list(channels)
        self.on_event = on_event
        self.cooldown = self.COOLDOWN_SECONDS if cooldown is None else cooldown
        self.remind = self.REMIND_SECONDS if remind is None else remind

        self._active = None          # şu an aktif alarm nedeni
        self._announced = False      # aktif alarm için "start" gönderildi mi
        self._last_start = {}        # reason -> en son start zamanı
        self._last_notify = 0.0      # aktif alarm için son bildirim zamanı
        self._q = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _log(self, msg):
        if self.on_event:
            self.on_event(msg)

    def update(self, reason, name=None, seconds=None, now=None):
        now = time.time() if now is None else now

        if reason == self._active:
            if reason is None:
                return
            if not self._announced:
                # cooldown yüzünden bastırılmıştı; alarm sürüyorsa süre dolunca yine de bildir
                if now - self._last_start.get(reason, -1e9) >= self.cooldown:
                    self._last_start[reason] = now
                    self._last_notify = now
                    self._announced = True
                    self.send(build_alert("start", reason, name, seconds))
            elif now - self._last_notify >= self.remind:
                self._last_notify = now
                self.send(build_alert("start", reason, name, seconds))
            return

        previous, was_announced = self._active, self._announced
        self._active = reason
        self._announced = False

        # "clear" yalnızca alarm tamamen bittiğinde; neden değişiyorsa (örn. kayıp ->
        # kamera koptu) yeni "start" zaten durumu günceller, yanlış "çözüldü" gitmesin.
        if previous is not None and was_announced and reason is None:
            self.send(build_alert("clear", previous, name, seconds))

        if reason is not None:
            if now - self._last_start.get(reason, -1e9) >= self.cooldown:
                self._last_start[reason] = now
                self._last_notify = now
                self._announced = True
                self.send(build_alert("start", reason, name, seconds))

    def send(self, alert):
        """Bildirimi sıraya koyar (kanallar ayrı thread'de çağrılır)."""
        self._q.put(alert)

    def send_test(self):
        self.send(build_alert("test"))

    def _worker(self):
        while not self._stop.is_set():
            try:
                alert = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            for ch in self.channels:
                try:
                    ch.send(alert)
                except Exception as exc:  # bir kanal çökerse diğerleri etkilenmesin
                    self._log(f"Bildirim kanalı '{ch.name}' hata verdi: {exc}")

    def close(self):
        # kuyrukta bekleyen son bildirimleri göndermek için kısa süre tanı
        deadline = time.time() + 3.0
        while not self._q.empty() and time.time() < deadline:
            time.sleep(0.05)
        self._stop.set()
