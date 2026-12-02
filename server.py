"""
server.py
==========
Çocuk Oyun Alanı — telefona canlı yayın + bildirim sunucusu (çoklu aile).

PC (kamera + model) burada çalışır. Birçok aile aynı oyun alanı sunucusuna kendi
telefonundan bağlanır; her aile kendi çocuk(lar)ını etiketler ve YALNIZCA kendi
çocuğunun alarmını alır.

  Güvenlik kamerası ──► SafetyMonitor (YOLOv8-pose + takip + yaka numarası 1-17 okuma
                       │                + düşme / kadraj dışı / kavga)
                       ├──► GET /stream.mjpg?cid=…  aileye özel canlı yayın (kutu + iskelet)
                       ├──► WS  /ws?cid=…           aileye özel durum, olay, alarm, komutlar
                       └──► çocuk başına AlertDispatcher ──► o ailenin telefonu (WebSocket)
                                                         └─► ntfy push (opsiyonel)

Kimlik: çocuğun göğsündeki/sırtındaki numara (1-17) okunur; numara görünmüyorsa
kıyafet rengi + beden oranına düşülür. Aile çocuğu (a) görüntüde dokunarak ya da
(b) numarasını girerek kaydeder; çocuk kadraja girince numarasından otomatik bağlanır.

GİZLİLİK: görüntü hiçbir yere KAYDEDİLMEZ; kareler yalnızca bellekte işlenir ve
yayınlanır. Diskte yalnızca aile/çocuk kayıtları (ad, numara, görünüm imzası) durur
(`state.json`) ve aile "Takibi bitir" deyince silinir.

ÇALIŞTIRMA
    python server.py                      # PC kamerası (index 0)
    python server.py --source video.mp4   # kamera yoksa video dosyasıyla demo
    python server.py --source rtsp://...  # IP kamera
    python server.py --sessiz             # PC'de bip çalma (sadece telefonlara bildir)

Güvenlik: yayın, ilk çalıştırmada üretilen rastgele bir erişim anahtarı ister
(QR koddaki bağlantıda gömülü). Anahtar `server_config.json` içindedir.
"""

import argparse
import asyncio
import collections
import contextlib
import io
import json
import os
import queue
import re
import secrets
import socket
import sys
import threading
import time
import webbrowser

import cv2
import numpy as np

from tracking_core import SafetyMonitor, DEFAULT_MISSING_ALARM_SECONDS, DEFAULT_GROUND_ALARM_SECONDS
from overlay import Person, draw_family_view, draw_timestamp
from notifier import AlertDispatcher, CallbackChannel, NtfyChannel
from number_reader import MIN_NUMBER, MAX_NUMBER

APP_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(APP_DIR, "web")
CONFIG_PATH = os.path.join(APP_DIR, "server_config.json")
STATE_PATH = os.path.join(APP_DIR, "state.json")

FRAME_MAX_WIDTH = 960
JPEG_QUALITY = 72
STATUS_PUSH_INTERVAL = 0.2          # telefonlara durum yayını en sık 5 Hz
STATE_SAVE_INTERVAL = 30.0          # görünür çocukların imzasını diske yenileme aralığı
CAMERA_RETRY_SECONDS = 2.0
MAX_FAMILIES = 60
MAX_CHILDREN_PER_FAMILY = 4
CID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
ALLOWED_COMMANDS = {"tag", "tag_number", "untag", "rename", "settings", "checkout", "test_alert"}

DEFAULT_CONFIG = {
    "access_key": None,
    "port": 8765,
    "camera_offline_alarm_seconds": 8,
    # Yeni ailelerin başlangıç ayarları (aile kendi telefonundan değiştirir)
    "settings": {
        "missing_seconds": DEFAULT_MISSING_ALARM_SECONDS,
        "ground_seconds": DEFAULT_GROUND_ALARM_SECONDS,
        "fight_alerts": True,
    },
    # Oyun alanı geneli (aileler değiştiremez)
    "fight_enabled": True,
    "fight_sensitivity": 5,         # 1 (katı) … 10 (hassas)
    # Telefona GERÇEK push (uygulama kapalıyken de). Varsayılan KAPALI: açılınca
    # bildirim metni ntfy sunucusuna gönderilir. Her aile için ayrı konu üretilir:
    # "<topic>-<aileye özel kod>". Taban konu tahmin edilemez olmalı.
    "ntfy": {
        "enabled": False,
        "server": "https://ntfy.sh",
        "topic": "",
        "token": "",
        "include_name": False,      # True: bildirimde çocuğun adı da geçer
    },
}


# --------------------------- AYARLAR / KALICI VERİ --------------------------- #

def _merge(defaults, loaded):
    out = {}
    for k, v in defaults.items():
        if isinstance(v, dict):
            out[k] = _merge(v, loaded.get(k, {}) if isinstance(loaded.get(k), dict) else {})
        else:
            out[k] = loaded.get(k, v)
    return out


def load_config(path=CONFIG_PATH):
    loaded = {}
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                loaded = json.load(f)
        except Exception:
            loaded = {}
    cfg = _merge(DEFAULT_CONFIG, loaded)
    if not cfg["access_key"]:
        cfg["access_key"] = secrets.token_urlsafe(12)
        save_config(cfg, path)
    elif not os.path.exists(path):
        save_config(cfg, path)
    return cfg


def _atomic_write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def save_config(cfg, path=CONFIG_PATH):
    _atomic_write_json(path, cfg)


def clamp(value, lo, hi, cast=int):
    try:
        return max(lo, min(hi, cast(value)))
    except (TypeError, ValueError):
        return lo


def clean_name(name):
    if not isinstance(name, str):
        return None
    name = "".join(ch for ch in name if ch.isprintable()).strip()[:24]
    return name or None


def parse_number(value):
    """Yaka numarası (1-17). Boş/None -> None; geçersizse ValueError."""
    if value is None or value == "":
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValueError("Numara sayı olmalı")
    if not MIN_NUMBER <= number <= MAX_NUMBER:
        raise ValueError(f"Numara {MIN_NUMBER}-{MAX_NUMBER} arasında olmalı")
    return number


def sensitivity_to_threshold(value):
    """1 (katı) … 10 (hassas) -> ajitasyon eşiği (masaüstü uygulamasıyla aynı eşleme)."""
    return 2.9 - 0.2 * value


def find_free_port(start, host="0.0.0.0"):
    """
    `start`'tan başlayarak hem tüm arayüzlerde hem 127.0.0.1'de boş olan ilk portu
    döndürür. (Windows'ta başka bir uygulama sadece 127.0.0.1:PORT'u tutuyorsa
    `localhost` ona gider; o yüzden iki adres de kontrol edilir.)
    """
    for port in range(start, start + 50):
        ok = True
        for addr in (host, "127.0.0.1"):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.bind((addr, port))
            except OSError:
                ok = False
            finally:
                sock.close()
        if ok:
            return port
    raise RuntimeError(f"{start}-{start + 49} arasında boş port bulunamadı")


def lan_ip():
    """Telefonun bağlanacağı PC adresi (paket göndermez, sadece rota seçtirir)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def phone_url(cfg, port, host=None):
    return f"http://{host or lan_ip()}:{port}/?key={cfg['access_key']}"


# --------------------------- AİLE KAYDI --------------------------- #

class Family:
    """Bir telefon/aile: kendi çocukları, kendi süreleri, kendi olay günlüğü."""

    def __init__(self, fid, settings, token=None):
        self.id = fid
        self.token = token or secrets.token_hex(4)       # ntfy konusu için aileye özel kod
        self.settings = dict(settings)
        self.child_ids = []
        self.next_k = 1
        self.events = collections.deque(maxlen=120)

    def new_child_id(self):
        cid = f"{self.id[:8]}-{self.next_k}"
        self.next_k += 1
        return cid


# --------------------------- ANA SERVİS (KAMERA THREAD'İ) --------------------------- #

class MonitorService:
    """Kamera + model + çoklu aile + alarm + bildirim. Kendi thread'inde çalışır."""

    def __init__(self, cfg, source=0, sound=True, state_path=STATE_PATH, config_path=CONFIG_PATH):
        self.cfg = cfg
        self.source = source
        self.state_path = state_path
        self.config_path = config_path
        # Sunucu (create_app) atar: thread-safe WebSocket yayını
        self.send_family = lambda fid, msg: None
        self.send_all = lambda msg: None

        self.monitor = SafetyMonitor(
            fight_enabled=cfg["fight_enabled"],
            sound_enabled=sound,
            numbers_enabled=True,
        )
        self.monitor.set_fight_sensitivity(sensitivity_to_threshold(cfg["fight_sensitivity"]))
        self.monitor.on_event = lambda msg: self.log_event(msg, scope="console")
        self.monitor.on_child_event = self._on_child_event

        ntfy = cfg["ntfy"]
        self.ntfy_active = bool(ntfy["enabled"] and ntfy["topic"])

        self.families = {}                  # fid -> Family
        self._dispatchers = {}              # child_id -> AlertDispatcher
        self._child_family = {}             # child_id -> fid
        self._lock = threading.RLock()
        self._payloads = {}                 # fid -> son durum paketi
        self._public = {"camera_ok": False, "camera_down_for": 0.0, "fps": 0.0,
                        "persons": 0, "numbers_ready": False}

        self._commands = queue.Queue()
        self._stop = threading.Event()
        self._thread = None
        self._cond = threading.Condition()
        self._seq = 0
        self._snapshot = None               # (seq, ham kare, kişiler, çocuk durumları)
        self._render_cache = {}             # fid|None -> (seq, jpeg)
        self._render_lock = threading.Lock()
        self._frame_times = collections.deque(maxlen=30)

        self.camera_ok = False
        self._camera_down_since = time.time()
        self._last_status = None
        self._child_status = {}
        self._last_push = 0.0
        self._last_state_save = 0.0
        self._fatal = None

    # ---- dış arayüz ---- #
    def start(self):
        self._thread = threading.Thread(target=self._run, name="monitor", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=8)
        self._save_state()
        for disp in list(self._dispatchers.values()):
            disp.close()
        self.monitor.shutdown()

    def ensure_family(self, fid):
        with self._lock:
            fam = self.families.get(fid)
            if fam is None:
                if len(self.families) >= MAX_FAMILIES:       # çocuğu olmayan boş kayıtları temizle
                    for key in [k for k, f in self.families.items() if not f.child_ids]:
                        del self.families[key]
                        self._payloads.pop(key, None)
                    if len(self.families) >= MAX_FAMILIES:
                        return None
                fam = Family(fid, self.cfg["settings"])
                self.families[fid] = fam
            return fam

    def submit(self, fid, command):
        if isinstance(command, dict) and command.get("cmd") in ALLOWED_COMMANDS:
            command = dict(command)
            command["fid"] = fid          # istemci başka ailenin adına komut veremez
            self._commands.put(command)

    def seq(self):
        with self._cond:
            return self._seq

    def status(self, fid):
        payload = self._payloads.get(fid)
        if payload is not None:
            return payload
        fam = self.ensure_family(fid)
        return self._empty_payload(fam)

    def hello(self, fid):
        fam = self.ensure_family(fid)
        if fam is None:
            return None
        return {"type": "hello", "status": self.status(fid), "events": list(fam.events)[-60:]}

    def log_event(self, message, scope="console", family=None):
        """scope: "console" (yalnız PC) | "all" (tüm aileler) | "family" (family verilen aile)."""
        entry = {"ts": time.strftime("%H:%M:%S"), "text": message}
        print(f"[{entry['ts']}] {('[' + family.id[:6] + '] ') if family else ''}{message}", flush=True)
        if scope == "all":
            self.send_all({"type": "event", **entry})
        elif scope == "family" and family is not None:
            family.events.append(entry)
            self.send_family(family.id, {"type": "event", **entry})

    def toast(self, fid, level, text):
        self.send_family(fid, {"type": "toast", "level": level, "text": text})

    def _on_child_event(self, child, message):
        fam = self.families.get(child.owner)
        label = child.target.name or (f"#{child.target.number}" if child.target.number else "Çocuk")
        self.log_event(f"{label}: {message}", scope="family", family=fam)

    # ---- kalıcı durum (yalnız aile/çocuk kayıtları; görüntü ASLA) ---- #
    def _save_state(self):
        data = {"families": {}}
        with self._lock:
            for fam in self.families.values():
                kids = []
                for cid in fam.child_ids:
                    child = self.monitor.children.get(cid)
                    if child is None:
                        continue
                    t = child.target
                    if t.target_id is None and not t.armed:
                        continue
                    rec = {"id": cid, "name": t.name, "number": t.number, "hist": None, "shape_ratio": None}
                    sig = t.signature()
                    if sig is not None:
                        rec["hist"] = np.asarray(sig[0], dtype=np.float32).tolist()
                        rec["shape_ratio"] = float(sig[1])
                    kids.append(rec)
                if kids:
                    data["families"][fam.id] = {"token": fam.token, "settings": fam.settings,
                                                "next_k": fam.next_k, "children": kids}
        try:
            if data["families"]:
                _atomic_write_json(self.state_path, data)
            else:
                with contextlib.suppress(OSError):
                    os.remove(self.state_path)
        except OSError as exc:
            self.log_event(f"Durum kaydedilemedi: {exc}")

    def _restore_state(self):
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            self.log_event(f"Kayıtlı durum okunamadı, yok sayıldı: {exc}")
            return
        restored = 0
        for fid, rec in data.get("families", {}).items():
            if not CID_RE.match(fid):
                continue
            fam = self.ensure_family(fid)
            if fam is None:
                continue
            fam.token = rec.get("token") or fam.token
            fam.settings.update({k: v for k, v in rec.get("settings", {}).items() if k in fam.settings})
            fam.next_k = int(rec.get("next_k", 1))
            for kid in rec.get("children", []):
                try:
                    hist = ratio = None
                    if kid.get("hist") is not None:
                        hist = np.asarray(kid["hist"], dtype=np.float32)
                        if hist.shape != (30, 32):
                            raise ValueError("beklenmeyen imza boyutu")
                        ratio = float(kid["shape_ratio"])
                    child = self._create_child(fam, kid["id"])
                    child.target.arm(hist, ratio, clean_name(kid.get("name")), parse_number(kid.get("number")))
                    restored += 1
                except Exception as exc:
                    self.log_event(f"Kayıtlı bir çocuk okunamadı, yok sayıldı: {exc}")
        if restored:
            self.log_event(f"{restored} kayıtlı çocuk yüklendi, sahnede aranıyor")

    # ---- çocuk yönetimi ---- #
    def _create_child(self, fam, child_id=None):
        child_id = child_id or fam.new_child_id()
        child = self.monitor.add_child(
            child_id, owner=fam.id,
            missing_seconds=fam.settings["missing_seconds"],
            ground_seconds=fam.settings["ground_seconds"])
        with self._lock:
            fam.child_ids.append(child_id)
            self._child_family[child_id] = fam.id

        channels = [CallbackChannel(
            lambda alert, fid=fam.id, cid=child_id:
            self.send_family(fid, {"type": "alert", "child_id": cid, **alert}))]
        if self.ntfy_active:
            n = self.cfg["ntfy"]
            channels.append(NtfyChannel(f"{n['topic']}-{fam.token}", n["server"], n["token"] or None,
                                        include_name=bool(n["include_name"])))
        self._dispatchers[child_id] = AlertDispatcher(channels, on_event=self.log_event)
        return child

    def _remove_child(self, fam, child_id):
        self.monitor.remove_child(child_id)
        with self._lock:
            if child_id in fam.child_ids:
                fam.child_ids.remove(child_id)
            self._child_family.pop(child_id, None)
        self._child_status.pop(child_id, None)
        disp = self._dispatchers.pop(child_id, None)
        if disp is not None:
            disp.close()

    def _resolve_child(self, fam, child_id):
        """Var olan çocuğu döndürür ya da (sınır içinde) yenisini oluşturur: (child, yeni_mi)."""
        if child_id and child_id in fam.child_ids:
            return self.monitor.children[child_id], False
        if len(fam.child_ids) >= MAX_CHILDREN_PER_FAMILY:
            return None, False
        return self._create_child(fam), True

    # ---- komutlar (kamera thread'inde işlenir) ---- #
    RESULT_TEXT = {
        "nobody": "Dokunduğun noktada kimse bulunamadı. Çocuğun üzerine dokun.",
        "claimed": "Bu çocuk başka bir aile tarafından zaten etiketlenmiş.",
        "number_taken": "{value} numaralı çocuk başka bir ailede kayıtlı.",
        "number_mismatch": "Dokunduğun çocuğun yakasında {value} numarası görünüyor, sen farklı bir numara girdin.",
    }

    def _handle_command(self, cmd, frame_shape):
        kind, fid = cmd["cmd"], cmd["fid"]
        fam = self.ensure_family(fid)
        if fam is None:
            return
        try:
            if kind in ("tag", "tag_number"):
                self._cmd_tag(fam, cmd, frame_shape, by_number=(kind == "tag_number"))
            elif kind == "untag":
                cid = cmd.get("child_id")
                if cid in fam.child_ids:
                    self._remove_child(fam, cid)
                    self.toast(fid, "ok", "Etiket kaldırıldı")
            elif kind == "rename":
                cid = cmd.get("child_id")
                if cid in fam.child_ids:
                    self.monitor.children[cid].target.name = clean_name(cmd.get("name"))
            elif kind == "settings":
                self._apply_settings(fam, cmd)
            elif kind == "checkout":
                for cid in list(fam.child_ids):
                    self._remove_child(fam, cid)
                fam.settings = dict(self.cfg["settings"])      # varsayılana dön
                fam.events.clear()
                fam.token = secrets.token_hex(4)               # eski ntfy konusu geçersiz olsun
                self.toast(fid, "ok", "Takip sona erdi, kayıtlarınız silindi. İyi günler!")
                self.log_event("Aile çıkış yaptı, kayıtları silindi", scope="console")
            elif kind == "test_alert":
                for cid in fam.child_ids[:1] or []:
                    self._dispatchers[cid].send_test()
                if not fam.child_ids:
                    self.toast(fid, "warn", "Önce bir çocuğu etiketleyin.")
            self._save_state()
        except ValueError as exc:
            self.toast(fid, "warn", str(exc))
        except Exception as exc:
            self.log_event(f"Komut hatası ({kind}): {exc}")

    def _cmd_tag(self, fam, cmd, frame_shape, by_number):
        number = parse_number(cmd.get("number"))
        name = clean_name(cmd.get("name"))
        if by_number and number is None:
            raise ValueError("Numara girin (1-17).")
        child, created = self._resolve_child(fam, cmd.get("child_id"))
        if child is None:
            raise ValueError(f"En fazla {MAX_CHILDREN_PER_FAMILY} çocuk etiketlenebilir.")

        if by_number:
            result, value = self.monitor.arm_child_number(child.child_id, number, name=name), number
        else:
            if "x" not in cmd or "y" not in cmd:
                if created:
                    self._remove_child(fam, child.child_id)
                return
            h, w = frame_shape[:2]
            x = clamp(cmd.get("x"), 0.0, 1.0, float) * w
            y = clamp(cmd.get("y"), 0.0, 1.0, float) * h
            result, value = self.monitor.tag_child_at(child.child_id, x, y, name=name, number=number)

        if result != "ok":
            if created:
                self._remove_child(fam, child.child_id)
            self.toast(fam.id, "warn", self.RESULT_TEXT.get(result, "Etiketlenemedi").format(value=value))
            return
        label = child.target.name or (f"{child.target.number} numaralı çocuk" if child.target.number else "çocuk")
        self.log_event(f"Etiketlendi: {label}", scope="family", family=fam)

    def _apply_settings(self, fam, d):
        s = fam.settings
        if "missing_seconds" in d:
            s["missing_seconds"] = clamp(d["missing_seconds"], 3, 120)
        if "ground_seconds" in d:
            s["ground_seconds"] = clamp(d["ground_seconds"], 5, 300)
        if "fight_alerts" in d:
            s["fight_alerts"] = bool(d["fight_alerts"])
        for cid in fam.child_ids:
            child = self.monitor.children.get(cid)
            if child is not None:
                child.target.missing_alarm_seconds = s["missing_seconds"]
                child.fall.ground_seconds = s["ground_seconds"]
        self.log_event("Ayarlar güncellendi", scope="family", family=fam)

    # ---- durum paketleri ---- #
    def _empty_payload(self, fam):
        s = fam.settings if fam is not None else self.cfg["settings"]
        return {"type": "status", "ts": time.time(), **self._public, "children": [],
                "taken": [], "visible": [], "settings": dict(s),
                "alarm": {"active": False, "reason": None, "child_id": None},
                "ntfy": {"enabled": self.ntfy_active, "topic": None}, "max_children": MAX_CHILDREN_PER_FAMILY}

    def _family_reason(self, fam, child_id, status, now):
        """Bu çocuk için aktif alarm nedeni (kamera kopukluğu dahil)."""
        down_for = 0.0 if self.camera_ok else now - self._camera_down_since
        if not self.camera_ok and down_for >= self.cfg["camera_offline_alarm_seconds"]:
            return ("camera" if fam.child_ids and fam.child_ids[0] == child_id else None), down_for
        reason = status.get("alarm_reason") if status else None
        if reason == "fight" and not fam.settings["fight_alerts"]:
            reason = None
        return reason, down_for

    def _build_payloads(self, people):
        now = time.time()
        with self._lock:
            families = list(self.families.values())
        visible = sorted({p.number for p in people if p.number is not None})
        numbers_by_owner = {}
        for child in list(self.monitor.children.values()):
            if child.target.number is not None:
                numbers_by_owner.setdefault(child.owner, set()).add(child.target.number)

        for fam in families:
            kids = []
            summary = {"active": False, "reason": None, "child_id": None}
            for cid in list(fam.child_ids):
                child = self.monitor.children.get(cid)
                if child is None:
                    continue
                st = self._child_status.get(cid)
                reason, down_for = self._family_reason(fam, cid, st, now)
                t = child.target
                state = st["state"] if st else ("searching" if t.armed else "present")
                kid = {
                    "id": cid, "name": t.name, "number": t.number, "state": state,
                    "missing_elapsed": round(st["missing_elapsed"], 1) if st else 0.0,
                    "missing_limit": t.missing_alarm_seconds,
                    "fall_state": st["fall_state"] if st else "upright",
                    "on_ground": round(st["on_ground"], 1) if st else 0.0,
                    "ground_limit": child.fall.ground_seconds,
                    "alarm": reason,
                }
                kids.append(kid)
                if reason and not summary["active"]:
                    summary = {"active": True, "reason": reason, "child_id": cid}

                # bildirim: bu çocuğun alarm durumunu dağıtıcıya ver
                seconds = {"missing": kid["missing_elapsed"], "fall": kid["on_ground"],
                           "camera": down_for}.get(reason)
                label = t.name or (f"{t.number} numaralı çocuk" if t.number else None)
                disp = self._dispatchers.get(cid)
                if disp is not None:
                    disp.update(reason, name=label, seconds=seconds)

            others = set()
            for owner, nums in numbers_by_owner.items():
                if owner != fam.id:
                    others |= nums
            payload = {
                "type": "status", "ts": now, **self._public,
                "children": kids,
                "taken": sorted(others),
                "visible": visible,
                "settings": dict(fam.settings),
                "alarm": summary,
                "ntfy": {"enabled": self.ntfy_active,
                         "topic": (f"{self.cfg['ntfy']['topic']}-{fam.token}" if self.ntfy_active else None)},
                "max_children": MAX_CHILDREN_PER_FAMILY,
            }
            self._payloads[fam.id] = payload
        return families

    def _publish(self, people, force=False):
        now = time.time()
        down_for = 0.0 if self.camera_ok else now - self._camera_down_since
        self._public = {
            "camera_ok": self.camera_ok, "camera_down_for": round(down_for, 1),
            "fps": round(self._fps(), 1), "persons": len(people),
            "numbers_ready": bool(self.monitor.number_reader is not None and self.monitor.number_reader.ready),
        }
        families = self._build_payloads(people)
        if force or now - self._last_push >= STATUS_PUSH_INTERVAL:
            self._last_push = now
            for fam in families:
                self.send_family(fam.id, self._payloads[fam.id])

    def _fps(self):
        if len(self._frame_times) < 2:
            return 0.0
        span = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / span if span > 0 else 0.0

    # ---- aileye özel görüntü ---- #
    def jpeg_for(self, fid):
        """
        Bu aile için işlenmiş kare (JPEG). Aynı kare tekrar istenirse önbellekten döner.
        fid=None: tarafsız görünüm (kimsenin çocuğu vurgulanmaz).
        """
        with self._render_lock:
            snap = self._snapshot
            if snap is None:
                return None
            seq, raw, people, children, fighters = snap
            cached = self._render_cache.get(fid)
            if cached is not None and cached[0] == seq:
                return cached[1]

            mine, alarm = {}, None
            fam = self.families.get(fid) if fid else None
            for c in children:
                if fam is None or c["owner"] != fid:
                    continue
                if c["track_id"] is not None:
                    mine[c["track_id"]] = c["name"] or ""
                reason = c["alarm_reason"]
                if reason == "fight" and not fam.settings["fight_alerts"]:
                    reason = None
                alarm = alarm or reason

            frame = raw.copy()
            draw_family_view(frame, people, mine, alarm)
            draw_timestamp(frame)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if not ok:
                return None
            jpeg = buf.tobytes()
            self._render_cache[fid] = (seq, jpeg)
            return jpeg

    # ---- kamera ---- #
    def _open_source(self):
        src = self.source
        if isinstance(src, int):
            cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(src)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_MAX_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
        else:
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            cap.release()
            return None
        self._is_file = (not isinstance(src, int)) and os.path.isfile(str(src))
        if self._is_file:
            self._file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            self._file_t0 = time.time()
            self._file_idx = 0
        return cap

    def _pace_file(self, cap):
        """Dosya kaynağını gerçek zamanlı oynatır (işlem yavaşsa kare atlar)."""
        due = int((time.time() - self._file_t0) * self._file_fps)
        behind = due - self._file_idx
        if behind > 1:
            for _ in range(behind - 1):
                if not cap.grab():
                    break
                self._file_idx += 1
        elif behind < 0:
            time.sleep(min(0.2, -behind / self._file_fps))

    def _read(self, cap):
        if self._is_file:
            self._pace_file(cap)
        ok, frame = cap.read()
        if self._is_file:
            if not ok:  # dosya bitti -> başa sar (demo döngüsü)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self._file_t0, self._file_idx = time.time(), 0
                ok, frame = cap.read()
            self._file_idx += 1
        return ok, frame

    def _set_camera(self, ok):
        if ok == self.camera_ok:
            return
        self.camera_ok = ok
        if ok:
            self.log_event("Kamera bağlandı", scope="all")
        else:
            self._camera_down_since = time.time()
            self.log_event("Kamera bağlantısı kesildi", scope="all")

    def _run(self):
        try:
            self.log_event("Model yükleniyor (ilk seferde biraz sürebilir)...")
            self.monitor.load_model()
            self._restore_state()
        except Exception as exc:
            self._fatal = f"Model yüklenemedi: {exc}"
            self.log_event(f"HATA: {self._fatal}")
            return

        cap = None
        try:
            while not self._stop.is_set():
                if cap is None:
                    cap = self._open_source()
                    if cap is None:
                        self._set_camera(False)
                        self._publish([], force=True)
                        self._stop.wait(CAMERA_RETRY_SECONDS)
                        continue
                    self._set_camera(True)

                ok, frame = self._read(cap)
                if not ok or frame is None:
                    cap.release()
                    cap = None
                    self._set_camera(False)
                    self._publish([], force=True)
                    continue

                if frame.shape[1] > FRAME_MAX_WIDTH:
                    scale = FRAME_MAX_WIDTH / frame.shape[1]
                    frame = cv2.resize(frame, (FRAME_MAX_WIDTH, int(frame.shape[0] * scale)))

                while True:
                    try:
                        cmd = self._commands.get_nowait()
                    except queue.Empty:
                        break
                    self._handle_command(cmd, frame.shape)

                status = self.monitor.process(frame)
                self._last_status = status
                self._child_status = {c["child_id"]: c for c in status["children"]}
                self._frame_times.append(time.time())

                people = [Person(t.track_id, tuple(t.bbox), t.keypoints, t.number)
                          for t in self.monitor.tracker.tracks.values() if t.lost_frames == 0]
                with self._cond:
                    self._seq += 1
                    self._snapshot = (self._seq, frame, people, status["children"],
                                      status["fighting_pairs"])
                    self._cond.notify_all()

                if time.time() - self._last_state_save >= STATE_SAVE_INTERVAL:
                    self._save_state()
                    self._last_state_save = time.time()

                self._publish(people)
        except Exception as exc:
            self._fatal = f"Beklenmeyen hata: {exc}"
            self.log_event(f"HATA: {self._fatal}")
        finally:
            if cap is not None:
                cap.release()


# --------------------------- WEB SUNUCUSU --------------------------- #

def create_app(service, cfg):
    from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect, Request
    from fastapi.responses import FileResponse, StreamingResponse, Response, JSONResponse

    class Hub:
        def __init__(self):
            self.clients = {}      # ws -> fid
            self.loop = None

        async def _send(self, targets, msg):
            text = json.dumps(msg, ensure_ascii=False)
            for ws in targets:
                try:
                    await asyncio.wait_for(ws.send_text(text), timeout=2.0)
                except Exception:
                    self.clients.pop(ws, None)

        def to_family(self, fid, msg):
            targets = [ws for ws, f in list(self.clients.items()) if f == fid]
            if targets and self.loop is not None:
                asyncio.run_coroutine_threadsafe(self._send(targets, msg), self.loop)

        def to_all(self, msg):
            targets = list(self.clients.keys())
            if targets and self.loop is not None:
                asyncio.run_coroutine_threadsafe(self._send(targets, msg), self.loop)

    hub = Hub()
    service.send_family = hub.to_family
    service.send_all = hub.to_all

    @contextlib.asynccontextmanager
    async def lifespan(app):
        hub.loop = asyncio.get_running_loop()
        service.start()
        yield
        service.stop()

    app = FastAPI(title="Oyun Alanı İzleme", lifespan=lifespan, docs_url=None, redoc_url=None)

    def key_ok(key):
        return secrets.compare_digest(str(key or "").encode(), cfg["access_key"].encode())

    def require_key(key):
        if not key_ok(key):
            raise HTTPException(status_code=401, detail="Geçersiz erişim anahtarı")

    def valid_cid(cid):
        return bool(cid) and bool(CID_RE.match(cid))

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB_DIR, "index.html"), headers={"Cache-Control": "no-store"})

    @app.get("/stream.mjpg")
    async def stream(request: Request, key: str = Query(""), cid: str = Query("")):
        require_key(key)
        fid = cid if valid_cid(cid) else None

        async def gen():
            last = -1
            while True:
                if await request.is_disconnected():
                    break
                seq = service.seq()
                if seq != last:
                    jpeg = await asyncio.to_thread(service.jpeg_for, fid)
                    if jpeg is not None:
                        last = seq
                        yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                               + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                await asyncio.sleep(0.03)

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.get("/snapshot.jpg")
    async def snapshot(key: str = Query(""), cid: str = Query("")):
        require_key(key)
        jpeg = await asyncio.to_thread(service.jpeg_for, cid if valid_cid(cid) else None)
        if jpeg is None:
            raise HTTPException(status_code=503, detail="Henüz görüntü yok")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/status")
    def api_status(key: str = Query(""), cid: str = Query("")):
        require_key(key)
        if not valid_cid(cid):
            raise HTTPException(status_code=400, detail="cid gerekli")
        return JSONResponse(service.status(cid))

    @app.get("/qr.svg")
    def qr(request: Request, key: str = Query("")):
        require_key(key)
        import qrcode
        import qrcode.image.svg
        port = request.url.port or cfg["port"]
        img = qrcode.make(phone_url(cfg, port), image_factory=qrcode.image.svg.SvgPathImage, box_size=10)
        buf = io.BytesIO()
        img.save(buf)
        return Response(buf.getvalue(), media_type="image/svg+xml")

    @app.get("/api/pairing")
    def pairing(request: Request, key: str = Query("")):
        require_key(key)
        port = request.url.port or cfg["port"]
        return {"url": phone_url(cfg, port)}

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket):
        cid = ws.query_params.get("cid", "")
        if not key_ok(ws.query_params.get("key", "")):
            await ws.close(code=4401)
            return
        if not valid_cid(cid):
            await ws.close(code=4400)
            return
        hello = service.hello(cid)
        if hello is None:
            await ws.close(code=4429)       # aile sınırı doldu
            return
        await ws.accept()
        hub.clients[ws] = cid
        try:
            await ws.send_text(json.dumps(hello, ensure_ascii=False))
            while True:
                text = await ws.receive_text()
                try:
                    msg = json.loads(text)
                except ValueError:
                    continue
                service.submit(cid, msg)
        except WebSocketDisconnect:
            pass
        finally:
            hub.clients.pop(ws, None)

    return app


# --------------------------- GİRİŞ NOKTASI --------------------------- #

def parse_source(text):
    return int(text) if str(text).isdigit() else text


def print_banner(cfg, port, url, ntfy_active):
    print("=" * 62)
    print("  OYUN ALANI İZLEME — telefon sunucusu (çoklu aile)")
    print("=" * 62)
    print(f"  Telefon bağlantısı : {url}")
    print("  (Telefon ve PC AYNI Wi-Fi'da olmalı; ilk çalıştırmada Windows")
    print("   Güvenlik Duvarı sorarsa 'Özel ağlar'a izin ver.)")
    if ntfy_active:
        n = cfg["ntfy"]
        print(f"  Push (ntfy)        : AÇIK  {n['server']}/{n['topic']}-<aile kodu>")
    else:
        print("  Push (ntfy)        : kapalı — sayfa kapalıyken bildirim için README'ye bak")
    print("-" * 62)
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:
        pass
    print("=" * 62, flush=True)


def main():
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Oyun alanı izleme — telefon sunucusu")
    parser.add_argument("--source", default="0",
                        help="Kamera numarası (0), video dosyası ya da RTSP adresi")
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--sessiz", action="store_true", help="PC'de alarm bipi çalma")
    parser.add_argument("--no-browser", action="store_true", help="PC'de tarayıcıyı açma")
    args = parser.parse_args()

    cfg = load_config()
    wanted = args.port or cfg["port"]
    port = find_free_port(wanted, args.host)
    if port != wanted:
        print(f"Port {wanted} dolu, {port} kullanılıyor.", flush=True)
    service = MonitorService(cfg, source=parse_source(args.source), sound=not args.sessiz)
    app = create_app(service, cfg)

    url = phone_url(cfg, port)
    print_banner(cfg, port, url, service.ntfy_active)

    if not args.no_browser:
        local = f"http://localhost:{port}/?key={cfg['access_key']}&pair=1"
        threading.Timer(2.5, webbrowser.open, args=(local,)).start()

    import uvicorn
    uvicorn.run(app, host=args.host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
