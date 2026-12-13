"""Masaüstü bildirimleri (notify-send).

Eylemli bir bildirim (`notify-send --action …`) tıklanana veya kapatılana kadar
bekler. Çağıranı bloklamamak için her bildirim ayrı, bağımsız bir arka plan
sürecinde (worker) gösterilir:

    çağıran ─ spawn_worker(payload) ─> sh -c '… &'  (hemen biter, zombi kalmaz)
                                         └─> python -m organizer.ui.notify PAYLOAD_JSON
                                               ├─ notify-send --wait --action=… (bekler)
                                               └─ tıklanan eylemi uygular (aç / klasör / geri al …)

Worker, organizer süreci kapandıktan sonra da yaşar; bildirim `timeout` saniye
içinde yanıtlanmazsa kapatılır ve worker çıkar. Ekran (DISPLAY / WAYLAND_DISPLAY /
D-Bus oturumu) veya notify-send yoksa hiçbir şey yapılmaz; bildirim hataları
hiçbir zaman çağıranı düşürmez.

Testlerde `Notifier(runner=...)` ile sahte bir çalıştırıcı verilir; gerçek
bildirim gösterilmez.
"""

from __future__ import annotations

import contextlib
import html
import io
import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

APP_NAME = "Downloads düzenleyici"
ICON = "folder-download"
COALESCE_OVER = 3          # bir çalıştırmada bundan fazla taşıma varsa tek özet bildirimi
DEFAULT_TIMEOUT = 30 * 60  # eylem bekleme süresi (sn); sonra bildirim kapatılır
PKG_ROOT = Path(__file__).resolve().parents[2]  # `python -m organizer…` için çalışma klasörü

Runner = Callable[[dict], None]


@dataclass
class MovedItem:
    """Bildirimde gösterilecek tek bir gerçek taşıma."""

    name: str
    dst: Path            # taşınan birincil dosyanın yeni yolu
    batch: str | None    # journal batch id'si; geri alma için


# --- ortam ------------------------------------------------------------------

def available(env: dict | None = None, which: Callable[[str], str | None] = shutil.which) -> bool:
    """notify-send kurulu ve bir masaüstü oturumu var mı?"""
    env = os.environ if env is None else env
    if not which("notify-send"):
        return False
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")
                or env.get("DBUS_SESSION_BUS_ADDRESS"))


def _short_home(p: Path | str) -> str:
    s = str(p)
    home = str(Path.home())
    return "~" + s[len(home):] if s.startswith(home + os.sep) or s == home else s


def _esc(s: str) -> str:
    # GNOME bildirim gövdesi basit markup yorumlar; dosya adındaki & < > bozmasın
    return html.escape(s, quote=False)


# --- bildirim kurucu (çağıran taraf) -----------------------------------------

def spawn_worker(payload: dict) -> None:
    """payload'u bağımsız bir arka plan sürecinde gösterir. Hemen döner."""
    cmd = [sys.executable, "-m", "organizer.ui.notify", json.dumps(payload, ensure_ascii=False)]
    # Ara kabuk worker'ı arka plana atıp hemen çıkar: worker init'e devredilir,
    # çağıranda zombi veya "subprocess still running" uyarısı kalmaz.
    sh = subprocess.Popen(
        ["/bin/sh", "-c", '"$@" >/dev/null 2>&1 </dev/null &', "sh", *cmd],
        cwd=str(PKG_ROOT), start_new_session=True, close_fds=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    sh.wait(timeout=10)


class Notifier:
    """Taşıma ve öneri bildirimlerini hazırlar; göstermeyi runner'a bırakır."""

    def __init__(self, settings=None, *, enabled: bool = True, runner: Runner | None = None,
                 coalesce_over: int = COALESCE_OVER, timeout: int = DEFAULT_TIMEOUT):
        self.settings = settings
        # Sahte runner verilmişse ortam kontrolü yapılmaz (testler için)
        self.enabled = enabled and (runner is not None or available())
        self.runner = runner or spawn_worker
        self.coalesce_over = coalesce_over
        self.timeout = timeout

    def _base(self) -> dict:
        s = self.settings
        return {
            "timeout": self.timeout,
            "config_dir": str(s.config_dir) if s is not None and s.config_dir else None,
            "journal_path": str(s.journal_path) if s is not None else None,
        }

    def _send(self, payload: dict) -> bool:
        if not self.enabled:
            return False
        try:
            self.runner(payload)
            return True
        except Exception as e:  # bildirim hiçbir zaman çağıranı düşürmez
            log.warning("bildirim gösterilemedi: %s", e)
            return False

    def _can_undo(self) -> bool:
        return bool(self.settings is not None and self.settings.config_dir)

    def moves(self, moved: list[MovedItem]) -> list[dict]:
        """Taşımaları bildirir. coalesce_over'dan fazlaysa tek özet bildirimi."""
        if not moved:
            return []
        payloads: list[dict] = []
        if len(moved) > self.coalesce_over:
            lines = [f"{_esc(m.name)} → {_esc(_short_home(m.dst.parent))}" for m in moved[:5]]
            if len(moved) > 5:
                lines.append(f"… ve {len(moved) - 5} dosya daha")
            actions = [["history", "Geçmişi göster"]]
            batches = [m.batch for m in moved if m.batch]
            if batches and self._can_undo():
                actions.append(["undo", "Tümünü geri al"])
            payloads.append({
                **self._base(), "kind": "summary",
                "title": f"{len(moved)} dosya taşındı", "body": "\n".join(lines),
                "actions": actions, "batches": batches, "count": len(moved),
            })
        else:
            for m in moved:
                actions = [["open", "Aç"], ["folder", "Klasörü göster"]]
                if m.batch and self._can_undo():
                    actions.append(["undo", "Geri al"])
                payloads.append({
                    **self._base(), "kind": "move",
                    "title": "Dosya taşındı",
                    "body": f"{_esc(m.name)} → {_esc(_short_home(m.dst.parent))} taşındı",
                    "actions": actions, "path": str(m.dst),
                    "batches": [m.batch] if m.batch else [],
                })
        return [p for p in payloads if self._send(p)]

    def new_folder(self, sid: int, name: str, target: Path) -> dict | None:
        """Uygun klasör bulunamayan dosya için yeni klasör önerisini bildirir."""
        actions = [["accept", "Oluştur ve taşı"], ["review", "Başka klasör seç"]] \
            if self._can_undo() else []
        p = {
            **self._base(), "kind": "new_folder", "suggestion_id": sid,
            "title": "Yeni klasör önerisi",
            "body": (f"{_esc(name)} için uygun klasör yok.\n"
                     f"Öneri: {_esc(_short_home(target))} oluşturulsun"),
            "actions": actions, "path": str(target),
        }
        return p if self._send(p) else None

    def suggestions(self, pending: int) -> dict | None:
        """Onay bekleyen öneri sayısını bildirir."""
        if pending <= 0:
            return None
        p = {
            **self._base(), "kind": "suggest",
            "title": f"{pending} öneri onay bekliyor",
            "body": "Gözden geçirmek için: organizer review",
            "actions": [["review", "Gözden geçir"]] if self._can_undo() else [],
        }
        return p if self._send(p) else None


# --- worker (arka plan süreci) ----------------------------------------------

def build_command(payload: dict) -> list[str]:
    cmd = ["notify-send", f"--app-name={APP_NAME}", f"--icon={ICON}", "--print-id"]
    for key, label in payload.get("actions") or []:
        cmd.append(f"--action={key}={label}")
    if payload.get("actions"):
        cmd.append("--wait")
    cmd += ["--", payload.get("title", APP_NAME), payload.get("body", "")]
    return cmd


def _parse_output(out: str) -> tuple[str | None, str | None]:
    """notify-send --print-id çıktısı: ilk satır id, (varsa) ikinci satır eylem adı."""
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
    nid = lines[0] if lines and lines[0].isdigit() else None
    rest = lines[1:] if nid else lines
    return nid, (rest[-1] if rest else None)


def _close_notification(nid: str) -> None:
    if not shutil.which("gdbus"):
        return
    subprocess.run(
        ["gdbus", "call", "--session", "--dest", "org.freedesktop.Notifications",
         "--object-path", "/org/freedesktop/Notifications",
         "--method", "org.freedesktop.Notifications.CloseNotification", nid],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False,
    )


def _launch(cmd: list[str]) -> None:
    """Bir uygulamayı ayrı oturumda başlatır, beklemez."""
    subprocess.Popen(cmd, start_new_session=True, close_fds=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _cli_argv(payload: dict, *args: str) -> list[str]:
    argv = []
    if payload.get("config_dir"):
        argv += ["--config-dir", payload["config_dir"]]
    return [*argv, *args]


def _in_terminal(payload: dict, *cli_args: str, launch=_launch) -> bool:
    """organizer komutunu bir terminal penceresinde çalıştırır; sonunda tuş bekler."""
    cmd = [sys.executable, "-m", "organizer.ui.cli", *_cli_argv(payload, *cli_args)]
    hold = ['/bin/bash', '-c',
            'cd "$0" && "$@"; echo; read -rsn1 -p "Kapatmak için bir tuşa basın…"',
            str(PKG_ROOT), *cmd]
    if shutil.which("gnome-terminal"):
        launch(["gnome-terminal", "--", *hold])
        return True
    if shutil.which("x-terminal-emulator"):
        launch(["x-terminal-emulator", "-e", shlex.join(hold)])
        return True
    return False


def _run_cli(payload: dict, *cli_args: str) -> tuple[int, str]:
    """organizer CLI'ını bu süreçte çalıştırır; (çıkış kodu, çıktı) döndürür."""
    from organizer.ui import cli  # döngüsel içe aktarmayı önlemek için geç

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        try:
            rc = cli.main(_cli_argv(payload, *cli_args), notify_runner=lambda p: None)
        except SystemExit as e:
            rc = int(e.code or 0)
    return rc, buf.getvalue().strip()


def _info(title: str, body: str, run=subprocess.run) -> None:
    run(["notify-send", f"--app-name={APP_NAME}", f"--icon={ICON}", "--", title, body],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)


def handle_action(payload: dict, action: str, *, launch=_launch, info=_info,
                  run_cli=_run_cli) -> str:
    """Tıklanan eylemi uygular. Ne yapıldığını kısa bir metinle döndürür (log/test)."""
    path = Path(payload["path"]) if payload.get("path") else None
    if action == "open" and path:
        if not os.path.lexists(path):
            info("Dosya bulunamadı", _esc(str(path)))
            return "missing"
        launch(["xdg-open", str(path)])
        return "opened"
    if action == "folder" and path:
        if os.path.lexists(path) and shutil.which("nautilus"):
            launch(["nautilus", "--select", str(path)])
        elif path.parent.is_dir():
            launch(["xdg-open", str(path.parent)])
        else:
            info("Klasör bulunamadı", _esc(str(path.parent)))
            return "missing"
        return "folder"
    if action == "undo":
        batches = payload.get("batches") or []
        if not batches or not payload.get("config_dir"):
            return "noop"
        args = ["undo"]
        for b in batches:
            args += ["--batch", b]
        rc, out = run_cli(payload, *args)
        if rc == 0:
            info("Geri alındı", _esc(out or "taşıma geri alındı"))
            return "undone"
        info("Geri alınamadı", _esc(out or "bilinmeyen hata"))
        return "undo-failed"
    if action == "history":
        n = str(max(20, int(payload.get("count") or 0)))
        if _in_terminal(payload, "history", "-v", "-n", n, launch=launch):
            return "history"
        rc, out = run_cli(payload, "history", "-n", n)
        info("Son taşımalar", _esc(out))
        return "history"
    if action == "review":
        return "review" if _in_terminal(payload, "review", launch=launch) else "noop"
    if action == "accept":
        sid = payload.get("suggestion_id")
        if sid is None or not payload.get("config_dir"):
            return "noop"
        rc, out = run_cli(payload, "review", "--accept", str(sid))
        if rc == 0:
            info("Klasör oluşturuldu", _esc(out or "dosya taşındı"))
            return "accepted"
        info("Taşınamadı", _esc(out or "bilinmeyen hata"))
        return "accept-failed"
    return "noop"


def run_worker(payload: dict, *, run=subprocess.run, close=_close_notification,
               handle=handle_action) -> str | None:
    """Bildirimi gösterir, tıklanırsa eylemi uygular. Hiçbir zaman istisna fırlatmaz."""
    try:
        cmd = build_command(payload)
        timeout = payload.get("timeout") or DEFAULT_TIMEOUT
        if not payload.get("actions"):
            run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
                check=False)
            return None
        try:
            proc = run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
            out = proc.stdout
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            nid, _ = _parse_output(out)
            if nid:
                close(nid)  # ölü düğmeli bildirim tepside kalmasın
            return None
        _, action = _parse_output(out)
        if not action:
            return None  # kapatıldı
        return handle(payload, action)
    except Exception as e:
        log.warning("bildirim worker hatası: %s", e)
        return None


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("kullanım: python -m organizer.ui.notify PAYLOAD_JSON", file=sys.stderr)
        return 2
    try:
        payload = json.loads(argv[0])
    except ValueError:
        return 2
    run_worker(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
