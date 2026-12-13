from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

from organizer.ui import notify
from organizer.ui.notify import MovedItem, Notifier, build_command, handle_action, run_worker


class FakeRunner:
    def __init__(self, fail=False):
        self.payloads: list[dict] = []
        self.fail = fail

    def __call__(self, payload: dict) -> None:
        if self.fail:
            raise OSError("ekran yok")
        self.payloads.append(payload)


def _settings(settings, home):
    return replace(settings, config_dir=home / "cfg")


def test_single_moves_get_actions(settings, home):
    r = FakeRunner()
    n = Notifier(_settings(settings, home), runner=r)
    moved = [MovedItem(f"f{i}.pdf", home / f"Documents/Belgeler/f{i}.pdf", f"b{i}") for i in range(3)]
    n.moves(moved)
    assert len(r.payloads) == 3
    p = r.payloads[0]
    assert p["kind"] == "move" and p["batches"] == ["b0"]
    assert [a[0] for a in p["actions"]] == ["open", "folder", "undo"]
    assert "f0.pdf →" in p["body"] and p["body"].endswith("taşındı")
    assert p["config_dir"] == str(home / "cfg")


def test_coalesce_many_moves(settings, home):
    r = FakeRunner()
    n = Notifier(_settings(settings, home), runner=r)
    moved = [MovedItem(f"f{i}.pdf", home / f"x/f{i}.pdf", f"b{i}") for i in range(12)]
    n.moves(moved)
    [p] = r.payloads
    assert p["kind"] == "summary" and p["title"] == "12 dosya taşındı"
    assert p["actions"][0] == ["history", "Geçmişi göster"]
    assert len(p["batches"]) == 12
    assert "7 dosya daha" in p["body"]


def test_markup_escaped(settings, home):
    r = FakeRunner()
    Notifier(_settings(settings, home), runner=r).moves([MovedItem("a&b<c>.pdf", home / "x/a", "b")])
    assert "a&amp;b&lt;c&gt;.pdf" in r.payloads[0]["body"]


def test_suggestion_notification(settings, home):
    r = FakeRunner()
    n = Notifier(_settings(settings, home), runner=r)
    assert n.suggestions(0) is None
    n.suggestions(3)
    assert r.payloads[0]["title"] == "3 öneri onay bekliyor"
    assert "organizer review" in r.payloads[0]["body"]


def test_disabled_and_failing_runner_never_raise(settings, home):
    r = FakeRunner()
    Notifier(settings, enabled=False, runner=r).moves([MovedItem("a", home / "a", "b")])
    assert r.payloads == []
    bad = Notifier(settings, runner=FakeRunner(fail=True))
    assert bad.moves([MovedItem("a", home / "a", "b")]) == []
    assert bad.suggestions(2) is None


def test_no_undo_without_config_dir(settings, home):
    r = FakeRunner()
    Notifier(settings, runner=r).moves([MovedItem("a", home / "a", "b")])
    assert "undo" not in [a[0] for a in r.payloads[0]["actions"]]


def test_available():
    assert not notify.available({"DISPLAY": ":0"}, which=lambda _: None)
    assert not notify.available({}, which=lambda _: "/usr/bin/notify-send")
    assert notify.available({"DISPLAY": ":1"}, which=lambda _: "/usr/bin/notify-send")


def test_build_command():
    cmd = build_command({"title": "T", "body": "B", "actions": [["undo", "Geri al"]]})
    assert "--action=undo=Geri al" in cmd and "--wait" in cmd and cmd[-2:] == ["T", "B"]
    assert "--wait" not in build_command({"title": "T", "body": "B"})


def test_worker_dispatches_clicked_action():
    calls = []

    def fake_run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="17\nundo\n", stderr="")

    out = run_worker({"title": "t", "actions": [["undo", "Geri al"]]}, run=fake_run,
                     handle=lambda p, a: calls.append(a) or "ok")
    assert out == "ok" and calls == ["undo"]


def test_worker_dismissed_and_timeout():
    def dismissed(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="17\n", stderr="")

    assert run_worker({"actions": [["open", "Aç"]]}, run=dismissed,
                      handle=lambda p, a: "x") is None

    closed = []

    def timeout(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, 1, output=b"42\n")

    assert run_worker({"actions": [["open", "Aç"]]}, run=timeout, close=closed.append) is None
    assert closed == ["42"]

    def boom(cmd, **kw):
        raise FileNotFoundError("notify-send")

    assert run_worker({"actions": [["open", "Aç"]]}, run=boom) is None


def test_handle_open_and_folder(tmp_path: Path):
    f = tmp_path / "a.pdf"
    f.write_bytes(b"x")
    launched, infos = [], []
    kw = dict(launch=launched.append, info=lambda t, b: infos.append(t))
    assert handle_action({"path": str(f)}, "open", **kw) == "opened"
    assert launched[-1] == ["xdg-open", str(f)]
    assert handle_action({"path": str(f)}, "folder", **kw) == "folder"
    assert str(f) in launched[-1] or str(tmp_path) in launched[-1]
    assert handle_action({"path": str(tmp_path / "yok.pdf")}, "open", **kw) == "missing"
    assert handle_action({}, "bilinmeyen", **kw) == "noop"


def test_handle_undo_calls_cli_with_batch(tmp_path: Path):
    seen, infos = [], []

    def fake_cli(payload, *args):
        seen.append(args)
        return 0, "↩ a.pdf → ~/Downloads/a.pdf"

    p = {"config_dir": str(tmp_path), "batches": ["b1", "b2"]}
    r = handle_action(p, "undo", run_cli=fake_cli, info=lambda t, b: infos.append(t))
    assert r == "undone" and infos == ["Geri alındı"]
    assert seen == [("undo", "--batch", "b1", "--batch", "b2")]
    assert handle_action({"batches": ["b1"]}, "undo", run_cli=fake_cli) == "noop"
