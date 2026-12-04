"""Probe retries and the probe cap. Fake sockets only."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from leaderboards import pool as pool_mod  # noqa: E402
from leaderboards import prober, update  # noqa: E402

PLAYERS = [{"uid": str(i), "username": f"P{i}"} for i in range(1, 11)]


class FakeSock:
    """Answers every popup, except the scripted errors {uid: [exception, ...]}."""

    def __init__(self, errors=None):
        self.errors = errors if errors is not None else {}
        self.uid = None

    def send(self, action, data):
        self.uid = str(data["playerId"])

    def wait(self, pred, timeout=None):
        if self.errors.get(self.uid):
            raise self.errors[self.uid].pop(0)
        return prober.POPUP_MUTATION, {"uid": self.uid, "username": f"P{self.uid}"}


def test_timed_out_player_is_asked_again():
    results, failures = prober.probe_many(FakeSock({"3": [TimeoutError()]}), PLAYERS, delay=0)
    assert len(results) == 10 and failures == []


def test_player_that_never_answers_is_a_failure():
    sock = FakeSock({"3": [TimeoutError(), TimeoutError()]})
    results, failures = prober.probe_many(sock, PLAYERS, delay=0)
    assert len(results) == 9 and [f["uid"] for f in failures] == ["3"]


def test_dropped_socket_is_replaced_and_the_probe_continues():
    errors = {"4": [ConnectionError("gone")]}
    made = []

    def reconnect():
        made.append(1)
        return FakeSock(errors)

    results, failures = prober.probe_many(FakeSock(errors), PLAYERS, delay=0, reconnect=reconnect)
    assert len(results) == 10 and failures == [] and len(made) == 1


def test_socket_that_keeps_failing_ends_the_probe():
    errors = {str(i): [ConnectionError("gone")] * 2 for i in range(1, 11)}
    with pytest.raises(prober.ProbeError):
        prober.probe_many(FakeSock(errors), PLAYERS, delay=0, reconnect=lambda: FakeSock(errors))


def test_cap_never_cuts_pool_members():
    cands = [{"uid": str(i), "source": "pool"} for i in range(8)]
    cands += [{"uid": "w", "source": "watch"}, {"uid": "s", "source": "saved_game"}]
    assert len(pool_mod.cap_candidates(cands, 5)) == 8
    assert [c["uid"] for c in pool_mod.cap_candidates(cands, 9)][-1] == "w"


def test_missing_local_pool_stops_the_run(tmp_path):
    (tmp_path / "players.json").write_text('{"1": {"username": "P1"}}', encoding="utf-8")

    class Client:
        def leaders(self):
            return [{"rank": 1, "uid": "1", "username": "P1", "rating": 2500}]

        def watch(self):
            return []

    with pytest.raises(update.DataError):
        update.run(tmp_path, Client(), date="2026-12-01", pool_path=tmp_path / "nowhere" / "pool.json")
