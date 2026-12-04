"""Per-player rank probe over the variants socket (read-only).

The profile card on chess.com shows a player's rank and rating per variant. The client
sends  player-popup {playerId, username, contextQ}  and the server replies with mutation
`user_popup`, whose `compositeRatings[<board>]` holds {rating, lbRank}. For the Chaturaji
blitz board that key is `rt:chaturaji:blitz`. lbRank is the server's rank on that board,
so the probe gives an exact rank for any player it is asked about.

Only this one request type is sent. No seeks, joins, or games.
"""

from __future__ import annotations

import time

from .config import BOARD

POPUP_ACTION = "player-popup"
POPUP_MUTATION = "user_popup"
PROBE_TIMEOUT = 8.0
MAX_RECONNECTS = 20


class ProbeError(RuntimeError):
    """The probe cannot continue (connection lost, too many failures). The daily job falls back."""


def board_entry(popup: dict, board: str = BOARD) -> dict:
    """{rank, rating} for `board` from a user_popup reply. rank is None when the server has none."""
    comp = (popup.get("compositeRatings") or {}).get(board) or {}
    rating = comp.get("rating")
    rank = comp.get("lbRank")
    return {
        "rank": int(rank) if isinstance(rank, (int, float)) and rank > 0 else None,
        "rating": round(float(rating)) if isinstance(rating, (int, float)) else None,
    }


def probe_one(sock, uid: str, username: str, board: str = BOARD) -> dict:
    """Ask the server for one player's rank and rating on `board`."""
    sock.send(POPUP_ACTION, {"playerId": int(uid), "username": username, "contextQ": None})

    def is_reply(mutation, data):
        return mutation == POPUP_MUTATION and isinstance(data, dict) and str(data.get("uid")) == str(uid)

    _, popup = sock.wait(is_reply, timeout=PROBE_TIMEOUT)
    return {"uid": str(uid), "username": popup.get("username", username), **board_entry(popup, board)}


def probe_many(sock, players: list[dict], delay: float = 1.0, board: str = BOARD,
               max_fail_ratio: float = 0.3, reconnect=None,
               max_reconnects: int = MAX_RECONNECTS) -> tuple[list[dict], list[dict]]:
    """Probe each {uid, username}; returns (results, failures).

    Sleeps `delay` seconds between players. Players that time out are asked once more after
    the first pass. When the socket fails, `reconnect()` (if given) supplies a new one and the
    same player is retried, so one bad request or a dropped connection does not end the run.
    Raises ProbeError when the connection cannot be restored or more than `max_fail_ratio` of
    the players time out (so the daily job can fall back instead of writing bad ranks).
    """
    reconnects = 0

    def ask(p, done: int):
        """One player's result, or None if the server did not answer."""
        nonlocal sock, reconnects
        for attempt in (1, 2):
            try:
                return probe_one(sock, p["uid"], p["username"], board)
            except TimeoutError:
                return None
            except Exception as e:   # connection-level error (includes a silent socket)
                if reconnect is None or reconnects >= max_reconnects:
                    raise ProbeError(f"socket error after {done} players: {type(e).__name__}: {e}") from e
                reconnects += 1
                try:
                    sock = reconnect()
                except Exception as again:
                    raise ProbeError(f"reconnect failed after {done} players: "
                                     f"{type(again).__name__}: {again}") from again
        return None   # failed on two connections: treat this player as unanswered

    results, missed = [], []
    for i, p in enumerate(players):
        r = ask(p, i)
        if r is None:
            missed.append(p)
        else:
            results.append(r)
        if len(missed) > max_fail_ratio * (i + 1) and len(missed) >= 5:
            raise ProbeError(f"{len(missed)} of {i + 1} probes timed out")
        if i + 1 < len(players):
            time.sleep(delay)

    failures = []
    for p in missed:
        time.sleep(delay)
        r = ask(p, len(results))
        if r is None:
            failures.append({"uid": str(p["uid"]), "username": p["username"], "error": "timeout"})
        else:
            results.append(r)
    return results, failures
