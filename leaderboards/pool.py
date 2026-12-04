"""Pure pool logic: which players to probe, what the probes say, and how the board is built.

pool.json maps uid -> {uid, username, last_rank, last_rating, last_probed, in_pool}.
Every player in it is probed every run, ranked or not. A player whose probe shows a rating
below SEED_MIN_RATING is moved to the `below` map (pool_below.json), which is not probed
daily; a reply with no rating keeps the player in the pool. Players in `below` come back
through the watch list, or through saved games once REPROBE_DAYS have passed, and rejoin the
pool if they rate high enough again. The pool holds at most POOL_MAX players; trim_pool moves
the weakest of the rest to `below` as well.
"""

from __future__ import annotations

from datetime import date as _date

from .config import REPROBE_DAYS, SEED_MIN_RATING, TOP_N


def _days(a: str, b: str) -> int:
    return (_date.fromisoformat(b) - _date.fromisoformat(a)).days


def _recently_probed(pool: dict, uid: str, today: str) -> bool:
    last = (pool.get(uid) or {}).get("last_probed")
    return bool(last) and 0 <= _days(last, today) < REPROBE_DAYS


def gather_candidates(pool: dict, leaders: list[dict], on_board: list[dict], watch: list[dict],
                      scraper: list[dict], today: str, seed_min: int,
                      max_new: int, below: dict | None = None) -> list[dict]:
    """Ordered [{uid, username, source}] to probe, without duplicates.

    Order (so a cap cuts the least important first): pool members, players on the board
    yesterday, the server's top 20, watch-list players, saved-game players. Watch-list and
    saved-game players are added only if they rate at least `seed_min`. Saved-game players are
    also skipped if probed within REPROBE_DAYS, and at most `max_new` of them are added.
    """
    out: list[dict] = []
    seen: set[str] = set()

    def add(uid, username, source) -> bool:
        uid = str(uid)
        if not uid or uid in seen or not username:
            return False
        seen.add(uid)
        out.append({"uid": uid, "username": str(username), "source": source})
        return True

    for uid in sorted(pool, key=lambda u: (pool[u].get("last_rank") or 10**9, u)):
        if pool[uid].get("in_pool"):
            add(uid, pool[uid].get("username"), "pool")
    for row in on_board:
        add(row["uid"], row["username"], "on_board")
    for row in leaders:
        add(row["uid"], row["username"], "leader")

    # watch-list players are live right now, so they are always probed (a returning drop-out
    # must be noticed on the day they reappear, not a week later)
    for row in sorted(watch, key=lambda r: -float(r.get("rating") or 0)):
        if float(row.get("rating") or 0) >= seed_min:
            add(row["uid"], row["username"], "watch")

    new = 0
    for row in sorted(scraper, key=lambda r: -float(r.get("rating") or 0)):
        if new >= max_new:
            break
        uid = str(row["uid"])
        if float(row.get("rating") or 0) < seed_min or _recently_probed(pool, uid, today)                 or _recently_probed(below or {}, uid, today):
            continue
        if str(row["uid"]) not in seen and add(row["uid"], row["username"], "saved_game"):
            new += 1
    return out


def cap_candidates(cands: list[dict], max_probes: int) -> list[dict]:
    """Apply the per-run probe cap to the extras only.

    Pool members, players on the board yesterday and the server's top 20 are all kept, even
    when there are more than `max_probes` of them. Watch-list and saved-game players fill
    whatever room is left.
    """
    must = [c for c in cands if c["source"] in ("pool", "on_board", "leader")]
    extra = [c for c in cands if c["source"] not in ("pool", "on_board", "leader")]
    return must + extra[:max(0, max_probes - len(must))]


def apply_probes(pool: dict, results: list[dict], today: str, below: dict) -> dict:
    """Record each probe result, in `pool` or, when rated below SEED_MIN_RATING, in `below`.

    Players that were not probed keep their old entry.
    """
    for r in results:
        uid = str(r["uid"])
        rating = r.get("rating")
        keep = rating is None or rating >= SEED_MIN_RATING
        entry = {
            "uid": uid,
            "username": r["username"],
            "last_rank": r.get("rank"),
            "last_rating": rating,
            "last_probed": today,
            "in_pool": keep,
        }
        (pool if keep else below)[uid] = entry
        (below if keep else pool).pop(uid, None)
    return pool


def trim_pool(pool: dict, below: dict, max_pool: int, top_n: int = TOP_N) -> dict:
    """Keep at most `max_pool` players in `pool`; move the others to `below`.

    Kept first: players last ranked within `top_n`, then by rating (highest first), with
    players that have no rating last.
    """
    def priority(uid):
        rank, rating = pool[uid].get("last_rank"), pool[uid].get("last_rating")
        return (not (rank and rank <= top_n), rating is None, -(rating or 0), rank or 10**9, uid)

    for uid in sorted(pool, key=priority)[max_pool:]:
        below[uid] = {**pool.pop(uid), "in_pool": False}
    return pool


def pool_members(pool: dict) -> list[dict]:
    return sorted((v for v in pool.values() if v.get("in_pool")), key=lambda v: v.get("last_rank") or 0)


def build_board(results: list[dict], leaders: list[dict], top_n: int) -> list[dict]:
    """Board rows [{rank, uid, username, rating}] for ranks 1..top_n.

    The server's top-20 list is authoritative for its own players. Probed players are used when
    their server rank is within top_n. Ranks are the server's ranks, not a sort by rating.
    """
    rows: dict[str, dict] = {}
    for r in results:
        if r.get("rank") is None or not (1 <= r["rank"] <= top_n) or r.get("rating") is None:
            continue
        rows[str(r["uid"])] = {"rank": int(r["rank"]), "uid": str(r["uid"]),
                               "username": r["username"], "rating": int(r["rating"])}
    for r in leaders:
        rows[str(r["uid"])] = {"rank": int(r["rank"]), "uid": str(r["uid"]),
                               "username": r["username"], "rating": int(r["rating"])}
    return sorted(rows.values(), key=lambda r: (r["rank"], r["username"].lower()))
