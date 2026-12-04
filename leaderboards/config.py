"""Leaderboard settings. TOP_N is the board size; the rest tune the pool probe.

TOP_N = 100 is the target board. The top 20 come from the server's board list
(get.leaderboard). Ranks 21-100 come from a pool of players probed one by one with the
profile-card call (player-popup -> user_popup, compositeRatings[board].lbRank). The pool
only covers players we have seen, so a strong player nobody has seen can be missed. If the
probe fails, the daily job publishes the top 20 only and says so (coverage "top20").
"""

from pathlib import Path

# The pool is local state and is not committed. It lives under the gitignored logs/ folder so
# that switching branches cannot overwrite or delete it.
POOL_FILE = Path(__file__).resolve().parent.parent / "logs" / "daily" / "pool.json"

TOP_N = 100
BOARD = "rt:chaturaji:blitz"
RAW_BASE = "https://raw.githubusercontent.com/ArnoUUU/Chaturaj/main/leaderboards/data/"

LEADER_ROWS = 20          # rows the get.leaderboard reply carries
SEED_MIN_RATING = 2000    # players rated below this are kept out of the daily pool
WATCH_FILTER = "all"      # subscribe-watch value; "all" lists live games of every kind
REPROBE_DAYS = 7          # non-pool candidates are probed again only after this many days
MAX_NEW_CANDIDATES = 150  # cap on non-pool candidates per run (saved games are the big source)
POOL_MAX = 1000           # most players the daily pool holds; the rest move to pool_below.json
MAX_PROBES = 1100         # cap on profile probes per daily run; never cuts pool members
PROBE_DELAY = 1.0         # seconds between profile probes (be polite)
