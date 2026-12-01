# Chaturaji Blitz Leaderboard (top 100)

A daily-updated ranking of the top 100 Chaturaji blitz players on chess.com, in the spirit of 2700chess.com: a ranked table, rating progression per player, peak ratings and records.

- **Live page:** `index.html` at the site root (GitHub Pages: `https://arnouuu.github.io/Chaturaj/`)
- **Data:** plain JSON in [`leaderboards/data/`](leaderboards/data/), served from the same site, so any page or script can fetch it.

## What is on the page

| Tab | Shows |
|---|---|
| Rankings | Rank, rank change since the previous snapshot, player, rating, 1-day / 7-day / 30-day change, peak rating, a sparkline of the rating history. Click a row for the full progression chart. Ranks nobody has been seen at yet show as "Unknown". |
| Movers | Biggest risers and fallers on the snapshot date, plus who entered and left the board. |
| Records | All-time high, longest #1 reign, most days at #1 and in the top 10, biggest 1-day and 7-day gains and drops, and the average rating of #1, the top 10 and the top 100 over time. |

The header shows the snapshot date and the exact time of the last refresh (to the minute, in UTC and local time).

## What is tracked

Per player (`players.json`, keyed by chess.com user id; the username shown is the latest one):

- first and last date on the board, and whether they are on it now
- rating history while on the board (date, rank, rating)
- peak rating with its date, best rank with its date
- days on the board, current and longest streak, days in the top 10, days at #1
- how many times they re-entered the board
- biggest 1-day and 7-day rating gain and drop
- rating change over 1, 7 and 30 days, and rank change since the previous snapshot

Site-wide (`records.json`): the records listed above, plus the daily average rating series and the day's top movers.

### Tracking window

A player's rating is tracked from the first day they appear in the top 100. Tracking pauses the day they fall off and nothing accrues while they are off the board. If they come back, the same history continues and their re-entry count goes up. Peaks and records are kept. Changes over 7 and 30 days only compare days the player was on the board, and a returning player's first day back has no 1-day change.

## Files

```
index.html                         the page (plain HTML, CSS and JS, no libraries)
LEADERBOARD.md                     this file
leaderboards/data/
  today.json                       the newest snapshot (a fixed URL for embeds)
  daily/YYYY-MM-DD.json            one snapshot per UTC day
  index.json                       list of snapshot dates and the latest one
  players.json                     per-player tracking (see above)
  records.json                     site-wide records and series
  updates.json                     log of every refresh: UTC and local time to the minute, count, coverage
```

`today.json` and `daily/<date>.json` look like this:

```json
{
  "date": "2026-11-29",
  "board": "rt:chaturaji:blitz",
  "coverage": "pool",
  "count": 84,
  "rows_expected": 100,
  "players": [{"rank": 1, "uid": "...", "username": "...", "rating": 2956}],
  "entered": [], "left": [], "warnings": []
}
```

`updates.json` is a list, oldest first:

```json
[{"utc": "2026-11-30 07:12", "local": "2026-11-29 23:12", "tz": "PST", "date": "2026-11-29", "count": 84, "coverage": "pool"}]
```

## How complete is it?

chess.com's Chaturaji leaderboard only lists the first 20 players per board and has no paging. Ranks 21 to 100 are found by looking up players one by one. chess.com reports each player's own board rank, so a rank is exact for every player the job has seen. The job builds a pool of every player it has seen who is rated 2000 or more (the top 20, players seen in live games, and known players) and re-checks them each run.

The catch: a strong player nobody has seen yet can be missing from ranks 21 to 100. `coverage` in each snapshot says how it was built (`pool`, or `top20` if the lookups failed). A run that fell back to the top 20 is not published. `count` is the number of ranked players found, and the page footer repeats this. Coverage grows as the pool does.

## Embedding in a chess.com forum post

Forum posts may strip scripts or iframes, so try a draft first.

```html
<iframe src="https://arnouuu.github.io/Chaturaj/" width="100%" height="900" style="border:0" loading="lazy"></iframe>
```

If the iframe is stripped, link to the page instead. To read the data from your own code:

```js
fetch("https://arnouuu.github.io/Chaturaj/leaderboards/data/today.json").then(r => r.json()).then(console.log);
```

## Updating the data

The collector is the `leaderboards/` package (`python -m leaderboards.update`). It needs a chess.com login saved locally, reads only public leaderboard and profile information, and waits one second between lookups. A local script runs it, appends to `updates.json`, commits the data and the page to this branch and pushes. Data comes from chess.com's own variants service. Ratings and usernames are public information shown on its leaderboard; this project is not affiliated with chess.com.
