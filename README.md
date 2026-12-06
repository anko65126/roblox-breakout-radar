# Roblox Breakout Radar

A small forecasting program for the make.fun bounty "Undervisited Radar:
Rank the Next Roblox Breakout". Given one snapshot of Roblox game records,
it names the games under 25,000 total visits that are most likely to pass
100,000 visits within the following 30 days, likeliest first, at most ten
of them.

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/anko65126/roblox-breakout-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/anko65126/roblox-breakout-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

## How it works

A breakout needs roughly 75,000 fresh visits in 30 days, so the program
estimates each eligible game's current daily level and whether its growth
will persist:

- A Theil-Sen slope on the log of the 14 daily counts gives a growth rate
  that a single spike day cannot fake, and a robust fitted level blends
  with the last three days.
- The level is projected 30 days forward with gradually decaying growth,
  giving a margin against the 100,000-visit target.
- Staying power comes from the favorites share and the average session
  length; spike size, day concentration and day-to-day noise count
  against a game.
- The established games' week-over-week drift estimates the kind of
  week. When the whole platform is sinking, the answer stays empty
  unless one game is overwhelmingly likely, so weeks where nothing
  breaks out get an empty list.

These features feed a small logistic model fitted on the twelve public
practice snapshots. Games are ranked by breakout probability, and the
list length is the one that maximizes the expected score under the
contest's rank-weighted formula, at most ten names. On the public
examples the program passes 11 of 13 at the 0.4 bar (the brief's example
and all three empty weeks included), against roughly a sixth of its
total score for naive top-ten rankings by visits or recent traffic.

## Run it

The grader runs the program once per case: it reads the snapshot from
`/input/<id>.in` and writes `{"ranked": [...]}` to `/output/<id>.out`.

```
python3 main.py
```

For a single local file, pass the paths explicitly:

```
python3 main.py <snapshot.in> <answer.out>
```

Standard library only; no network access is needed.

Join make.fun: https://make.fun/?ref=m2a7shmr&campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
