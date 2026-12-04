# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun competition
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
($500 pool, 15 paid places).

`main.ts` (Node 22, stdlib only) reads one snapshot JSON from `/input/<id>.in`
and writes `{"ranked": [...]}` — at most 10 eligible game ids (under 25,000
total visits), likeliest breakout first — to `/output/<id>.out`.

## How it ranks

- **Robust growth projection.** Each game's 14 daily visits get a median-based
  (Theil–Sen) log-linear fit, so a single spike day cannot fake explosive
  growth. A 30-day geometric projection of the fitted level, divided by the
  visits still needed to reach 100,000, is the core signal.
- **Two breakout-probability models** (logistic regression fitted on the
  kit's 12 practice snapshots): one for established games (5+ days of
  history), one for new launches (≤ 4 days), where the launch model keys on
  the multiple of current level still needed, plus favorites share and
  session length — the "staying power" signals.
- **No-breakout gate.** When the whole platform's growth distribution shifts
  down (median game growth negative and almost no strong growers), the week
  is a no-breakout week and the answer is the empty list — the only answer
  that scores there.
- **List length by Monte Carlo.** The number of picks (0–10) maximises the
  expected checker score under the fitted probabilities (fixed seed, so the
  output is fully deterministic).

## Local results (dev examples, bar 0.4)

11 of 13 pass, including the brief example (score 1.0) and all three
no-breakout weeks (empty list, score 1.0). Per-case runtime ≈ 0.2 s, far
inside the 2 s cap.

## Links

- Competition: https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
- make.fun: https://make.fun
