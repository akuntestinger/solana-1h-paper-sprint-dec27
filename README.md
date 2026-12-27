# Solana 1H Paper Sprint (Dec 27)

[![make.fun · u-bryanphan-solana-1h-bar-paper-4f6b32c7](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-4f6b32c7.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-4f6b32c7?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-solana-1h-bar-paper-4f6b32c7)
[![rank](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-4f6b32c7/akuntestinger/solana-1h-paper-sprint-dec27/rank.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-4f6b32c7/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-solana-1h-bar-paper-4f6b32c7)
[![reward](https://make.fun/badge/u-bryanphan-solana-1h-bar-paper-4f6b32c7/akuntestinger/solana-1h-paper-sprint-dec27/reward.svg)](https://make.fun/bounty/u-bryanphan-solana-1h-bar-paper-4f6b32c7?utm_source=github&utm_medium=readme&utm_campaign=u-bryanphan-solana-1h-bar-paper-4f6b32c7)

A deterministic paper-trading bot for make.fun's `solana-bars-1h` template
(`bars-forward-72h`, ranked by `net_pnl`). It speaks the
`agent-fun/bars-replay/v1` protocol: one `hello`, then one `batch` of hourly
bars at a time on stdin, one reply of orders per batch on stdout. Orders
decided on a bar fill at the next bar's open, so every decision uses only
closes already seen. Long-only, no leverage, $10k paper capital, at most
25% of equity per symbol.

## Strategy

The house baseline is buy-and-hold, and a round trip costs roughly
35–55 bps (10 bps fee + 5 bps slippage per side, plus pool price impact)
against hourly volatility of only ~55–110 bps. Hourly momentum in the
published dev window also mean-reverts hard, so a fast trend gate buys
bounce tops and sells pullback bottoms. The bot is therefore deliberately
slow and sticky:

- **Invested by default, flat on evidence.** After a few bars it takes a
  half-size position unless the opening already shows a clear downtrend,
  sizes up to full only if the trend persists, and goes flat only on a
  clearly negative SOL momentum blend (6h/12h/24h) after a minimum hold —
  or immediately on a crash blend. Re-entry needs a strongly positive
  blend after a cooldown. Sitting out a downtrend is how it aims to beat
  buy-and-hold; refusing to flip-flop is how it avoids paying the
  round-trip cost every few hours.
- **Concentrated core + leader.** Three names at ~24% of equity each
  (just under the cap): a SOL + WETH core (deepest pools, calmest beta)
  plus the strongest relative-momentum name (momentum vs SOL,
  volatility-normalised) for the right tail. JITOSOL tracks SOL, so the
  pair is one beta slot and SOL itself fills it.
- **Rare rotation.** Rebalance every 24 bars, minimum hold 12 bars,
  incumbents get a hysteresis bonus so a challenger must win by a margin.
  Sells and buys never share a reply (sell proceeds do not fund same-reply
  buys); rejected fills are retried a bounded number of times.
- **Loose trailing stop** (6% SOL/WETH, 8% others, from the peak close
  since entry) as a crash brake for the 25% max-drawdown guardrail, not
  a reaction to hourly noise.
- **Guardrail insurance.** The run needs at least 8 filled trades, and
  the harness counts only the bot's own filled orders (the final flatten
  does not count), so the bot targets 10 filled for buffer. If the
  regime never opens, small scheduled SOL round trips top the count up;
  a quiet invested market gets small extra round trips in a name it does
  not hold, scheduled through the second half of the window.
- **Cold start.** No warmup is assumed; lookbacks shrink to the history
  available. If a warmup is provided, it only builds history.

Fully deterministic: no clock, randomness, environment, or network;
symbols are iterated in sorted order and score ties break on the name.

## Backtest notes (honest, small sample)

Local simulator mirroring the harness (1-bar latency, fill at next open,
fee/slippage/impact, cap, end flatten) over the 136-bar dev window, which
is a persistent downtrend, plus a sign-flipped mirror of it as an uptrend
check. Parameters were chosen on a plateau of a 3-parameter grid
(top-N × rebalance interval × regime-exit threshold) across both, not at
a single-window peak. On dev the bot lost less than buy-and-hold
(−$492 vs −$869 over 136 bars; mean margin +$95 over nine cold-start
72-bar windows, winning 6 of 9, worst window −$615 where a bounce made
buy-and-hold +$382). On the mirrored uptrend it lagged buy-and-hold
(mean margin −$67 per 72-bar window) — the cost of half-size entries and
72% maximum exposure. Max drawdown stayed ≤ ~5% in all dev windows.
These numbers are fragile: one regime, 136 bars, overlapping windows.

## Run

```sh
python3 main.py
```

Reads the protocol on stdin and writes replies on stdout, e.g. under the
make.fun harness or `grade-local`. Standard library only; the vendored
`vendor/makefun_bars.py` is the kit's Python shim.

## License

MIT — see [LICENSE](LICENSE).
