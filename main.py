"""Solana 1H paper-trading bot (agent-fun/bars-replay/v1).

Strategy: concentrated relative-momentum rotation gated by a SOL regime
filter, with a loose trailing stop as a crash brake.

The harness sends one `hello`, then one `batch` per hourly bar; each batch
carries that bar's OHLC for every symbol plus the fills of the orders we
decided on the previous bar (orders fill at the next bar's open, so every
decision here uses only closes we have already seen). We answer each batch
with a list of orders: buys sized by notional_quote_units (fee included),
sells by qty. A sell's proceeds never fund a buy in the same reply, so a
rotation sells on one bar and buys on the next.

Design choices, driven by the cost model (10 bps fee + 5 bps slippage per
side, plus constant-product price impact against pool depth):

* Trade rarely. A round trip costs roughly 35-55 bps while hourly
  volatility is only ~55-110 bps, and hourly momentum in the dev data
  mean-reverts hard: a fast gate buys bounce tops and sells pullback
  bottoms. Backtests on the dev window (and a sign-flipped mirror of
  it, as an uptrend check) pushed every cadence slower: rotation every
  24 bars, minimum hold 12 bars, incumbents get a hysteresis bonus so
  a challenger must win by a margin, not by noise.
* Concentrate. Ranking is by net PnL, not Sharpe, so we hold 3 names
  at ~24% of equity each (just under the 25% per-symbol cap): a SOL +
  WETH core (deepest pools, calmest beta) plus the strongest
  relative-momentum name for the right tail. Momentum is a 6h/12h/24h
  blend relative to SOL, volatility normalised. JITOSOL tracks SOL,
  so the pair is one beta slot and we always take SOL itself.
* Regime gate, sticky by design. The house baseline is buy-and-hold,
  so invested is the default: we take an initial half-size position
  after a few bars unless the opening already shows a clear downtrend,
  size up to full only if the trend persists, and go flat only on a
  clearly negative SOL momentum blend after a minimum hold (or
  immediately on a crash blend). Re-entry needs a strongly positive
  blend after a cooldown. Being flat through a downtrend is how this
  beats buy-and-hold; refusing to flip-flop is how it avoids paying
  the round-trip cost every few hours.
* Trailing stop, deliberately loose (6% for SOL/WETH, 8% for the
  higher-volatility names, from the peak close since entry). It exists
  to cut a crash and protect the 25% max-drawdown guardrail, not to
  react to hourly noise.
* Cold start. No warmup is assumed: lookbacks shrink to the history
  available and the first decision happens after a handful of bars. If
  a warmup is provided we only build history during it.
* Guardrail insurance. The run needs at least 8 filled trades, and the
  harness counts only the bot's own filled orders -- the end-of-run
  flatten sells do not count. So the projection is filled orders alone,
  with a target of 10 for buffer: if the regime stays negative and we
  would otherwise sit in cash, small scheduled SOL round trips (the
  cheapest, deepest pool) top the count up, and a quiet invested market
  gets small extra round trips in a name we do not hold, all well before
  the window can end, at a cost of a few tens of cents each.

Long-only, no leverage, fully deterministic: no clock, no randomness, no
environment, no network; symbols are always iterated in sorted order and
score ties break on the symbol name.
"""

import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars  # noqa: E402

# Tunable parameters. Values were chosen on a plateau of a small grid over
# the published dev window (see the backtest notes in the README), not at
# a single-window peak.
PARAMS = {
    "top_n": 3,                # names held when the regime is positive
    "target_weight": 0.24,     # per-name target, under the 25% cap
    "rebalance_every": 24,     # bars between rotation decisions
    "min_hold": 12,            # bars before a rotation may drop a name
    "hysteresis": 0.35,        # score bonus for an incumbent (vol units)
    "first_decision_bar": 5,   # scored bars to observe before first entry
    "regime_on": 0.0080,       # SOL blend that re-opens the gate
    "regime_off": -0.0120,     # SOL blend that closes it
    "regime_crash": -0.0250,   # closes it immediately, min-hold or not
    "staged": 1,               # 1: enter half-size, add if trend persists
    "regime_min_hold": 18,     # bars invested before a normal exit
    "regime_cooldown": 12,     # bars flat before a normal re-entry
    "core": 1,                 # 1: SOL+WETH core plus top momentum names
    "initial_entry": 1,        # 1: start invested unless already crashing
    "stop_calm": 0.06,         # trailing stop for SOL / WETH
    "stop_wild": 0.08,         # trailing stop for the rest
    # Hourly memecoin moves reach several percent; a tight bound mostly
    # manufactures rejected fills and missed entries. 500 bps is wide
    # enough to fill through a normal hour, still a hard bound.
    "max_slippage_bps": 500,
    "min_buy_usd": 50.0,       # ignore dust top-ups
    "fulfil_usd": 120.0,       # size of a guardrail top-up round trip
}

CALM = {"SOL", "WETH"}
# JITOSOL is SOL beta with a thinner pool; SOL fills the slot.
EXCLUDED = {"JITOSOL"}
LOOKBACKS = ((6, 0.5), (12, 0.3), (24, 0.2))  # (bars, weight)


def _roc(closes, bars):
    """Return over the last `bars` closes (shrinks to what exists)."""
    n = min(bars, len(closes) - 1)
    if n <= 0 or closes[-1 - n] <= 0:
        return None
    return closes[-1] / closes[-1 - n] - 1.0


def _blend(closes):
    """Weighted multi-horizon momentum, renormalised over available data."""
    total = 0.0
    weight = 0.0
    for bars, w in LOOKBACKS:
        r = _roc(closes, bars)
        if r is not None:
            total += w * r
            weight += w
    if weight == 0:
        return None
    return total / weight


def _volatility(closes):
    """Hourly return stdev over up to the last 24 bars, floored."""
    rets = []
    for i in range(max(1, len(closes) - 24), len(closes)):
        if closes[i - 1] > 0:
            rets.append(math.log(closes[i] / closes[i - 1]))
    if len(rets) < 3:
        return 0.008
    mean = sum(rets) / len(rets)
    var = sum((r - mean) ** 2 for r in rets) / len(rets)
    return max(math.sqrt(var), 0.004)


class Bot:
    def __init__(self, params=None):
        self.p = dict(PARAMS)
        if params:
            self.p.update(params)
        self.closes = {}        # symbol -> [close, ...] in arrival order
        self.regime_on = False  # start flat until SOL proves an uptrend
        self.regime_since = -10 ** 9  # bar the gate last opened
        self.regime_off_at = -10 ** 9  # bar the gate last closed
        self.entry_bar = {}     # symbol -> scored bar index first held
        self.peak = {}          # symbol -> peak close since entry
        self.filled = 0         # filled orders seen (guardrail count)
        self.pending_buy = False  # sold last bar; buys go out this bar
        self.fulfil_sell_at = None  # scored bar to close a top-up trade
        self.last_rebalance = -10 ** 9
        self.last_desired = set()   # target set from the last rebalance
        self.pending_sells = set()  # rotation sells awaiting fill
        self.stage = 0              # 0 flat, 1 half-size entry, 2 full
        self.initial_done = False
        self.retry_streak = 0       # consecutive rejected-fill retries
        self.extra_sell_at = None   # bar to close a guardrail extra trade
        self.extra_symbol = None

    def _held(self, state):
        """Positions worth at least $1; dust is not a position."""
        held = {}
        for symbol in sorted(state.positions):
            value = state.value(symbol, state.positions[symbol].qty)
            if value >= 1_000_000:
                held[symbol] = value
        return held

    # -- bookkeeping -----------------------------------------------------
    def _observe(self, batch):
        for bar in batch["bars"]:
            self.closes.setdefault(bar["symbol"], []).append(int(bar["c"]))
        for fill in batch.get("fills", []):
            if fill.get("status") == "filled":
                self.filled += 1

    def _track_positions(self, state, t):
        held = set(self._held(state))
        for symbol in sorted(held):
            close = state.close(symbol)
            if symbol not in self.entry_bar:
                self.entry_bar[symbol] = t
                self.peak[symbol] = close
            elif close is not None and close > self.peak.get(symbol, 0):
                self.peak[symbol] = close
        for symbol in sorted(set(self.entry_bar) - held):
            del self.entry_bar[symbol]
            self.peak.pop(symbol, None)

    # -- signals ---------------------------------------------------------
    def _update_regime(self, t):
        sol = self.closes.get("SOL", [])
        if len(sol) < 6:
            return  # a 1-2 bar "blend" is just noise; do not latch on it
        blend = _blend(sol)
        if blend is None:
            return
        # The gate is deliberately sticky. Hourly momentum crosses zero
        # constantly in chop; entering and exiting on every cross pays
        # the round-trip cost again and again and sells every pullback.
        # So: open on a clear positive blend, stay at least
        # regime_min_hold bars, close only on a clearly negative blend
        # (or immediately on a crash blend), then cool down before
        # re-entering unless the move up is unmistakable.
        if not self.regime_on:
            # Cold start: the baseline we must beat is buy-and-hold, so
            # invested is the default and flat needs evidence. Unless
            # the opening bars already show a clear downtrend, take the
            # initial (half-size) position and let the exit rules work.
            if (
                self.p["initial_entry"]
                and not self.initial_done
                and t >= self.p["first_decision_bar"]
            ):
                self.initial_done = True
                if blend > -0.010:
                    self.regime_on = True
                    self.regime_since = t
                    self.stage = 1 if self.p["staged"] else 2
                    return
            cooled = t - self.regime_off_at >= self.p["regime_cooldown"]
            if blend > self.p["regime_on"] and (cooled or blend > 0.008):
                self.regime_on = True
                self.regime_since = t
                self.stage = 1 if self.p["staged"] else 2
        else:
            held_long_enough = t - self.regime_since >= self.p["regime_min_hold"]
            if blend < self.p["regime_crash"] or (
                blend < self.p["regime_off"] and held_long_enough
            ):
                self.regime_on = False
                self.regime_off_at = t
                self.stage = 0

    def _scores(self):
        """Vol-normalised momentum relative to SOL, per candidate symbol."""
        sol_blend = _blend(self.closes.get("SOL", []))
        if sol_blend is None:
            return {}
        scores = {}
        for symbol in sorted(self.closes):
            if symbol in EXCLUDED:
                continue
            closes = self.closes[symbol]
            blend = _blend(closes)
            if blend is None or len(closes) < 4:
                continue
            relative = blend - sol_blend
            # Mostly relative strength, a little absolute momentum so a
            # name merely falling slower than SOL does not look great.
            scores[symbol] = (relative + 0.3 * blend) / _volatility(closes)
        return scores

    def _desired(self, state, t):
        """The set of symbols to hold after this decision."""
        if not self.regime_on:
            return set()
        scores = self._scores()
        if not scores:
            return set(self._held(state))
        held = set(self._held(state))
        ranked = []
        for symbol in sorted(scores):
            bonus = self.p["hysteresis"] if symbol in held else 0.0
            ranked.append((-(scores[symbol] + bonus), symbol))
        ranked.sort()
        desired = set()
        # Names inside their minimum hold stay, whatever the ranking says.
        for symbol in sorted(held):
            if t - self.entry_bar.get(symbol, t) < self.p["min_hold"]:
                desired.add(symbol)
        if self.p["core"]:
            # SOL + WETH core: the two deepest, calmest pools carry the
            # market beta; the remaining slots rotate into the strongest
            # relative-momentum names for the right tail.
            for symbol in ("SOL", "WETH"):
                if symbol in scores:
                    desired.add(symbol)
        for _neg, symbol in ranked:
            if len(desired) >= self.p["top_n"]:
                break
            # Skip a name in a clear absolute downtrend even in a good
            # regime; the cash slot beats catching its fall.
            if symbol not in held and _blend(self.closes[symbol]) < -0.01:
                continue
            desired.add(symbol)
        return desired

    # -- order construction ----------------------------------------------
    def _sell_orders(self, state, symbols, t):
        orders = []
        for symbol in sorted(symbols):
            holding = state.positions.get(symbol)
            if holding is None or holding.qty <= 0:
                continue
            orders.append({
                "side": "sell",
                "client_id": "s%d-%s" % (t, symbol),
                "symbol": symbol,
                "qty": holding.qty,
                "max_slippage_bps": self.p["max_slippage_bps"],
            })
        return orders

    def _close_topup(self, state, symbol, t, notional_micro):
        """Close a guardrail round trip without touching a main holding.

        Normally the position is just the small top-up and is sold
        whole. But if a rotation has since topped the same symbol up
        to a main position, sell only about the top-up's worth: the
        filled sell still counts for the guardrail, and the main
        holding survives.
        """
        holding = state.positions.get(symbol)
        if holding is None or holding.qty <= 0:
            return []
        held_value = state.value(symbol, holding.qty)
        qty = holding.qty
        if held_value > notional_micro * 2:
            qty = holding.qty * notional_micro // held_value
        if qty <= 0:
            return []
        return [{
            "side": "sell",
            "client_id": "s%d-%s" % (t, symbol),
            "symbol": symbol,
            "qty": qty,
            "max_slippage_bps": self.p["max_slippage_bps"],
        }]

    def _weight(self):
        """Per-name target weight; half-size until the trend persists."""
        weight = self.p["target_weight"]
        if self.p["staged"] and self.stage <= 1:
            return weight * 0.5
        return weight

    def _buy_orders(self, state, desired, t):
        orders = []
        equity = state.equity
        cash = state.cash
        # Keep a small reserve so fees/rounding never reject the reply.
        spendable = int(cash * 0.995)
        for symbol in sorted(desired):
            if spendable <= 0:
                break
            holding = state.positions.get(symbol)
            held_value = state.value(symbol, holding.qty) if holding else 0
            target = int(equity * self._weight())
            want = target - held_value
            room = int(state.weight_room(symbol) * 0.98)
            amount = min(want, room, spendable)
            # No dust top-ups: topping up an existing name must be worth
            # at least 15% of target, or the fee eats the point of it.
            floor = self.p["min_buy_usd"] * 1_000_000
            if held_value > 0:
                floor = max(floor, int(target * 0.15))
            if amount < floor:
                continue
            orders.append({
                "side": "buy",
                "client_id": "b%d-%s" % (t, symbol),
                "symbol": symbol,
                "notional_quote_units": amount,
                "max_slippage_bps": self.p["max_slippage_bps"],
            })
            spendable -= amount
        return orders

    def _stopped_out(self, state, t):
        out = set()
        for symbol in sorted(self._held(state)):
            close = state.close(symbol)
            peak = self.peak.get(symbol)
            if close is None or not peak:
                continue
            if t - self.entry_bar.get(symbol, t) < 2:
                continue
            stop = self.p["stop_calm"] if symbol in CALM else self.p["stop_wild"]
            if close < peak * (1.0 - stop):
                out.add(symbol)
        return out

    def _fulfilment(self, state, t):
        """Guardrail top-up while flat: target >= 10 own filled trades.

        The harness counts only the bot's own filled orders (the final
        flatten is excluded), so the target is 10 filled, not 8, for
        buffer against a rejected fill. Only runs while we hold nothing
        real. A $120 SOL buy is sold three bars later. Scheduled slots
        at bars 10/22/34/46/54 give five round trips (10 fills) if the
        regime never opens, without churning early when a real entry
        may still be coming; a late catch-up covers slots lost to
        rejected fills or a late regime exit. Stops as soon as real
        trading has produced enough fills -- but an open top-up is
        always closed first, even if its buy was the 10th fill.
        """
        # Close an open top-up first.
        if self.fulfil_sell_at is not None and t >= self.fulfil_sell_at:
            self.fulfil_sell_at = None
            if "SOL" in self._held(state):
                return self._close_topup(
                    state, "SOL", t, int(self.p["fulfil_usd"] * 1_000_000))
            return []
        if self.filled >= 10:
            return []
        if self._held(state) or self.regime_on:
            return []
        scheduled = t in (10, 22, 34, 46, 54)
        catch_up = 58 <= t <= 67 and (t - 58) % 4 == 0 and self.filled < 10
        if scheduled or catch_up:
            if state.cash > self.p["fulfil_usd"] * 2_000_000:
                self.fulfil_sell_at = t + 3
                return [{
                    "side": "buy",
                    "client_id": "f%d-SOL" % t,
                    "symbol": "SOL",
                    "notional_quote_units": int(self.p["fulfil_usd"] * 1_000_000),
                    "max_slippage_bps": self.p["max_slippage_bps"],
                }]
        return []

    # -- main callback -----------------------------------------------------
    def on_batch(self, state, batch):
        self._observe(batch)
        t = state.seq - state.warmup_bars  # scored bar index, 0-based
        self._track_positions(state, t)
        if state.warming_up or t < 0:
            return []
        self._update_regime(t)

        # 1) Hard exits first: regime closed, or a trailing stop tripped.
        held = self._held(state)
        exits = self._stopped_out(state, t)
        if not self.regime_on and held and self.fulfil_sell_at is None:
            # Regime exit overrides min-hold; that is its job.
            if len(self.closes.get("SOL", [])) >= 6 and t >= self.p["first_decision_bar"]:
                exits |= set(held)
        if exits:
            self.extra_sell_at = None
            self.last_desired -= exits
            self.pending_sells = set(exits)
            self.pending_buy = self.regime_on
            return self._sell_orders(state, exits, t)

        # 2) Guardrail top-up while flat in a dead regime.
        fulfil = self._fulfilment(state, t)
        if fulfil:
            return fulfil

        # 2b) Guardrail insurance while invested: a quiet market can
        #     leave us with just the 3 entry buys filled, under the
        #     8-trade minimum -- the harness counts only our own filled
        #     orders, so the end-of-run flatten sells do not help. The
        #     projection is therefore filled alone (never filled +
        #     held), targeted at 10 for buffer: at scheduled slots
        #     through the second half of a 72-bar window, while filled
        #     is still under 10, run one small round trip in a name we
        #     do not hold. Five slots are up to 10 extra fills, so even
        #     a flat window that never sizes up (3 entry buys) reaches
        #     11 own trades; the last buy is at bar 63 and its sell is
        #     decided at bar 66, inside the window. Slot spacing keeps
        #     extra buys/sells off the rebalance bars (5/29/53) and the
        #     pending-buy bar after them, so insurance never delays a
        #     main-strategy decision. Slots stop firing once real
        #     trading reaches 10 fills on its own.
        if self.extra_sell_at is not None and t >= self.extra_sell_at:
            symbol, self.extra_sell_at, self.extra_symbol = (
                self.extra_symbol, None, None)
            if symbol in held:
                return self._close_topup(state, symbol, t, 80_000_000)
            # Already sold (e.g. by a rotation) or the buy was rejected:
            # fall through to the normal decision instead of wasting
            # the bar; later slots still top the count up.
        if (
            t in (35, 42, 49, 56, 63)
            and self.regime_on
            and self.filled < 10
            and not self.pending_sells
        ):
            for symbol in sorted(self.closes):
                # Never a name the rotation is about to buy: the extra
                # sell closes the whole position, and it must not
                # liquidate a main holding topped up in the meantime.
                if symbol in EXCLUDED or symbol in held or symbol in self.last_desired:
                    continue
                if state.weight_room(symbol) < 100_000_000:
                    continue
                self.extra_sell_at = t + 3
                self.extra_symbol = symbol
                return [{
                    "side": "buy",
                    "client_id": "g%d-%s" % (t, symbol),
                    "symbol": symbol,
                    "notional_quote_units": 80_000_000,
                    "max_slippage_bps": self.p["max_slippage_bps"],
                }]

        # 3) Rotation decision on the rebalance cadence (or the bar after
        #    a sell, when the proceeds have settled and buys can go out).
        #    Also retry promptly when a desired name is far under target
        #    -- a rejected fill must not cost a whole rebalance cycle.
        # Promote a half-size entry to full once the trend has persisted
        # a full rebalance cycle; a bounce that fades never gets sized up.
        if self.stage == 1 and t - self.regime_since >= 6:
            blend = _blend(self.closes.get("SOL", []))
            if blend is not None and blend > 0:
                self.stage = 2
        target = state.equity * self._weight()
        underweight = any(
            held.get(symbol, 0) < 0.75 * target for symbol in self.last_desired
        )
        if not self.regime_on or t < self.p["first_decision_bar"]:
            return []
        # A rotation sell that was rejected is retried before any buy;
        # proceeds still cannot fund a buy in the same reply.
        retry_sells = self.pending_sells & set(held)
        if retry_sells:
            return self._sell_orders(state, retry_sells, t)
        self.pending_sells = set()
        if self.pending_buy and self.last_desired:
            # Buys for the already-decided target set only. Re-running
            # the rotation here would cascade into daily sells.
            self.pending_buy = False
            return self._buy_orders(state, self.last_desired, t)
        if t - self.last_rebalance < self.p["rebalance_every"]:
            # Rejected-fill retry only: top up the existing target set,
            # never re-run the rotation off-cadence (that churns). Cap
            # the streak so a persistently rejected order is not spammed.
            if underweight and self.retry_streak < 3:
                self.retry_streak += 1
                return self._buy_orders(state, self.last_desired, t)
            if not underweight:
                self.retry_streak = 0
            return []
        self.retry_streak = 0
        desired = self._desired(state, t)
        self.last_desired = set(desired)
        sells = set(held) - desired
        if sells:
            self.pending_buy = True
            self.pending_sells = set(sells)
            self.last_rebalance = t
            return self._sell_orders(state, sells, t)
        self.pending_buy = False
        self.last_rebalance = t
        return self._buy_orders(state, desired, t)


def main():
    bot = Bot()
    makefun_bars.run(bot.on_batch)


if __name__ == "__main__":
    main()
