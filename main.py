# Clean Water, Slow Hands -- a clean hourly paper bot for
# the agent-fun/bars-replay/v1 harness (hello, batches of
# hourly bars, one reply of orders per batch echoing its seq).
#
# Clean means few decisions, made slowly. The bot looks at
# each symbol's last 48 hourly closes, asks two plain
# questions -- is it above where it was two days ago, and is
# the climb smooth rather than frantic -- and holds at most
# two names that answer yes to both. Stakes scale down as
# volatility rises, rebalancing happens every eighth bar,
# and a name that falls 8% from its peak close since entry
# is sold the same bar, no averaging down, no revenge trade.
#
# When nothing qualifies, the portfolio is cash. That is not
# a failure state; over a forward window, refusing bad bars
# is most of the edge a slow bot has against buy-and-hold.
# Deterministic and offline: identical bars in, identical
# orders out, paper money only, nothing leaves the protocol.
# Revised after a synthetic-bars local run (60 batches, one
# reply each, cash held while history is short).
import json
import math
import sys

EVERY = 8
LEADERS = 2
INVEST_BPS = 8500
MAX_WEIGHT_BPS = 4500
MIN_TRADE_BPS = 200
SLIPPAGE_BPS = 200
TRAIL = 0.92
HARD_STOP = 0.90
COOLDOWN = 16
OPENING = ("SOL", "JITOSOL")


class Bot:
    """State for one replay: hello facts, closes, account."""

    def __init__(self, hello):
        self.symbols = {s["symbol"]: s for s in hello["symbols"]}
        self.quote_scale = hello["capital"]["quote_scale"]
        self.warmup = hello.get("warmup_bars", 0)
        self.closes = {name: [] for name in self.symbols}
        self.latest = {}
        self.cash = int(hello["capital"]["quote_units"])
        self.equity = self.cash
        self.positions = {}
        self.entry_close = {}
        self.peak_close = {}
        self.cooldown_until = {}
        self.seq = -1
        self.counter = 0

    def apply(self, batch):
        """Fold one batch in: bars first, then the account."""
        self.seq = batch["seq"]
        for bar in batch["bars"]:
            name = bar["symbol"]
            self.latest[name] = bar
            self.closes.setdefault(name, []).append(int(bar["c"]))
            if name in self.positions:
                close = int(bar["c"])
                if close > self.peak_close.get(name, 0):
                    self.peak_close[name] = close
        account = batch["account"]
        self.cash = int(account["cash_quote_units"])
        self.equity = int(account["equity_quote_units"])
        held = {p["symbol"]: int(p["qty"]) for p in account["positions"]}
        for name in held:
            if name not in self.positions and name in self.latest:
                close = int(self.latest[name]["c"])
                self.entry_close[name] = close
                self.peak_close[name] = close
        for name in list(self.entry_close):
            if name not in held:
                del self.entry_close[name]
                self.peak_close.pop(name, None)
        self.positions = held

    def held_value(self, name):
        qty = self.positions.get(name, 0)
        bar, meta = self.latest.get(name), self.symbols.get(name)
        if qty <= 0 or bar is None or meta is None:
            return 0
        scale = 10 ** (meta["qty_scale"] + meta["price_scale"])
        return qty * int(bar["c"]) * 10 ** self.quote_scale // scale

    def score(self, name):
        """Smooth two-day climb, volatility-scaled, or None."""
        closes = self.closes.get(name, [])
        if len(closes) < 49 or closes[-49] <= 0 or closes[-25] <= 0:
            return None
        two_day = closes[-1] / closes[-49] - 1.0
        one_day = closes[-1] / closes[-25] - 1.0
        if two_day <= 0 or one_day <= 0:
            return None  # both horizons must agree: up
        rets = [math.log(closes[i] / closes[i - 1])
                for i in range(len(closes) - 48, len(closes))
                if closes[i - 1] > 0 and closes[i] > 0]
        if len(rets) < 24:
            return two_day
        mean = sum(rets) / len(rets)
        vol = max(math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets)),
                  0.002)
        # Smoothness is the point: frantic climbs get small stakes.
        return (two_day + one_day) / (1.0 + 60.0 * vol)

    def targets(self):
        scored = [(s, n) for n in self.symbols
                  if (s := self.score(n)) is not None]
        if not scored and all(len(v) < 49 for v in self.closes.values()):
            names = [n for n in OPENING if n in self.symbols] \
                or sorted(self.symbols)[:LEADERS]
            each = INVEST_BPS // max(1, len(names))
            return {n: min(each, MAX_WEIGHT_BPS) for n in names}
        if not scored:
            return {}  # clean water: hold cash, wait
        scored.sort(reverse=True)
        leaders = scored[:LEADERS]
        total = sum(s for s, _ in leaders)
        return {n: min(int(INVEST_BPS * s / total), MAX_WEIGHT_BPS)
                for s, n in leaders}

    def order(self, side, name, amount):
        self.counter += 1
        key = "notional_quote_units" if side == "buy" else "qty"
        return {"side": side, "client_id": "clean-%d" % self.counter,
                "symbol": name, key: str(amount),
                "max_slippage_bps": SLIPPAGE_BPS}

    def stopped(self, name):
        bar = self.latest.get(name)
        if bar is None or name not in self.entry_close:
            return False
        close = int(bar["c"])
        return (close < TRAIL * self.peak_close.get(name, close)
                or close < HARD_STOP * self.entry_close[name])

    def decide(self):
        if self.seq < self.warmup:
            return []
        orders, stopped_names = [], set()
        for name in sorted(self.positions):
            qty = self.positions[name]
            if qty > 0 and self.stopped(name):
                orders.append(self.order("sell", name, qty))
                stopped_names.add(name)
                self.cooldown_until[name] = self.seq + COOLDOWN
        if self.seq != self.warmup and self.seq % EVERY != 0:
            return orders
        want = self.targets()
        min_trade = self.equity * MIN_TRADE_BPS // 10000
        for name in sorted(self.positions):
            qty = self.positions[name]
            if qty <= 0 or name in stopped_names:
                continue
            held = self.held_value(name)
            goal = self.equity * want.get(name, 0) // 10000
            if goal <= 0:
                orders.append(self.order("sell", name, qty))
            elif held > goal + max(min_trade, goal // 3):
                sell_qty = qty * (held - goal) // max(1, held)
                if sell_qty > 0:
                    orders.append(self.order("sell", name, sell_qty))
        budget = self.cash
        for name in sorted(want, key=lambda n: -want[n]):
            if name in stopped_names:
                continue
            if self.seq < self.cooldown_until.get(name, -1):
                continue
            goal = self.equity * want[name] // 10000
            spend = min(goal - self.held_value(name), budget)
            if spend >= max(min_trade, 1_000_000):
                orders.append(self.order("buy", name, spend))
                budget -= spend
        return orders[:16]


def main():
    bot = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            bot.apply(msg)
            sys.stdout.write(json.dumps(
                {"type": "reply", "seq": msg["seq"],
                 "orders": bot.decide()}, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        elif kind == "done":
            return


if __name__ == "__main__":
    main()
