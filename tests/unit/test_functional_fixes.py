"""Regression tests for functional errors found during validation.

These tests assert the corrected behaviour; they are not part of a specific
feature area but guard against regressions in the fixes.
"""
import unittest
from array import array
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

from roboquant.brokers.livebroker import LiveBroker
from roboquant.brokers.simbroker import SimBroker
from roboquant.common.account import Account
from roboquant.common.asset import Stock
from roboquant.common.event import Bar, Event
from roboquant.common.monetary import USD, Currency, Wallet
from roboquant.common.order import Order
from roboquant.common.signal import Signal, SignalType
from roboquant.feeds.randomwalk import RandomWalk
from roboquant.strategies.multistrategy import MultiStrategy
from roboquant.strategies.strategy import Strategy
from roboquant.traders.budgettrader import BudgetTrader
from roboquant.traders.simpletrader import SimpleTrader
from typing import override
from roboquant.util.metrics import PNLMetric

A = Stock("AAA")
B = Stock("BBB")
T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2024, 1, 2, tzinfo=timezone.utc)
T2 = datetime(2024, 1, 3, tzinfo=timezone.utc)


def bar(t: datetime, asset: Stock, price: float) -> Event:
    return Event(t, [Bar(asset, array("f", [price, price, price, price, 1000]))])


def empty_account(cash: float = 100_000, t: datetime = T0) -> Account:
    return Account(buying_power=USD(cash), cash=Wallet(USD(cash)), positions=[], orders=[], last_update=t, trades=[])


class TestSimBrokerPnl(unittest.TestCase):
    def test_partial_close_long_sign(self):
        b = SimBroker(deposit=USD(1_000_000))
        b.sync(bar(T0, A, 100.0))
        b.place_orders([Order(A, Decimal(2))])
        acc = b.sync(bar(T1, A, 100.0))
        b.place_orders([Order(A, Decimal(-1))])
        acc = b.sync(bar(T2, A, 110.0))
        self.assertEqual(acc.trades[-1].pnl, 10.0)
        self.assertEqual(acc.realized_pnl().amounts()[0].value, 10.0)
        self.assertEqual(acc.pnl_value(), 20.0)

    def test_partial_close_short_sign(self):
        b = SimBroker(deposit=USD(1_000_000))
        b.sync(bar(T0, A, 100.0))
        b.place_orders([Order(A, Decimal(-2))])
        acc = b.sync(bar(T1, A, 100.0))
        b.place_orders([Order(A, Decimal(1))])
        acc = b.sync(bar(T2, A, 90.0))
        self.assertEqual(acc.trades[-1].pnl, 10.0)
        self.assertEqual(acc.pnl_value(), 20.0)

    def test_open_short_reserves_buying_power(self):
        b = SimBroker(deposit=USD(1_000_000))
        b.sync(bar(T0, A, 100.0))
        b.place_orders([Order(A, Decimal(-100))])
        acc = b.sync(Event(T1, []))  # unfilled open order
        self.assertLess(acc.buying_power.value, 1_000_000)

    def test_pnl_value_asset_filter(self):
        acc = Account(
            buying_power=USD(1000), cash=Wallet(USD(1000)), positions=[], orders=[], last_update=T0,
            trades=[],
        )
        # build via realized trades on two assets
        from roboquant.common.trade import Trade
        acc = replace(acc, trades=[Trade(A, T0, Decimal(1), 100.0, 5.0), Trade(B, T0, Decimal(1), 100.0, -3.0)])
        self.assertEqual(acc.pnl_value(A), 5.0)
        self.assertEqual(acc.pnl_value(B), -3.0)
        self.assertEqual(acc.pnl_value(), 2.0)


class TestLiveBrokerOrders(unittest.TestCase):
    def test_sell_order_fill_sign(self):
        o = LiveBroker._sell_order("x", A, 5, None, 2)
        self.assertEqual(o.size, Decimal(-5))
        self.assertEqual(o.fill, Decimal(-2))
        self.assertEqual(o.remaining, Decimal(-3))

    def test_buy_order_fill_sign(self):
        o = LiveBroker._buy_order("x", A, 5, None, 2)
        self.assertEqual(o.size, Decimal(5))
        self.assertEqual(o.fill, Decimal(2))
        self.assertEqual(o.remaining, Decimal(3))


class TestOrder(unittest.TestCase):
    def test_decimal_coercion(self):
        self.assertEqual(Order(A, Decimal(1)).size, Decimal(1))
        self.assertEqual(Order(A, 1).size, Decimal(1))  # type: ignore
        self.assertEqual(Order(A, 1.5).size, Decimal("1.5"))  # type: ignore
        self.assertEqual(Order(A, "2").size, Decimal(2))  # type: ignore
        self.assertEqual(Order(A, Decimal(1), fill=Decimal(1)).fill, Decimal(1))
        self.assertEqual(Order(A, Decimal(1), fill=1).fill, Decimal(1))  # type: ignore

    def test_zero_size_no_id_rejected(self):
        with self.assertRaises(ValueError):
            Order(A, Decimal(0))
        # cancellation with id is fine
        self.assertTrue(Order(A, Decimal(0), id="x").is_cancellation)

    def test_modify_raises_value_error(self):
        order = Order(A, Decimal(100), 120.0)
        with self.assertRaises(ValueError):
            order.modify(limit=100)  # no id
        order = replace(order, id="123")
        with self.assertRaises(ValueError):
            order.modify(size=Decimal(0))  # size zero
        mkt = Order(A, Decimal(100), id="123")
        with self.assertRaises(ValueError):
            mkt.modify(limit=100)  # cannot swap market->limit

class TestCurrency(unittest.TestCase):
    def test_from_symbol_uppercased(self):
        self.assertEqual(Currency.from_symbol("eur/usd"), Currency("USD"))
        self.assertEqual(Currency.from_symbol("eurusd"), Currency("USD"))
        self.assertEqual(Currency.from_symbol("btc_usdt"), Currency("USDT"))


class TestTraders(unittest.TestCase):
    def test_no_duplicate_same_asset(self):
        acc = empty_account()
        ev = bar(T0, A, 100.0)
        orders = SimpleTrader(max_positions=10).create_orders([Signal.buy(A), Signal.buy(A)], ev, acc)
        self.assertEqual(len(orders), 1)

    def test_budgettrader_exit_no_position(self):
        acc = empty_account()
        ev = bar(T0, A, 100.0)
        t = BudgetTrader(order_value=1000, position_value=10000)
        self.assertEqual(t.create_orders([Signal.sell(A, SignalType.EXIT)], ev, acc), [])

    def test_multistrategy_mean(self):
        class S(Strategy):
            def __init__(self, a: float, b: float) -> None:
                self.a = a
                self.b = b

            @override
            def create_signals(self, event: Event) -> list[Signal]:
                return [Signal(A, self.a), Signal(B, self.b)]

        ms = MultiStrategy(S(1.0, 1.0), S(-1.0, -1.0), signal_filter="mean")
        self.assertEqual(ms.create_signals(Event(T0, [])), [])


class TestMetrics(unittest.TestCase):
    def test_pnlmetric_zero_equity(self):
        pm = PNLMetric()
        empty = Account(buying_power=USD(0), cash=Wallet(), positions=[], orders=[], last_update=T0, trades=[])
        pm.calc(Event(T0, []), empty, [], [])
        r = pm.calc(Event(T1, []), empty, [], [])  # would ZeroDivisionError before
        self.assertTrue(all(isinstance(v, (int, float)) for v in r.values()))

    def test_empty_wallet_convert_to_zero_float(self):
        v = Wallet().convert_to(USD, T0)
        self.assertEqual(v, 0.0)
        self.assertIsInstance(v, float)


class TestFeeds(unittest.TestCase):
    def test_randomwalk_quote_layout_and_seed(self):
        def collect():
            f = RandomWalk(n_assets=1, n_events=3, price_type="quote", seed=123)
            out: list[tuple[float, float, float, float]] = []
            for e in f.play():
                q = e.items[0]
                out.append((q.ask_price, q.ask_volume, q.bid_price, q.bid_volume))
            return out

        first, second = collect(), collect()
        self.assertEqual(first, second)  # seeded reproducible
        for ask, avol, bid, bvol in first:
            self.assertGreaterEqual(ask, bid)  # ask >= bid
            self.assertEqual(avol, bvol)

    def test_randomwalk_bar_seed(self):
        def collect():
            f = RandomWalk(n_assets=1, n_events=3, price_type="bar", seed=123)
            return [[list(x.ohlcv) for x in e.items] for e in f.play()]
        self.assertEqual(collect(), collect())


if __name__ == "__main__":
    unittest.main()
