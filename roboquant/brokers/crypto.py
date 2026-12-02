import logging
from decimal import Decimal
from typing import Any, override

import ccxt

from roboquant.brokers.livebroker import LiveBroker
from roboquant.common.account import Account
from roboquant.common.asset import Crypto
from roboquant.common.event import Event
from roboquant.common.monetary import Amount, Currency, Wallet
from roboquant.common.order import Order
from roboquant.common.position import Position
from roboquant.common.timeframe import utcnow

logger = logging.getLogger(__name__)


class CryptoBroker(LiveBroker):
    """
    Broker that supports cryptocurrency exchanges using the ccxt library. Not all exchanges
    support all features, so check the documentation of the exchange you want to use. If a required feature is not supported,
    a `NotSupported` exception will be raised.
    """

    def __init__(self, exchange: ccxt.Exchange, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.__exchange = exchange

    def connect(self):
        # Default implementation for connecting to the crypto exchange
        logger.info("Connecting to crypto exchange...")

    def disconnect(self):
        # Default implementation for disconnecting from the crypto exchange
        logger.info("Disconnecting from crypto exchange...")

    @override
    def _place_order(self, order: Order) -> None:
        # Default implementation for placing an order
        side = "buy" if order.is_buy else "sell"
        amount = float(abs(order.size))
        symbol = order.asset.symbol
        if order.is_mkt_order:
            result: dict[str, Any] = self.__exchange.create_order(
                symbol=symbol, type="market", side=side, amount=amount,
            )
        else:
            result = self.__exchange.create_order(
                symbol=symbol, type="limit", side=side, amount=amount, price=order.limit,
            )
        logger.info("result place order order=%s result=%s", order, result)

    @override
    def _get_account(self, event: Event | None = None) -> Account:
        """
        Sync the account object from the real broker. It requires that following
        methods are supported by your broker:
        - fetch_balance
        - fetch_open_orders
        - fetch_positions
        """
        balance: dict[str, Any] = self.__exchange.fetch_balance()
        free: dict[str, Any] = balance.get("free") or {}
        total: dict[str, Any] = balance.get("total") or {}
        cash = Wallet()
        for currency, value in free.items():
            if value and float(value) > 0:
                cash += Amount(Currency(currency), float(value))

        info: dict[str, Any] = balance.get("info") or {}
        # not every exchange reports buying power; fall back to total collateral in the account currency
        bp_currency = Currency(info.get("currency") or (next(iter(cash.keys()), None)) or "USD")
        bp_value = info.get("buying_power")
        if bp_value is None:
            bp_value = total.get(bp_currency, free.get(bp_currency, 0.0))
        bp = Amount(bp_currency, float(bp_value or 0.0))

        return Account(
            buying_power=bp,
            positions= self._get_positions(),
            orders = self._get_open_orders(),
            last_update=utcnow(),
            cash = cash,
            trades = []
        )

    @override
    def _cancel_order(self, order: Order):
        # Default implementation for cancelling a
        order_id = order.id
        result = self.__exchange.cancel_order(order_id)
        logger.info("Cancelled order order_id=%s result=%s", order_id, result)
        return result

    def _get_open_orders(self) -> list[Order]:
        # Default implementation for retrieving open orders
        orders: list[dict[str, Any]] = self.__exchange.fetch_open_orders()
        result: list[Order] = []
        for order in orders:
            asset = Crypto.from_symbol(order["symbol"])
            size = Decimal(str(order.get("amount") or 0))
            if order["side"] != "buy":
                size = -size
            limit = order.get("price")
            o = Order(asset, size, float(limit) if limit is not None else None, id=str(order.get("id")))
            result.append(o)
        return result

    def _get_positions(self) -> list[Position]:
        result: list[Position] = []
        try:
            positions: list[dict[str, Any]] = self.__exchange.fetch_positions()
        except ccxt.NotSupported as e:
            logger.error(e)
            return result

        for position in positions:
            size = Decimal(str(position.get("amount") or 0))
            asset = Crypto.from_symbol(position["symbol"])
            avg_entry_price = float(position.get("entry_price") or 0.0)
            p = Position(asset, size, avg_entry_price, float("nan"))
            result.append(p)
        return result

    @override
    def _update_order(self, order: Order) -> None:
        # Modify a resting order. Not every exchange supports `editOrder`.
        if not self.__exchange.has.get("editOrder"):
            raise NotImplementedError(f"Exchange {self.__exchange} does not support editing orders")
        side = "buy" if order.is_buy else "sell"
        order_type = "market" if order.is_mkt_order else "limit"
        result = self.__exchange.edit_order(
            order.id,
            symbol=order.asset.symbol,
            type=order_type,
            side=side,
            amount=float(abs(order.remaining)),
            price=order.limit,
        )
        logger.info("result update order order=%s result=%s", order, result)
