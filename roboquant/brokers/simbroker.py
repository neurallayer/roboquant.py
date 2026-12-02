import logging
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from typing import override

from roboquant.brokers.broker import Broker
from roboquant.common.account import Account
from roboquant.common.asset import Asset
from roboquant.common.event import Event, PriceItem, Quote
from roboquant.common.monetary import USD, Amount, Wallet
from roboquant.common.order import Order
from roboquant.common.position import Position
from roboquant.common.trade import Trade

logger = logging.getLogger(__name__)


class SimBroker(Broker):
    """Implementation of a Broker that simulates order execution and can be used in back tests.
    It implements a Netting position strategy, meaning there is always maximum one open position
    per asset.

    This class can be extended to support different types of use-cases, like margin trading.
    """

    def __init__(
        self,
        deposit: Amount = Amount(USD, 1_000_000.0),
        price_type: str = "OPEN",
        slippage: float = 0.0,
        timezone: timezone = timezone.utc,
        fee: Amount = Amount(USD , 0.0)
    ):
        """Create a new SimBroker instance.

        Arguments:
            deposit: The initial deposit of cash in the account. The currency of the deposit is also as the base currency
                for the account. The default is 1,000,000 USD. If there are assets denoted in a different
                currency, a currency converter needs to be configured.
            price_type: The price type to use for the execution, like OPEN, CLOSE, HIGH or LOW. Default is OPEN.
            slippage: The slippage to use for the execution, a percentage value. Default is 0% (0.0)
            timezone: The timezone to use for to determine order expiration when the time in force for
                an order is set to `DAY`. Default is UTC.
            fee: Any additional fee or commmission that applies to each order execution.
        """

        super().__init__()
        self.slippage = slippage
        self.price_type = price_type
        self.deposit = deposit
        self.timezone = timezone
        self.fee = fee
        self.reset()

    def reset(self) -> None:
        """Reset the broker with the cash and buying power set to the initial deposit."""
        self._orders: dict[str, Order] = {}
        self._cash = Wallet(self.deposit)
        self._buying_power = self.deposit
        self._prices : dict [Asset, PriceItem] = {}
        self._positions: dict[Asset, Position] = {}
        self._trades: list[Trade] = []
        self._order_id = 0
        self._last_update : datetime = datetime.fromisoformat("1900-01-01T00:00:00+00:00")

    def _fee(self, asset: Asset, fill: Decimal, price: float, time: datetime) -> float:
        """Calculate any additional fee or commission, the default is zero.

        This is additional to any configured slippage. The slippage
        changes the execution price of the order while the fee only
        affects the cash balance and pnl.

        The returned fee should be denoted in the same currency as the asset.
        """
        return self.fee.convert_to(asset.currency, time)

    def __update_position(self, asset: Asset, fill: Decimal, price: float) -> float:
        """update position based on a fill and return the realized pnl"""
        if fill == 0:
           raise ValueError("fill cannot be zero")

        pos = self._positions.get(asset, Position(asset))

        new_size = pos.size + fill

        # position increase
        if (pos.size >= 0 and fill > 0) or (pos.size <= 0 and fill < 0):
            avg_price = (pos.avg_price * float(pos.size) + price * float(fill)) / float(new_size)
            pnl = 0.0

        # position decrease
        elif (pos.size >= 0 and new_size > 0) or (pos.size <= 0 and new_size < 0):
            avg_price = pos.avg_price
            pnl = asset.value(-fill, price - pos.avg_price)

        # close or switch position side
        else:
            avg_price = price
            pnl = asset.value(pos.size, price - pos.avg_price)

        if new_size:
            self._positions[asset] = Position(asset, new_size, avg_price, pos.mkt_price)
        else:
            del self._positions[asset]

        return pnl

    def __process_fill(self, asset: Asset, fill: Decimal, price: float, time: datetime) -> Trade:
        """Update the account positions, trades and cash based on a new fill"""
        self._cash -= asset.amount(fill, price)
        fee = self._fee(asset, fill, price, time)
        self._cash -= Amount(asset.currency, fee)
        pnl = self.__update_position(asset, fill, price) - fee
        trade = Trade(asset, time, fill, price, pnl)
        return trade

    def _get_execution_price(self, order: Order, item: PriceItem) -> float:
        """Return the execution price to use for an order based on the price item.

        The default implementation is a fixed slippage percentage based on the configured price_type.
        But is the price-item is a `Quote`, it will use the ask- and bid-price instead without
        any additional slippage.
        """
        if isinstance(item, Quote):
            return item.ask_price if order.is_buy else item.bid_price

        price = item.price(self.price_type)
        correction = self.slippage if order.is_buy else -self.slippage
        return price * (1.0 + correction)


    def _get_fill(self, order: Order, price: float) -> Decimal:
        """Simulate a market execution and return the filled size.
        This default implementation always fill the complete order.

        Overwrite this method in a subclass if a different simulation
        is required.
        """
        return order.remaining

    def __update_account_positions(self) -> None:
        """Update the account with the latest known market prices"""
        prices = self._prices
        price_type = self.price_type

        for asset, pos in self._positions.items():
            mkt_price = prices[asset].price(price_type)
            self._positions[asset] = Position(asset, pos.size, pos.avg_price, mkt_price)

    def __next_order_id(self) -> str:
        """Generate a new order id. The order id is a simple integer that is incremented for each new order."""
        result = str(self._order_id)
        self._order_id += 1
        return result

    @override
    def place_orders(self, orders: list[Order]) -> None:
        """Place new orders at this broker. The orders get assigned a unique order-id if there isn't one already.

        Orders that are placed that have already an order-id are either update- or cancellation-orders.

        There is no trading simulation yet performed or an account updated. This is done during the `sync` method.
        Orders placed at time `t`, will be processed during time `t+1`. This protects against future bias.
        """
        for order in orders:
            if order.asset not in self._prices:
               raise ValueError("can only trade in assets that have had price-items")

            if not order.id:
                if order.size == 0:
                    raise  ValueError("order size of a new order cannot be zero")
                order = replace(order, id=self.__next_order_id())

            if order.is_cancellation:
                if order.id in self._orders:
                    del self._orders[order.id]
                else:
                    logger.warning("cancelled order doesn't exist %s", order)
            else:
                self._orders[order.id] = order


    def _order_expired(self, order: Order, time: datetime) -> bool:
        """Check if the order has expired given the provided time"""

        # GTC order never expire
        if order.tif == "GTC" or not order.time:
            return False

        # We are now in the DAY tif branch
        order_date = order.time.astimezone(self.timezone).date()
        exchange_date = time.astimezone(self.timezone).date()

        return exchange_date > order_date

    def __process_orders(self, event: Event) -> list[Trade]:
        """
        Order processing only uses prices from the event, not prices stored in the
        history (`self._price`). So if there is no price in the event for an asset,
        orders for that asset won't be processed.
        """

        if not self._orders:
            return []

        prices = event.price_items
        time = event.time
        orders: dict[str, Order] = {}
        trades: list[Trade] = []

        for order in self._orders.values():

            if self._order_expired(order, time):
                logger.info("expired order %s", order)
                continue

            if item := prices.get(order.asset):
                if not order.time:
                    order = replace(order, time = time)
                price = self._get_execution_price(order, item)
                if order.is_executable(price):
                    fill = self._get_fill(order, price)
                    if fill:
                        logger.info("filled order=%s fill=%s", order, fill)
                        order = replace(order, fill = order.fill + fill)
                        trade = self.__process_fill(order.asset, fill, price, time)
                        trades.append(trade)

            if order.remaining:
                orders[order.id] = order

        self._orders = orders
        return trades

    def _calculate_open_orders(self) -> Wallet:
        """Calculate the buying power required for the open orders.
        Orders that reduce position size don't reserve buying power."""
        result = Wallet()
        for order in self._orders.values():
            if self.__is_increase_position(order):
                price = self._prices[order.asset].price(self.price_type)
                # reserve buying power using the absolute notional, regardless of order side
                result += abs(order.remaining_amount(price))
        return result

    def _calculate_short_positions(self) -> Wallet:
        reserved = Wallet()
        for asset, position in self._positions.items():
            if position.is_short:
                short_value = asset.amount(-position.size, position.mkt_price)
                reserved += short_value
        return reserved

    def close_positions(self) -> Account:
        """Close the open positions in the account using last known market prices.
        Existing open orders will be disguarded and the updated account will be returned.
        """
        orders: list[Order] = []
        for asset, pos in self._positions.items():
            order = Order(asset, - pos.size)
            orders.append(order)
        self._orders = {}
        self.place_orders(orders)
        return self.sync(Event(self._last_update, list(self._prices.values())))

    def __is_increase_position(self, order: Order) -> bool:
        if order.asset not in self._positions:
            return True
        pos = self._positions[order.asset]
        return order.is_buy if pos.is_long else order.is_sell

    def _calculate_buyingpower(self) -> Amount:
        """Calculate the buying power.
        The default implementation uses the following calculation:

        buying_power = cash - open_orders - short_positions
        """
        result = Wallet()
        result += self._cash
        result -= self._calculate_open_orders()
        result -= self._calculate_short_positions()
        return Amount(self.deposit.currency, self._convert(result))

    def _convert(self, wallet: Wallet):
        return wallet.convert_to(self.deposit.currency, self._last_update)

    @override
    def sync(self, event: Event | None = None) -> Account:
        """This will perform the order-execution simulation for the open orders and
        return the updated the account as a result.

        If no event is passed, no orders will be processed and only a new copy of
        the account will be returned.
        """

        if event:
            self._prices.update(event.price_items)
            self._last_update = event.time
            self._trades += self.__process_orders(event)
            self.__update_account_positions()

        return Account(
            buying_power=self._calculate_buyingpower(),
            positions=list(self._positions.values()),
            orders= list(self._orders.values()),
            last_update=self._last_update,
            cash = self._cash,
            trades=self._trades
        )

    def __repr__(self) -> str:
        attrs = " ".join([f"{k}={v}" for k, v in self.__dict__.items() if not k.startswith("_")])
        return f"SimBroker({attrs})"
