from dataclasses import dataclass, replace
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from roboquant.common.asset import Asset
from roboquant.common.monetary import Amount


def _to_decimal(value: Decimal | str | int | float) -> Decimal:
    """Coerce a numeric value to `Decimal` without losing precision."""
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


@dataclass(slots=True, frozen=True)
class Order:
    """
    A trading order for a particular asset. Orders are immutable.

    Each order has a mandatory `size`. Orders with a positive `size` are buy orders, and with a
    negative `size` are sell orders. The optional `limit` price is the maximum price for a buy
    order or the minimum price for a sell order; if not set it is a market order.

    The `tif` (time in force) is optional, and if not set implies the order is valid
    for the DAY. The `info` can hold any arbitrary properties set on the order.

    The `id`, `fill` and `time` properties should only be set by the `Broker`.
    """

    asset: Asset
    """The underlying asset of this order."""

    size: Decimal
    """The size (number of contracts) of the order. Positive for buy orders, negative for sell orders.
    """

    limit: float | None = None
    """The limit price of the order, denoted in the currency of the asset.
    The limit price is the maximum price you are willing to pay for a buy order,
    or the minimum price you are willing to accept for a sell order.
    Make sure to set the limit price in the currency of the asset and not
    to include more decimal places than supported by the broker.
    """

    tif: Literal["GTC", "DAY"] = "DAY"
    """The time in force of the order.
    - `GTC` = Good Till Cancelled,
    - `DAY` = valid for a day only.
    """

    info: dict[str, Any] | None = None
    """Any additional information about the order"""

    id: str = ""
    """The unique id of the order. This is set by the broker only and should not be updated elsewhere.
    The id is an empty string for new orders and set to a non-empty string when the order is placed with the broker.
    The id is used to identify the order when modifying or cancelling it.
    """

    fill: Decimal = Decimal()
    """The filled size of the order, set by the broker only. Just like the size, positive for buy orders,
    negative for sell orders. So the remaining size is `size - fill`"""

    time: datetime | None = None
    """When was the order placed at the exchange, so typically the first trading day after the order was submitted
    to the broker. This is also used to determine when a DAY order has expired."""

    def __post_init__(self):
        # Coerce to Decimal so `is_zero()`/`remaining` arithmetic never fails on int/float/str input
        object.__setattr__(self, "size", _to_decimal(self.size))
        object.__setattr__(self, "fill", _to_decimal(self.fill))
        if self.size.is_zero() and self.id == "":
            raise ValueError("Can only Cancel orders with an Id")

    def cancel(self) -> "Order":
        """
        Create a cancellation order. You can only cancel an order that has already an `id` assigned to it.
        The returned order is a regular order, but with its `size` set to zero. All other properties are kept.

        Returns:
            Order: A new order with the same properties but size set to zero.
        """
        if self.id == "":
            raise ValueError("Can only cancel orders with an already assigned id")

        if self.size.is_zero():
            raise ValueError("Cannot cancel a cancellation order, size has to be non-zero")

        return replace(self, size=Decimal())

    def modify(self, size: Decimal | None = None, limit: float | None = None) -> "Order":
        """
        Create a modify-order.
        You can update the size and/or the limit of an order, assuming the order has an id assigned and
        your broker supports order modification.

        The returned order has the same id as the original order.
        You can only update existing orders that have an id assigned.

        If you want to cancel an order, use the `cancel` method instead.
        The size of an order cannot be changed to zero using this method.

        Args:
            size: The new size of the order.
            limit: The new limit price of the order.

        Returns:
            A new order with the updated size and limit.
        """
        if not self.id:
            raise ValueError("Can only update an order with an assigned id")
        if self.size.is_zero():
            raise ValueError("Cannot modify a cancellation order, size has to be non-zero")

        if size is not None:
            size = _to_decimal(size)
            if size.is_zero():
                raise ValueError("size cannot be set to zero, use order.cancel() to cancel an order")

        size = size if size is not None else self.size
        limit = limit if limit is not None else self.limit
        new_order = replace(self, size=size, limit=limit)

        if self.is_mkt_order != new_order.is_mkt_order:
            raise ValueError("Cannot swap limit and market orders")
        return new_order

    def get_info(self, key: str, default: Any = None) -> Any:
        """
        Get the value of a key in the info dictionary.
        If the key is not present, the default value is returned.
        """
        if self.info is None:
            return default
        return self.info.get(key, default)

    def remaining_amount(self, price: float) -> Amount:
        """
        The remaining contract amount of this order denoted in the currency of the asset.
        If this is not a limit order, the provided price will be used to calculate the
        remaining order amount.

        Returns:
            Amount: The remaining contract value of the order.
        """
        p = price if self.limit is None else self.limit
        return Amount(self.asset.currency, self.asset.value(self.remaining, p))

    @property
    def is_buy(self) -> bool:
        """
        True if this is a BUY order, False otherwise.
        """
        return self.size > 0

    @property
    def is_sell(self) -> bool:
        """
        True if this is a SELL order, False otherwise.
        """
        return self.size < 0

    @property
    def is_limit_order(self) -> bool:
        """
        True if this is a limit order, False otherwise.
        """
        return self.limit is not None

    @property
    def is_mkt_order(self) -> bool:
        """
        True if this is a market order, False otherwise.
        """
        return self.limit is None

    @property
    def remaining(self) -> Decimal:
        """
        The remaining order size that still needs to be filled.
        For SELL orders this will return a negative value if
        the order is not yet completely filled.
        """
        return self.size - self.fill

    @property
    def is_cancellation(self) -> bool:
        """
        True if this is a cancellation order, False otherwise.
        """
        return self.size.is_zero()

    def is_executable(self, price: float) -> bool:
        """Will this order execute given the provided price"""
        if self.limit is None:
            return True

        return price <= self.limit if self.is_buy else price >= self.limit
