import logging
from array import array
from datetime import date, datetime, timezone
from typing import Any

import ccxt

from roboquant.common.asset import Asset, Crypto
from roboquant.common.event import Bar
from roboquant.feeds.memoryfeed import MemoryFeed

logger = logging.getLogger(__name__)


class CryptoFeed(MemoryFeed):
    """Retrieve historic crypto market data using the CCXT library.
    By default, it will retrieve daily data, but you can specify a
    different interval.
    """

    def __init__(
        self,
        exchange: ccxt.Exchange,
        *symbols: str,
        start_date: str | date | datetime = "2025-01-01T00:00:00",
        end_date: str | date | datetime | None = None,
        interval: str = "1d",
    ):
        """
        Create a new CryptoFeed instance
        Args:
            symbols: list of symbols to retrieve
            start_date: the start date of the data to retrieve, default `2025-01-01T00:00:00`
            end_date: the end date of the data to retrieve, default is `None` (today)
            interval: the interval of the data to retrieve, default is `1d` (daily)
        """

        super().__init__()

        if not exchange.has["fetchOHLCV"]:
            raise ValueError(f"Exchange {exchange} does not support fetching OHLCV data")

        start_date = str(start_date)
        end_date = datetime.fromisoformat(str(end_date)).astimezone(timezone.utc) if end_date else None

        for symbol in symbols:
            try:
                asset = self._get_asset(symbol)
                logger.debug("requesting symbol=%s", symbol)
                done = False
                since = exchange.parse8601(start_date)

                while not done:
                    # fetch_ohlcv returns a list of lists, each containing [timestamp, open, high, low, close, volume]
                    rows: list[tuple[Any]] = exchange.fetch_ohlcv(
                        symbol=symbol,
                        timeframe=interval,
                        since=since,
                        limit=None,
                    )

                    if not rows:
                        break

                    for row in rows:
                        dt = datetime.fromtimestamp(row[0] / 1000.0, tz=timezone.utc)
                        if end_date and dt > end_date:
                            done = True
                            break
                        prices = row[1:6]
                        b = Bar(asset, array("f", prices), interval)
                        self._add_item(dt, b)

                    since = row[0] + 1

                    logger.info("retrieved symbol=%s items=%s last=%s", symbol, len(rows), dt)
            except Exception:
                logger.exception("Error retrieving symbol=%s", symbol, exc_info=True)

        self._update()

    def _get_asset(self, symbol: str) -> Asset:
        """Get the asset for the given symbol.
        If a registered asset is found, use that. Otherwise, return an asset of
        the type Crypto.

        Subclasses can override this method to provide a different asset type."""
        if asset := Asset.get_asset(symbol):
            return asset
        return Crypto.from_symbol(symbol)
