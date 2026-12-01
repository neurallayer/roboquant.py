import logging
import threading
from array import array
from datetime import datetime, timedelta
from typing import Any, Literal, override

import numpy as np
from alpaca.data import DataFeed
from alpaca.data.enums import Adjustment
from alpaca.data.historical.crypto import CryptoHistoricalDataClient
from alpaca.data.historical.stock import StockHistoricalDataClient
from alpaca.data.live.crypto import CryptoDataStream
from alpaca.data.live.option import OptionDataStream
from alpaca.data.live.stock import StockDataStream
from alpaca.data.models.bars import Bar as AlpacaBar
from alpaca.data.models.bars import BarSet
from alpaca.data.models.quotes import Quote as AlpacaQuote
from alpaca.data.models.quotes import QuoteSet
from alpaca.data.models.trades import Trade as AlpacaTrade
from alpaca.data.models.trades import TradeSet
from alpaca.data.requests import (
    CryptoBarsRequest,
    CryptoTradesRequest,
    StockBarsRequest,
    StockQuotesRequest,
    StockTradesRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.trading.enums import AssetClass

from roboquant.common.asset import Asset, Crypto, Option, Stock
from roboquant.common.event import Bar, Event, PriceItem, Quote, TradePrice
from roboquant.common.monetary import USD
from roboquant.feeds.memoryfeed import MemoryFeed
from roboquant.feeds.livefeed import LiveFeed
from roboquant.common.timeframe import value_to_utc

logger = logging.getLogger(__name__)


def _get_asset(symbol: str | None, asset_class: AssetClass | None) -> Asset:
    """Convert an Alpaca asset to a roboquant asset based on
    its symbol name and asset class.
    """
    assert symbol and asset_class, "no symbol found or asset class parsed"

    if asset := Asset.get_asset(symbol):
        return asset

    match asset_class:
        case AssetClass.US_EQUITY:
            return Stock(symbol, USD)
        case AssetClass.CRYPTO:
            return Crypto.from_symbol(symbol)
        case AssetClass.US_OPTION:
            return Option(symbol, USD)
        case AssetClass.CRYPTO_PERP:
            return Crypto.from_symbol(symbol)


class AlpacaLiveFeed(LiveFeed):
    """Subscribe to live market data for stocks, cryptocurrencies or options.

    Args:
        api_key (str): The API key for Alpaca.
        secret_key (str): The secret key for Alpaca.
        market (Literal["iex", "sip", "crypto", "option"], optional): The market to subscribe to. Defaults to "iex".
    """

    __one_minute = str(timedelta(minutes=1))

    def __init__(self, api_key: str, secret_key: str, market: Literal["iex", "sip", "crypto", "option"] = "iex") -> None:
        super().__init__()

        assert market in ["iex", "sip", "crypto", "option"], "invalid market"

        self.stream: StockDataStream | CryptoDataStream | OptionDataStream

        match market:
            case "sip":
                self.stream = StockDataStream(api_key, secret_key, feed=DataFeed.SIP)
                self.asset_class = AssetClass.US_EQUITY
            case "iex":
                self.stream = StockDataStream(api_key, secret_key, feed=DataFeed.IEX)
                self.asset_class = AssetClass.US_EQUITY
            case "crypto":
                self.stream = CryptoDataStream(api_key, secret_key)
                self.asset_class = AssetClass.CRYPTO
            case "option":
                self.stream = OptionDataStream(api_key, secret_key)
                self.asset_class = AssetClass.US_OPTION

        thread = threading.Thread(None, self.stream.run, daemon=True)
        thread.start()

    async def close(self):
        """Close the live feed connection stream."""
        await self.stream.close()

    def __put_item(self, time: datetime, item: PriceItem):
        event = Event(time, [item])
        self._put(event)

    def __get_asset(self, symbol: str, asset_class: AssetClass):
        asset = self.get_asset(symbol)
        if asset is None:
            asset = _get_asset(symbol, asset_class)
            self.register(symbol, asset)
        return asset

    async def __handle_trades(self, data: AlpacaTrade | Any):
        asset = self.__get_asset(data.symbol, self.asset_class)
        item = TradePrice(asset, data.price, data.size)
        self.__put_item(data.timestamp, item)

    async def __handle_bars(self, data: AlpacaBar | Any):
        asset = self.__get_asset(data.symbol, self.asset_class)
        item = Bar(asset, array("f", [data.open, data.high, data.low, data.close, data.volume]), self.__one_minute)
        self.__put_item(data.timestamp, item)

    async def __handle_quotes(self, data: AlpacaQuote | Any):
        asset = self.__get_asset(data.symbol, self.asset_class)
        item = Quote(asset, array("f", [data.ask_price, data.ask_size, data.bid_price, data.bid_size]))
        self.__put_item(data.timestamp, item)

    @override
    def assets(self) -> set[Asset]:
        return set()

    def subscribe_trades(self, *symbols: str):
        """Subscribe to trade data for the given symbols.

        Args:
            *symbols (str): The symbols to subscribe to.
        """
        self.stream.subscribe_trades(self.__handle_trades, *symbols)

    def subscribe_quotes(self, *symbols: str):
        """Subscribe to quote data for the given symbols.

        Args:
            *symbols (str): The symbols to subscribe to.
        """
        self.stream.subscribe_quotes(self.__handle_quotes, *symbols)

    def subscribe_bars(self, *symbols: str):
        """Subscribe to bar data for the given symbols.

        Args:
            *symbols (str): The symbols to subscribe to.
        """
        if not isinstance(self.stream, OptionDataStream):
            self.stream.subscribe_bars(self.__handle_bars, *symbols)
        else:
            logger.warning("cannot subscribe to bars for options")


class _AlpacaHistoricFeed(MemoryFeed):
    """Base class for Alpaca historic feeds.
    This class is not intended to be used directly."""

    def _process_bars(self, bar_set: BarSet, freq: str, asset_class: AssetClass):
        for symbol, data in bar_set.data.items():
            asset = _get_asset(symbol, asset_class)
            for d in data:
                time = d.timestamp
                ohlcv = array("f", [d.open, d.high, d.low, d.close, d.volume])
                item = Bar(asset, ohlcv, freq)
                super()._add_item(time, item)

    def _process_trades(self, trade_set: TradeSet, asset_class: AssetClass):
        for symbol, data in trade_set.data.items():
            asset = _get_asset(symbol, asset_class)
            for d in data:
                time = d.timestamp
                item = TradePrice(asset, d.price, d.size)
                super()._add_item(time, item)

    def _process_quotes(self, quote_set: QuoteSet, asset_class: AssetClass):
        for symbol, data in quote_set.data.items():
            asset = _get_asset(symbol, asset_class)
            for d in data:
                time = d.timestamp
                arr = array("f", [d.ask_price, d.ask_size, d.bid_price, d.bid_size])

                if np.all(arr):
                    # on rare occasions values are missing and have 0.0 as a value
                    item = Quote(asset, arr)
                    super()._add_item(time, item)


class AlpacaHistoricStockFeed(_AlpacaHistoricFeed):
    """Get historic stock prices from Alpaca.

    Support for bars, trades and quotes.

    Args:
        api_key (str): The API key for Alpaca.
        secret_key (str): The secret key for Alpaca.
        feed (DataFeed, optional): The data feed to use. Defaults to DataFeed.IEX.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, api_key: str, secret_key: str, feed: DataFeed = DataFeed.IEX, **kwargs: Any):
        super().__init__()
        self.client = StockHistoricalDataClient(api_key, secret_key, **kwargs)
        self.feed = feed

    def retrieve_bars(
        self,
        *symbols: str,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        resolution: TimeFrame | None = None,
        adjustment: Adjustment = Adjustment.ALL,
    ):
        """Retrieve bar data for the given symbols.

        Args:
            *symbols: The symbols to retrieve bar data for.
            start (datetime, optional): The start time for the data. Defaults to None.
            end (datetime, optional): The end time for the data. Defaults to None.
            resolution (TimeFrame, optional): The resolution of the data. Defaults to None.
            adjustment (Adjustment, optional): The adjustment type. Defaults to Adjustment.ALL.
        """
        resolution = resolution or TimeFrame(amount=1, unit=TimeFrameUnit(TimeFrameUnit.Day))
        start = value_to_utc(start) if start is not None else start
        end = value_to_utc(end) if end is not None else end
        req = StockBarsRequest(
            symbol_or_symbols=list(symbols), timeframe=resolution, start=start, end=end, adjustment=adjustment, feed=self.feed
        )
        res = self.client.get_stock_bars(req)
        assert isinstance(res, BarSet)
        freq = str(resolution)
        self._process_bars(res, freq, AssetClass.US_EQUITY)
        self._update()

    def retrieve_trades(self, *symbols: str, start: datetime | str | None = None, end: datetime | str | None = None):
        """Retrieve trade data for the given symbols.

        Args:
            *symbols: The symbols to retrieve trade data for.
            start (datetime, optional): The start time for the data. Defaults to None.
            end (datetime, optional): The end time for the data. Defaults to None.
        """
        start = value_to_utc(start) if start is not None else start
        end = value_to_utc(end) if end is not None else end
        req = StockTradesRequest(symbol_or_symbols=list(symbols), start=start, end=end, feed=self.feed)
        res = self.client.get_stock_trades(req)
        assert isinstance(res, TradeSet)
        self._process_trades(res, AssetClass.US_EQUITY)
        self._update()

    def retrieve_quotes(self, *symbols: str, start: datetime | str | None = None, end: datetime | str | None = None):
        """Retrieve quote data for the given symbols.

        Args:
            *symbols (str): The symbols to retrieve quote data for.
            start (datetime, optional): The start time for the data. Defaults to None.
            end (datetime, optional): The end time for the data. Defaults to None.
        """
        start = value_to_utc(start) if start is not None else start
        end = value_to_utc(end) if end is not None else end
        req = StockQuotesRequest(symbol_or_symbols=list(symbols), start=start, end=end, feed=self.feed)
        res = self.client.get_stock_quotes(req)
        assert isinstance(res, QuoteSet)
        self._process_quotes(res, AssetClass.US_EQUITY)
        self._update()


class AlpacaHistoricCryptoFeed(_AlpacaHistoricFeed):
    """Get historic cryptocurrency prices from Alpaca.

    Support for bars and trades.

    Args:
        api_key (str): The API key for Alpaca.
        secret_key (str): The secret key for Alpaca.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, api_key: str, secret_key: str, **kwargs: Any):
        super().__init__()
        self.client = CryptoHistoricalDataClient(api_key, secret_key, **kwargs)

    def retrieve_bars(
        self,
        *symbols: str,
        start: datetime | str | None = None,
        end: datetime | str | None = None,
        resolution: TimeFrame | None = None,
    ):
        """Retrieve bar data for the given symbols.

        Args:
            *symbols: The symbols to retrieve bar data for.
            start (datetime, optional): The start time for the data. Defaults to None.
            end (datetime, optional): The end time for the data. Defaults to None.
            resolution (TimeFrame, optional): The resolution of the data. Defaults to None.
        """
        start = value_to_utc(start) if start is not None else start
        end = value_to_utc(end) if end is not None else end
        resolution = resolution or TimeFrame(amount=1, unit=TimeFrameUnit(TimeFrameUnit.Day))
        req = CryptoBarsRequest(symbol_or_symbols=list(symbols), timeframe=resolution, start=start, end=end)
        res = self.client.get_crypto_bars(req)
        assert isinstance(res, BarSet)
        freq = str(resolution)
        self._process_bars(res, freq, AssetClass.CRYPTO)
        self._update()

    def retrieve_trades(self, *symbols: str, start: datetime | str | None = None, end: datetime | str | None = None):
        """Retrieve trade data for the given symbols.

        Args:
            *symbols: The symbols to retrieve trade data for.
            start (datetime, optional): The start time for the data. Defaults to None.
            end (datetime, optional): The end time for the data. Defaults to None.
        """
        start = value_to_utc(start) if start is not None else start
        end = value_to_utc(end) if end is not None else end
        req = CryptoTradesRequest(symbol_or_symbols=list(symbols), start=start, end=end)
        res = self.client.get_crypto_trades(req)
        assert isinstance(res, TradeSet)
        self._process_trades(res, AssetClass.CRYPTO)
        self._update()
