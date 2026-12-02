from statistics import mean
from typing import Literal, override

from roboquant.common.asset import Asset
from roboquant.common.event import Event
from roboquant.common.signal import Signal
from roboquant.strategies.strategy import Strategy


class MultiStrategy(Strategy):
    """Combine multiple strategies into one.

    The MultiStrategy provides additional control on how to handle conflicting signals
    for the same asset via the signal_filter:

    - first: in case of multiple signals for the same asset, the first one prevails.
    - last:  in case of multiple signals for the same asset, the last one prevails.
    - mean: return the mean of the signal ratings. All signals will be `ENTRY_EXIT`.
        If the mean is 0, no signal will be created for that asset.
    - none: return all signals and don't handle conflicts. This is also the default.
    """

    def __init__(
        self,
        *strategies: Strategy,
        signal_filter: Literal["last", "first", "none", "mean"] = "none"
    ):
        super().__init__()
        self.strategies = list(strategies)
        self.filter = signal_filter

    @override
    def create_signals(self, event: Event) -> list[Signal]:
        signals: list[Signal] = []
        for strategy in self.strategies:
            signals += strategy.create_signals(event)

        match self.filter:
            case "none":
                return signals
            case "last":
                d = {s.asset: s for s in signals}
                return list(d.values())
            case "first":
                d = {s.asset: s for s in reversed(signals)}
                return list(d.values())
            case "mean":
                result: list[Signal] = []
                grouped: dict[Asset, list[float]] = {}
                order: list[Asset] = []  # preserve first-seen order
                for signal in signals:
                    if signal.asset not in grouped:
                        grouped[signal.asset] = []
                        order.append(signal.asset)
                    grouped[signal.asset].append(signal.rating)
                for asset in order:
                    rating = mean(grouped[asset])
                    if rating:
                        result.append(Signal(asset, rating))
                return result
            case _:
                raise ValueError("unsupported signal filter")
