import random
from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar

import pandas as pd


def utcnow() -> datetime:
    """Return the current datetime in the UTC timezone."""
    return datetime.now(timezone.utc)

def value_to_utc(value: int|str|datetime) -> datetime:
    """Convert a value to a datatime with timezone UTC.
    The value is expected to be:
    - a year (int)
    - an ISO 8601 formated string
    - a datetime object
    """
    if isinstance(value, int):
        value = f"{value}0101"
    value = datetime.fromisoformat(value) if isinstance(value,str) else value
    # naive datetimes are assumed to already be in UTC (not local time)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


class Timeframe:
    """A timeframe represents a period in time with a specific start- and end-datetime. Timeframes are immutable.

    Internally it stores the start and end times as Python datetime objects with the timezone always set to `UTC`.
    """

    __slots__ = "start", "end", "inclusive"

    EMPTY: ClassVar["Timeframe"]
    """Represents an empty timeframe, with a start- and end-time
    set to the same value."""

    INFINITE: ClassVar["Timeframe"]
    """Represents an infinite timeframe, with a start time set to the year 1900
    and an end time set to the year 2200."""

    def __init__(self, start: datetime, end: datetime, inclusive: bool =False):
        """
        Create a new timeframe. The start- and end-datetime will be stored in the UTC timezone.

        Args:
            start (datetime): Start datetime, this is always inclusive.
            end (datetime): End datetime.
            inclusive (bool): Should the end datetime be inclusive, default is False.
        """
        # naive datetimes are assumed to already be in UTC (not local time)
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        if end.tzinfo is None:
            end = end.replace(tzinfo=timezone.utc)
        self.start: datetime = start.astimezone(timezone.utc)
        self.end: datetime = end.astimezone(timezone.utc)
        self.inclusive: bool = inclusive

        if self.start > self.end:
            raise ValueError("start > end")

    @classmethod
    def fromisoformat(cls, start: str, end: str, inclusive : bool =False) -> "Timeframe":
        """
        Create an instance of Timeframe based on a start- and end-datetime in ISO 8601 format.
        Like all Timeframes, the resulting timeframe will have the timezone set to UTC.

        Args:
            start (str): Start datetime in ISO 8601 format.
            end (str): End datetime in ISO 8601 format.
            inclusive (bool): Should the end datetime be inclusive, default is False.

        Returns:
            Timeframe: A new Timeframe instance.

        Usage:
            tf1 = Timeframe.fromisoformat("2021-01-01T00:12:00+00:00", "2021-01-02T00:13:00+00:00", True)
            tf2 = Timeframe.fromisoformat("2021-01-01", "2022-01-01", False)
        """
        s = datetime.fromisoformat(start)
        e = datetime.fromisoformat(end)
        return cls(s, e, inclusive)

    def is_empty(self) -> bool:
        """
        Return true if this is an empty timeframe, so a timeframe that cannot hold events.

        Returns:
            bool: True if the timeframe is empty, False otherwise.
        """
        return self.start == self.end and not self.inclusive

    @staticmethod
    def previous(duration: timedelta | str, inclusive : bool = False) -> "Timeframe":
        """
        Convenient method to create a historic timeframe.

        Args:
            duration: how long in the past should the timeframe extend
            inclusive (bool): Should the end datetime be inclusive, default is False.

        Returns:
            Timeframe: A new Timeframe instance.

        Usage:
            tf = Timeframe.previous(timedelta(days=365))
            tf = Timeframe.previous("365 days")
        """
        if isinstance(duration, str):
            duration = pd.to_timedelta(duration)

        end = datetime.now(timezone.utc)
        start = end - duration
        return Timeframe(start, end, inclusive)

    @staticmethod
    def next(duration: timedelta | str, inclusive : bool = False) -> "Timeframe":
        """
        Convenient method to create a future timeframe.
        The start date is now.

        For example, if you want a timeframe for next three hours: `tf = Timeframe.next(timedelta(hours=3))`

        Args:
            duration: how long in the future should the timeframe extend.
            inclusive (bool): Should the end datetime be inclusive, default is False.

        Returns:
            Timeframe: A new Timeframe instance.

        Usage:
        ```
        tf = Timeframe.next(timedelta(minutes=30))
        tf = Timeframe.next("300 days")
        ```
        """

        if isinstance(duration, str):
            duration = pd.to_timedelta(duration)

        start = datetime.now(timezone.utc)
        end = start + duration
        return Timeframe(start, end, inclusive)

    def __contains__(self, dt: datetime) -> bool:
        """
        Check if a datetime is within the timeframe.

        Args:
            dt (datetime): The datetime to check.

        Returns:
            bool: True if the datetime is within the timeframe, False otherwise.
        """
        if self.inclusive:
            return self.start <= dt <= self.end
        return self.start <= dt < self.end

    def __repr__(self) -> str:
        """
        Return a string representation of the timeframe.

        Returns:
            str: String representation of the timeframe.
        """
        format_str = "%Y-%m-%d %H:%M:%S"
        return self.strftime(format_str)

    @property
    def duration(self) -> timedelta:
        """
        Return the duration of this timeframe expressed as timedelta.

        Returns:
            timedelta: Duration of the timeframe.
        """
        return self.end - self.start

    def annualize(self, rate: float) -> float:
        """
        Annualize the rate for this timeframe.

        Args:
            rate (float): The rate to annualize.

        Returns:
            float: The annualized rate.

        Note:
            At least 1 week is required to calculate annualized return.
        """

        if self.duration < timedelta(weeks=1):
            return float("NaN")

        years = timedelta(days=365) / self.duration
        return (1.0 + rate) ** years - 1.0

    def prepend(self, duration: timedelta | str) -> "Timeframe":
        """Append a duration to this timeframe and return the new timeframe
        """

        if isinstance(duration, str):
            duration = pd.to_timedelta(duration)

        return Timeframe(self.start - duration, self.end, self.inclusive)

    def append(self, duration: timedelta | str) -> "Timeframe":
        """Append a duration to this timeframe and return the new timeframe
        """

        if isinstance(duration, str):
            duration = pd.to_timedelta(duration)

        return Timeframe(self.start, self.end + duration, self.inclusive)


    def split(self, n: int | timedelta) -> list["Timeframe"]:
        """
        Split the timeframe in sequential equal parts and return the resulting list of timeframes.

        Args:
            n (int | timedelta): The number of parts or the duration of each part.

        Returns:
            list[Timeframe]: List of resulting timeframes.

        Note:
            The parameter `n` can be a number, a timedelta instance or other types like `relativedelta` that support
            datetime calculations. The last returned timeframe can be shorter than the provided timedelta.
        """

        period = self.duration / n if isinstance(n, int) else n
        end = self.start
        result: list[Timeframe] = []
        while end < self.end:
            start = end
            end = start + period
            result.append(Timeframe(start, end, False))

        if result:
            last = result[-1]
            last.inclusive = self.inclusive
            last.end = self.end
        return result

    def sample(self, n: int, duration: timedelta | str) -> list["Timeframe"]:
        """
        Sample one or more timeframes of `duration` length with replacements from this timeframe.

        Args:
            n (int): The number of samples to generate, default is 1.
            duration (timedelta | str): The duration of each sample.

        Returns:
            list[Timeframe]: List of sampled timeframes.

        Raises:
            ValueError: If the sample duration is too large for this timeframe.

        Note:
            The returned list can contain duplicates and the resulting timeframes can overlap.
        """

        if isinstance(duration, str):
            duration = pd.to_timedelta(duration)

        result: list[Timeframe] = []
        end = self.end - duration
        if end < self.start:
            raise ValueError("sample duration is too long for this timeframe")

        while len(result) < n:
            start = random.uniform(self.start.timestamp(), end.timestamp())
            start_dt = datetime.fromtimestamp(start, timezone.utc)
            tf = Timeframe(start_dt, start_dt + duration)
            result.append(tf)
        return result

    def strftime(self, format: str) -> str:
        """
        Return a string representation of the timeframe using the
        provided format. See also :func:`datetime.strftime`

        Returns:
            str: String formatter of the timeframe.
        """
        if self.is_empty():
            return "EMPTY"

        if self == Timeframe.INFINITE:
            return "INFINITE"

        last_char = ']' if self.inclusive else '>'
        return f"[{self.start.strftime(format)} ― {self.end.strftime(format)}{last_char}"


    def __eq__(self, other: Any) -> bool:
        """
        Check if two timeframes are equal.

        Args:
            other (Any): The other timeframe to compare.

        Returns:
            bool: True if the timeframes are equal, False otherwise.
        """
        if isinstance(other, Timeframe):
            return self.start == other.start and self.end == other.end and self.inclusive == other.inclusive

        return False


Timeframe.EMPTY = Timeframe.fromisoformat("1900-01-01T00:00:00+00:00", "1900-01-01T00:00:00+00:00", False)
Timeframe.INFINITE = Timeframe.fromisoformat("1900-01-01T00:00:00+00:00", "2200-01-01T00:00:00+00:00", True)


class MarketMilestones:
    """
    This class containes the timeframes for some significant period in trading history that can be used
    to run a back test against and see how a strategy would hold under such circunstances.
    """

    BLACK_MONDAY_1987 = Timeframe.fromisoformat("1987-10-19T14:30:00Z", "1987-10-19T21:00:00Z")
    FINANCIAL_CRISIS_2008 = Timeframe.fromisoformat("2008-09-08T00:00:00Z", "2009-03-10T00:00:00Z")
    TEN_YEAR_BULL_MARKET_2009 = Timeframe.fromisoformat("2009-03-10T00:00:00Z", "2019-03-10T00:00:00Z")
    FLASH_CRASH_2010 = Timeframe.fromisoformat("2010-05-06T19:30:00Z", "2010-05-06T20:15:00Z")
    CORONA_CRASH_2020 = Timeframe.fromisoformat("2020-02-17T00:00:00Z", "2020-03-17T00:00:00Z")
