"""Kalshi series, the weather station each settles on, and its standard-time offset from UTC (the climate day)."""
from typing import NamedTuple


class City(NamedTuple):
    station: str
    utc: int  # hours, standard time all year: the climate day runs midnight to midnight on it
    first: bool  # listed throughout the exploration period


CITIES = {
    "KXHIGHNY": City("KNYC", -5, True),
    "KXHIGHCHI": City("KMDW", -6, True),
    "KXHIGHMIA": City("KMIA", -5, True),
    "KXHIGHAUS": City("KAUS", -6, True),
    "KXHIGHDEN": City("KDEN", -7, True),
    "KXHIGHPHIL": City("KPHL", -5, True),
    "KXHIGHLAX": City("KLAX", -8, True),
    "KXHIGHTBOS": City("KBOS", -5, False),
    "KXHIGHTDC": City("KDCA", -5, False),
    "KXHIGHTATL": City("KATL", -5, False),
    "KXHIGHTDAL": City("KDFW", -6, False),
    "KXHIGHTPHX": City("KPHX", -7, False),
    "KXHIGHTSFO": City("KSFO", -8, False),
    "KXHIGHTSEA": City("KSEA", -8, False),
    "KXHIGHTLV": City("KLAS", -8, False),
    "KXHIGHTMIN": City("KMSP", -6, False),
    "KXHIGHTNOLA": City("KMSY", -6, False),
    "KXHIGHTOKC": City("KOKC", -6, False),
    "KXHIGHTSATX": City("KSAT", -6, False),
    "KXHIGHTHOU": City("KHOU", -6, False),
}
