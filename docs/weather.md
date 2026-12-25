# Third study: selling weather options

Written on 2026-12-24 and committed, with the code and the fitted numbers it names (`weather/`, `weather/frozen.json`), before any
price, trade or result for a day in 2026 was analysed. The 2026 files were still downloading at the time. Seen of them: yearly volumes, row counts
and a few raw records printed to learn the format.

**Why weather.** The first two studies quoted Bitcoin options without ever seeing an order book, so every fill was an assumption about a
quote. Kalshi lists options on tomorrow's high temperature in US cities and publishes the hourly best bid and ask, every trade and every
settlement. Makers pay no fee on these series. The underlying has a free official forecast with its own error bar, and nothing to hedge with.

**The contract.** Six brackets a city and day, such as "55 to 56 degrees". One of them pays $1. The high comes from the National Weather
Service climate report. In 2024 and 2025 settlement agreed with that report on all but one of 4,088 city-days that have one.

**The question.** Can someone who prices the six brackets together, using the public forecast, earn money by selling them, when an order
fills only if somebody traded at a worse price?

## The rule

1. **Forecast.** The National Blend of Models station bulletin: the maximum and its standard deviation. A bulletin is used four hours after
   its nominal time. Centre: corrected by the station's mean error over the last 90 days, shrunk toward zero. Spread: scaled so that the last
   365 days of errors fit. Errors enter two days late. Shape: Student t with 6 degrees of freedom, assumed and never tuned.
2. **Fair value.** Each bracket's price is proportional to (market mid)^a x (forecast probability)^b, scaled so that the six add up to one.
   a and b are fitted by maximum likelihood on 2024 and 2025 in five stretches of the local day and are then frozen.
3. **Order.** Every hour, from the first usable bulletin to 10:00 local standard time on the day itself: if a bracket's best offer is at least 2 cents
   above fair value, offer 50 contracts at that same price for one hour. Never more than 250 per bracket. Never buy.
4. **Fill.** Only trades printed at a price strictly above ours count, up to the size printed there. Everybody ahead of us at our own price
   had traded by then. Hold to settlement.

## What 2024 and 2025 showed

Seven cities. Each quarter was priced with a fit on the days before it, so these numbers are out of sample for a and b, but not for the
choices in the rule.

| | USD a day | 95% interval | Cents a contract |
|---|---:|---|---:|
| **The rule** | **+24.6** | **[14.6, 34.7]** | **+1.21** |
| The same without the forecast (b = 0, a = 1) | -0.9 | [-12.2, 10.6] | -0.04 |
| Quoting all day instead of stopping at 10:00 | +23.0 | [12.2, 33.5] | +0.86 |
| Buying under fair value instead of selling over it | -1.2 | [-10.1, 7.8] | -0.14 |
| Hitting the bid instead, fee paid | +8.8 | [5.2, 12.4] | +1.80 |
| 200 contracts an order | +17.8 | [-15.0, 49.1] | +0.29 |
| 1,000 contracts an order | -146.1 | [-233.4, -63.7] | -1.13 |

**What was tried and chosen here:** selling, buying, or both; margins of 0 to 8 cents (2 made the most a day; 1 to 5 all work); joining
the best price or beating it by a cent (similar; joining assumes less about how others react); all hours or until 10:00, when the thermometer starts to
know more than the bulletin; orders of 10 to 1,000. The first attempt, joining both sides with no fair value, made nothing. So did betting
on the forecast alone against the market.

**It faded.** Cents a contract by quarter of 2025: 2.7, 0.3, 1.6, 0.6.

**A trap in the data.** From 16 January to 9 February 2025 the source has no strike label on 175 brackets, and every one of them is the winner.
Dropping rows with missing labels would have removed the losing sale each time. The labels are rebuilt from the tickers.

## The test

**Period.** 2026-01-01 to 2026-12-23, one run, all twenty cities, thirteen of which started in 2026. No rule changes after it.

**Primary measure.** USD a day over all calendar days, with a 95% interval from 10,000 draws of whole weeks (seed 20261224). The rule
**works on paper** if the interval is above 0, **fails** if below, else **unresolved**.

**Secondary, one-sided, Holm over the three.** (1) Hitting the quoted bid and paying the fee, which assumes nothing about queues, makes
money. (2) The fair value has a lower log loss than the market's own prices. (3) Everybody who had an order resting, taken together and per contract that
really traded, made money.

**Reported whatever they show.** The seven old cities and the new ones apart; without the forecast; buying; all day; first in
the queue; margins; sizes; by price, hour, quarter and city; without the five best days; the most money at stake in a day.

## Limits known in advance

Quotes are the last ones of each hour. The bid's size is not known, so hitting it for 50 contracts is assumed. Nobody reacts to our orders. The strict rule
misses fills at our own price, which are the better ones. Orders are cancelled only on the hour. Dollars are small because the size
is: this is a market where 200 contracts an order is already too many. The author knew that prediction markets are said to overprice long shots.

# Amendment, after a first run that stopped in May

Written on 2026-12-24, after a first run and before any result from 6 May 2026 on was computed.

The first run priced only 2,127 city-days and traded nothing after 5 May. On 6 May the Weather Service moved the hour on its bulletins from
01, 07, 13 and 19 UTC to 00, 06, 12 and 18, and the code matched the hour exactly, so there was no forecast from then on. The code now
accepts either label. The decision times, the rule and the fitted numbers are the same. Loading now stops if a month lacks forecasts.

The first run is kept in `results/weather/first_run/`. For 1 January to 5 May it showed +29.4 USD a day over the 357 days of the period [7.4,
53.5], and all three secondary questions passed. The second run covers the whole period, as planned. The days from 6 May are also reported alone, because
nobody had seen them when the fix was made.
