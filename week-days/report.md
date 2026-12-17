# Weekday tokens in the freqtest47 tokenizer

freqtest47 (t-freqtest47) uses the pile_4l **GPT-NeoX tokenizer** (vocab 50,277). I searched the whole
vocab for tokens that can refer to a weekday.
In token names, `␣` marks a blank space: `␣Monday` is the token " Monday" with a leading space, which is
a different token from `Monday`.

What I searched for:

- **full day names** (`Monday`, `␣Sundays`, ...);
- **abbreviations** in any case (Mon/Tue/Wed/Thu/Thur/Fri/Sat/Sun, `MON`, `SAT`, ...);
- **sub-word pieces** that weekday spellings get split into. For example `wednesday` → `wed`+`nesday`,
  `␣Mondays` → `␣Mond`+`ays`, `TUESDAY` → `T`+`UES`+`DAY`, `␣friday` → `␣fr`+`iday`.

No single-token weekday names exist in other languages (Montag, lundi, lunes, ... are all multi-token).
There are also no tokens for `Tues`, `Thurs`, `Weds` or `␣weekday` (they split as `␣T`+`ues`,
`␣Th`+`urs`, `␣W`+`eds`, `␣week`+`day`).

**Weekday share** is how often the token actually means a weekday in the Pile. It is measured over up to
5,000 random occurrences in train shard 0 of the training data (124.8M tokens):

- I rebuild the word the token sits in.
- **Full-name use:** the word is a weekday name.
- **Abbreviation use:** the word is a day abbreviation *and* the ±10-token context looks like a date
  (another day word, a month, `hh:mm`, or a day number right after it).

The abbreviation part is a heuristic estimate. It undercounts slightly where HTML stripping glued words
together (`commentsTue`, `respondFri`).

## Counts

- **58** weekday-candidate tokens. Of these, **24** mean a weekday most of the
  time (share ≥ 0.5), **12** sometimes (0.1–0.5), and **22** rarely (< 0.1).
- All 15 full-name tokens are near-pure (0.96–1.00): the 7 capitalised names, each with and without a
  leading space, plus `␣Sundays`. There are no lowercase or ALL-CAPS full-name tokens.
- The cleanest abbreviations are Tue/Thu (0.6–0.9). Wed/Fri are about half weekday, half other words
  (Wedding, Friar). Mon/Sat/Sun are mostly other things (Monitoring, Satellite, the sun), and lowercase
  forms almost never mean a weekday.

## Mostly weekday (share ≥ 0.5)

| id | token | kind | count (shard 0) | weekday share | most common words containing it |
|---:|---|---|---:|---:|---|
| 7216 | `␣Monday` | full | 2,024 | 1.00 | Monday (100%); Mondayised (0%); MondayTuesdayThursday (0%) |
| 26788 | `Monday` | full | 626 | 0.96 | Monday (96%); MondayAugust (0%); getNearestMonday (0%); getNasteMonday (0%); etNasteMonday (0%) |
| 7948 | `␣Tuesday` | full | 1,753 | 1.00 | Tuesday (100%); TuesdayKonya (0%) |
| 28266 | `Tuesday` | full | 663 | 0.98 | Tuesday (98%); GivingTuesday (1%); thanTuesday (0%); EarthTuesday (0%); shopsTuesday (0%) |
| 8330 | `␣Wednesday` | full | 1,589 | 1.00 | Wednesday (100%); WednesdayMagicalhttp (0%) |
| 28781 | `Wednesday` | full | 618 | 0.97 | Wednesday (97%); onWednesday (0%); PreviewWednesday (0%); MacyWednesday (0%); GetFourthWednesday (0%) |
| 8216 | `␣Thursday` | full | 1,783 | 1.00 | Thursday (100%) |
| 28549 | `Thursday` | full | 573 | 0.97 | Thursday (97%); RubyThursday (1%); 7ThursdayEphesus (0%); ThrowbackThursday (0%); ChinaThursday (0%) |
| 6794 | `␣Friday` | full | 2,393 | 1.00 | Friday (100%); Fridayhttp (0%); Fridayfeels (0%) |
| 25897 | `Friday` | full | 644 | 0.98 | Friday (98%); onlyFriday (0%); nFriday (0%); 30amFriday (0%); 21Friday (0%) |
| 7814 | `␣Saturday` | full | 2,112 | 1.00 | Saturday (100%); SaturdayMarch (0%); SaturdayGARDEN (0%); SaturdayEXHIBITION (0%); Saturdaywhere (0%) |
| 28007 | `Saturday` | full | 473 | 0.97 | Saturday (97%); 7Saturday (0%); Saturdayhttps (0%); curfewSaturday (0%); CinemaSaturday (0%) |
| 6926 | `␣Sunday` | full | 2,456 | 1.00 | Sunday (100%); SundayFri (0%); SundayMUSICALE (0%); SundayF (0%); Sundayís (0%) |
| 27180 | `Sunday` | full | 527 | 0.97 | Sunday (97%); GallerySunday (1%); curfewSunday (0%); SelectSunday (0%); wesleySunday (0%) |
| 45999 | `␣Sundays` | full | 119 | 1.00 | Sundays (100%) |
| 6461 | `onday` | fragment | 80 | 0.74 | monday (74%); noonday (16%); mondaynighttalk (2%); SondayPrep (2%); Wonday (2%) |
| 7131 | `uesday` | fragment | 25 | 1.00 | tuesday (100%) |
| 7502 | `nesday` | fragment | 21 | 0.86 | wednesday (86%); avednesday (5%); Weddnesday (5%); nesday (5%) |
| 7376 | `ursday` | fragment | 30 | 0.90 | thursday (90%); Mursday (7%); Satursday (3%) |
| 7023 | `aturday` | fragment | 9 | 0.89 | saturday (89%); Caturday (11%) |
| 40915 | `␣Tue` | abbrev | 126 | 0.88 | Tue (90%); Tuecke (2%); Tueba (2%); Tuebingen (2%); Tuepkers (2%) |
| 50110 | `Tue` | abbrev | 243 | 0.67 | Tue (70%); commentsTue (4%); respondTue (3%); Tueba (1%); tlkkleeTue (1%) |
| 38792 | `␣Thu` | abbrev | 181 | 0.77 | Thu (82%); ThuLEP (4%); Thucydides (4%); Thuwal (3%); Thuja (2%) |
| 44644 | `Thu` | abbrev | 227 | 0.63 | Thu (70%); commentsThu (5%); respondThu (2%); 00Thu (1%); InterviewsThu (1%) |

## Sometimes weekday (0.1 ≤ share < 0.5)

| id | token | kind | count (shard 0) | weekday share | most common words containing it |
|---:|---|---|---:|---:|---|
| 4705 | `iday` | fragment | 266 | 0.21 | holiday (23%); friday (21%); Holiday (16%); Holliday (10%); Halliday (10%) |
| 19341 | `idays` | fragment | 156 | 0.42 | Holidays (52%); Fridays (41%); Hollidaysburg (3%); fridays (1%); Hollidays (1%) |
| 16768 | `UES` | fragment | 276 | 0.14 | VALUES (51%); TUESDAY (14%); ISSUES (12%); DUES (4%); QUEUES (4%) |
| 42538 | `␣Mond` | fragment | 176 | 0.26 | Mondays (26%); Mondadori (13%); Mondrian (9%); Mondragon (6%); Mondale (5%) |
| 7213 | `␣Wed` | abbrev | 322 | 0.45 | Wed (39%); Weddings (11%); Wednesdays (11%); Wedge (8%); Wedgwood (5%) |
| 21091 | `Wed` | abbrev | 297 | 0.48 | Wed (52%); Wedding (12%); commentsWed (4%); respondWed (3%); Wednesdays (2%) |
| 30867 | `␣Fri` | abbrev | 251 | 0.47 | Fri (50%); Friar (8%); Friars (5%); Friuli (4%); Frierson (4%) |
| 33228 | `Fri` | abbrev | 241 | 0.48 | Fri (54%); commentsFri (4%); formattedDateUserFriended (3%); respondFri (2%); Frias (2%) |
| 11191 | `␣Sat` | abbrev | 738 | 0.14 | Sat (18%); Satellite (15%); Satisfaction (11%); Satoshi (5%); Saturation (5%) |
| 20794 | `Sat` | abbrev | 418 | 0.20 | Sat (24%); Satellite (11%); Saturn (8%); Satan (5%); Satoshi (5%) |
| 14594 | `Sun` | abbrev | 590 | 0.18 | Sun (56%); Sunset (4%); Sunrise (4%); Sunshine (3%); SunOS (2%) |
| 40686 | `␣SUN` | abbrev | 152 | 0.14 | SUN (38%); SUNY (22%); SUNI (11%); SUNDAY (8%); SUNSTUDIOS (3%) |

## Candidates that rarely mean a weekday (share < 0.1)

These can be part of a weekday spelling but are dominated by other uses.

| id | token | kind | count (shard 0) | weekday share | most common words containing it |
|---:|---|---|---:|---:|---|
| 19004 | `␣satur` | fragment | 239 | 0.07 | saturate (36%); saturates (28%); saturating (23%); saturday (6%); saturata (2%) |
| 5210 | `nes` | fragment | 1,445 | 0.03 | Haynes (8%); Agnes (7%); amnesia (5%); personnes (3%); Wednesdays (3%) |
| 955 | `ues` | fragment | 3,153 | 0.02 | queues (8%); BluesKaj (8%); homologues (3%); dues (3%); catalogues (3%) |
| 2244 | `urs` | fragment | 2,628 | 0.03 | Spurs (7%); minOccurs (3%); Pursuit (3%); spurs (2%); Ours (2%) |
| 9456 | `mond` | fragment | 824 | 0.00 | Drummond (13%); Desmond (13%); Redmond (10%); Raymond (9%); Edmonds (8%) |
| 13049 | `thur` | fragment | 56 | 0.00 | Winterthur (29%); Anthurium (18%); Furthur (14%); arthur (7%); furthur (4%) |
| 7184 | `wed` | fragment | 629 | 0.01 | wedding (14%); towed (14%); brewed (11%); chewed (5%); sewed (4%) |
| 8764 | `␣wed` | fragment | 280 | 0.07 | wedges (29%); wed (15%); wedged (13%); wedlock (9%); wedded (9%) |
| 1114 | `␣mon` | abbrev | 4,820 | 0.00 | monotherapy (5%); monoxide (4%); monomeric (3%); monies (3%); monoidal (3%) |
| 2163 | `mon` | abbrev | 3,422 | 0.00 | mon (4%); monitoring (4%); mono (3%); Salmon (3%); monster (2%) |
| 4200 | `␣Mon` | abbrev | 2,947 | 0.05 | Mon (8%); Monument (4%); Monetary (3%); Months (3%); Monk (3%) |
| 9304 | `Mon` | abbrev | 1,974 | 0.08 | Mon (12%); Monitoring (4%); Monte (3%); MonkeyDust (3%); Mono (3%) |
| 22362 | `MON` | abbrev | 630 | 0.04 | COMMON (17%); MONTH (11%); MON (7%); MONOTONIC (7%); MONITOR (7%) |
| 33995 | `␣MON` | abbrev | 260 | 0.05 | MONTH (18%); MON (16%); MONITOR (5%); MONTANA (5%); MONO (4%) |
| 39623 | `␣Thur` | abbrev | 147 | 0.01 | Thurston (40%); Thurman (19%); Thurmond (7%); Thur (5%); Thurmon (3%) |
| 2054 | `␣fri` | abbrev | 309 | 0.01 | fries (29%); friar (8%); friars (8%); fri (8%); friable (5%) |
| 2206 | `␣sat` | abbrev | 2,172 | 0.03 | sat (63%); satire (5%); sativa (5%); satin (4%); satirical (3%) |
| 22354 | `sat` | abbrev | 424 | 0.01 | sat (39%); saturation (12%); microsatellites (7%); satoshi (3%); Alsatian (2%) |
| 38176 | `␣SAT` | abbrev | 247 | 0.06 | SAT (68%); SATB (10%); SATURDAY (5%); SATs (2%); SATURATION (2%) |
| 4146 | `␣Sun` | abbrev | 2,551 | 0.07 | Sun (60%); Sunset (5%); Sunshine (5%); Sunderland (4%); Sunrise (2%) |
| 5101 | `␣sun` | abbrev | 2,757 | 0.04 | sun (74%); sunrise (4%); sunflower (3%); sunitinib (3%); sunken (2%) |
| 13998 | `sun` | abbrev | 1,240 | 0.02 | sun (64%); crimsun (11%); sunshine (2%); sunlight (2%); sunos (1%) |

## Related, not a specific weekday

Generic day/week tokens, listed for reference. Their weekday share counts occurrences inside a weekday
word, e.g. `DAY` in `TUESDAY` and `days` in `Saturdays`.

| id | token | kind | count (shard 0) | weekday share | most common words containing it |
|---:|---|---|---:|---:|---|
| 1201 | `day` | related | 6,712 | 0.01 | day (75%); Birthday (2%); weekday (2%); payday (2%); Everyday (1%) |
| 1388 | `␣day` | related | 24,060 | 0.00 | day (99%); daycare (0%); daydream (0%); daydreams (0%); daydreaming (0%) |
| 6258 | `␣Day` | related | 3,303 | 0.00 | Day (92%); Daylight (1%); Daytime (1%); Daya (0%); Daybreak (0%) |
| 15490 | `Day` | related | 1,181 | 0.00 | Day (50%); DayOff (2%); YearMonthDay (2%); getDay (2%); Daylight (2%) |
| 29807 | `DAY` | related | 381 | 0.38 | DAY (29%); TUESDAY (10%); SUNDAY (8%); SATURDAY (7%); MONDAY (7%) |
| 39045 | `␣DAY` | related | 175 | 0.00 | DAY (93%); DAYNA (2%); DAYCARE (1%); DAYTON (1%); DAYLIGHT (1%) |
| 1897 | `␣days` | related | 17,805 | 0.00 | days (100%); daysInCurrentMonth (0%); daysARRIVAL (0%); dayside (0%); daysThusFar (0%) |
| 11015 | `days` | related | 2,207 | 0.12 | days (71%); Saturdays (5%); weekdays (4%); Thursdays (3%); birthdays (2%) |
| 23264 | `␣Days` | related | 473 | 0.00 | Days (97%); DaysOfWeek (1%); Daysack (0%); Dayshes (0%); DaysInYear (0%) |
| 41430 | `Days` | related | 284 | 0.00 | Days (34%); AddDays (9%); openWeatherMapDaysTo (4%); julianDays (3%); visibleWeekDays (2%) |
| 2129 | `␣week` | related | 10,668 | 0.00 | week (97%); weekday (1%); weekdays (1%); weeknights (0%); weeknight (0%) |
| 11151 | `week` | related | 1,919 | 0.00 | week (74%); weekly (6%); Newsweek (3%); weekend (2%); weekday (2%) |
| 12664 | `␣Week` | related | 907 | 0.00 | Week (79%); Weekend (14%); Weekends (2%); Weekdays (1%); Weekender (1%) |
| 26477 | `Week` | related | 613 | 0.00 | Week (29%); Weekly (14%); Weekend (4%); Weekday (2%); BusinessWeek (2%) |
| 3618 | `␣weeks` | related | 7,505 | 0.00 | weeks (100%); weeksWith (0%); weeksNSNSNSFerguson (0%); weeksNSNSNSgrowth (0%); weeksNS (0%) |
| 24464 | `weeks` | related | 729 | 0.00 | weeks (94%); yearlyweeks (1%); weeksCompleted (1%); 3weeks (0%); Tweeks (0%) |
| 8849 | `␣weekend` | related | 1,912 | 0.00 | weekend (100%); weekendWhen (0%); weekendowa (0%); weekenders (0%) |
| 29665 | `␣weekends` | related | 297 | 0.00 | weekends (100%) |
| 13772 | `␣weekly` | related | 1,181 | 0.00 | weekly (100%); weeklymix (0%); weeklyç (0%) |
| 33022 | `␣Weekly` | related | 297 | 0.00 | Weekly (100%); WeeklyBudget (0%) |

Reproduce: `hide/find_weekday_tokens.py` (CPU, ~1 min; writes `weekday_tokens.csv`), then `hide/report.py`.
