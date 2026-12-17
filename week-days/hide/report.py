"""Render ../report.md from ../weekday_tokens.csv (written by find_weekday_tokens.py)."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE.parent / "weekday_tokens.csv", encoding="utf-8")))
for r in rows:
    r["s"] = float(r["share_weekday"])


def table(sel):
    out = ["| id | token | kind | count (shard 0) | weekday share | most common words containing it |",
           "|---:|---|---|---:|---:|---|"]
    for r in sel:
        words = r["top_words"].replace("|", "\\|")
        out.append(f"| {r['token_id']} | `{r['token'][1:-1].replace(' ', '␣')}` | {r['group']} | {int(r['count_shard0']):,} "
                   f"| {r['s']:.2f} | {words} |")
    return "\n".join(out)


day_rows = [r for r in rows if r["group"] != "related"]
tier1 = [r for r in day_rows if r["s"] >= 0.5]
tier2 = [r for r in day_rows if 0.1 <= r["s"] < 0.5]
tier3 = [r for r in day_rows if r["s"] < 0.1]
related = [r for r in rows if r["group"] == "related"]

md = f"""# Weekday tokens in the freqtest47 tokenizer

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

- **{len(day_rows)}** weekday-candidate tokens. Of these, **{len(tier1)}** mean a weekday most of the
  time (share ≥ 0.5), **{len(tier2)}** sometimes (0.1–0.5), and **{len(tier3)}** rarely (< 0.1).
- All 15 full-name tokens are near-pure (0.96–1.00): the 7 capitalised names, each with and without a
  leading space, plus `␣Sundays`. There are no lowercase or ALL-CAPS full-name tokens.
- The cleanest abbreviations are Tue/Thu (0.6–0.9). Wed/Fri are about half weekday, half other words
  (Wedding, Friar). Mon/Sat/Sun are mostly other things (Monitoring, Satellite, the sun), and lowercase
  forms almost never mean a weekday.

## Mostly weekday (share ≥ 0.5)

{table(tier1)}

## Sometimes weekday (0.1 ≤ share < 0.5)

{table(tier2)}

## Candidates that rarely mean a weekday (share < 0.1)

These can be part of a weekday spelling but are dominated by other uses.

{table(tier3)}

## Related, not a specific weekday

Generic day/week tokens, listed for reference. Their weekday share counts occurrences inside a weekday
word, e.g. `DAY` in `TUESDAY` and `days` in `Saturdays`.

{table(related)}

Reproduce: `hide/find_weekday_tokens.py` (CPU, ~1 min; writes `weekday_tokens.csv`), then `hide/report.py`.
"""
(HERE.parent / "report.md").write_text(md, encoding="utf-8")
print("wrote report.md")
