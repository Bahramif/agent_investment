"""
test_sources.py — EDGAR + GDELT evidence sources, offline fakes only.
No network, no credentials: a fake fetcher serves canned EDGAR
submissions/ticker-map JSON and a canned GDELT payload.
Run: .venv/bin/python test_sources.py
"""
from __future__ import annotations

import json
import os
import urllib.parse
from datetime import datetime, timezone

import sources
from evidence import citation_of, corroboration, normalize_articles
from sources import RateLimiter, edgar_articles, gdelt_articles, merge_evidence, recent_evidence

NOW = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
ZERO = RateLimiter(0)


def ok(msg):
    print(f"✓ {msg}")


# --- canned payloads ---------------------------------------------------------
TICKERS = {
    "0": {"cik_str": 1045810, "ticker": "NVDA", "title": "NVIDIA CORP"},
    "1": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
}

# Parallel arrays, newest first, like data.sec.gov submissions.recent.
SUBMISSIONS = {"filings": {"recent": {
    "accessionNumber": ["0001045810-26-000101", "0001045810-26-000100",
                        "0001045810-26-000099", "0001045810-26-000098",
                        "0001045810-26-000090"],
    "filingDate": ["2026-12-19", "2026-12-18", "2026-12-18", "2026-12-17", "2026-11-20"],
    "reportDate": ["2026-12-19", "2026-12-17", "", "", "2026-10-25"],
    "acceptanceDateTime": ["2026-12-19T21:05:12.000Z", "2026-12-18T22:01:00.000Z",
                           "2026-12-18T15:00:00.000Z", "2026-12-17T20:00:00.000Z",
                           "2026-11-20T21:00:00.000Z"],
    "form": ["8-K", "4", "144", "SC 13G", "10-Q"],
    "items": ["2.02,9.01", "", "", "", ""],
    "primaryDocument": ["nvda-20261219.htm", "wk-form4.xml", "x.htm", "sc13g.htm", "nvda-10q.htm"],
    "primaryDocDescription": ["", "FORM 4", "", "", "10-Q"],
}}}

GDELT = {"articles": [
    {"url": "https://www.reuters.com/technology/nvidia-earnings-2026-12-19/",
     "title": "Nvidia beats earnings estimates as data-center sales surge",
     "seendate": "20261219T213000Z", "domain": "reuters.com",
     "language": "English", "sourcecountry": "United States"},
    {"url": "https://www.bloomberg.com/news/articles/nvidia-guidance",
     "title": "Nvidia raises guidance on AI chip demand",
     "seendate": "20261219T220500Z", "domain": "www.bloomberg.com",
     "language": "English", "sourcecountry": "United States"},
    # Same URL again (syndicated duplicate) — must dedupe.
    {"url": "https://www.reuters.com/technology/nvidia-earnings-2026-12-19/",
     "title": "Nvidia beats earnings estimates as data-center sales surge",
     "seendate": "20261219T213100Z", "domain": "reuters.com",
     "language": "English", "sourcecountry": "United States"},
    # Non-English and stale rows — must be filtered.
    {"url": "https://example.de/nvidia", "title": "Nvidia steigt",
     "seendate": "20261219T210000Z", "domain": "example.de",
     "language": "German", "sourcecountry": "Germany"},
    {"url": "https://example.com/old-nvidia", "title": "Old Nvidia story",
     "seendate": "20261101T120000Z", "domain": "example.com",
     "language": "English", "sourcecountry": "United States"},
]}


class FakeFetcher:
    """Routes by URL substring; records (url, headers) for assertions."""

    def __init__(self, *, fail=(), status=None, body=None):
        self.calls = []
        self.fail = fail          # substrings that raise
        self.status = status      # force this HTTP status
        self.body = body          # force this response text

    def __call__(self, url, headers):
        self.calls.append((url, dict(headers)))
        if any(s in url for s in self.fail):
            raise ConnectionError(f"boom: {url}")
        if self.status is not None:
            return self.status, self.body or "error"
        if self.body is not None:
            return 200, self.body
        if "company_tickers.json" in url:
            return 200, json.dumps(TICKERS)
        if "data.sec.gov/submissions/CIK" in url:
            return 200, json.dumps(SUBMISSIONS)
        if "api.gdeltproject.org" in url:
            return 200, json.dumps(GDELT)
        return 404, "not found"

    def count(self, substring):
        return sum(1 for url, _ in self.calls if substring in url)


def assert_article_shape(a, symbol="NVDA"):
    assert set(a) >= {"headline", "url", "source", "published_at",
                      "summary", "symbols", "fetched_at"}, a
    assert a["headline"] and a["url"] and a["source"] and a["published_at"], a
    assert a["symbols"] == [symbol] and a["fetched_at"], a
    cite = citation_of(a)
    assert cite["url"] == a["url"] and cite["source"] == a["source"], cite


# --- EDGAR parsing + material-form filtering --------------------------------
sources.clear_caches()
fake = FakeFetcher()
filings = edgar_articles("nvda", days=7, fetcher=fake, limiter=ZERO, now=NOW)
# 8-K, 4 and SC 13G survive; 144 is not material; the 10-Q is outside 7 days.
assert [f["headline"].split()[1:3] for f in filings] == [["8-K", "filed"],
                                                         ["4", "filed"],
                                                         ["SC", "13G"]], filings
eight_k = filings[0]
assert_article_shape(eight_k)
assert eight_k["headline"] == ("NVDA 8-K filed 2026-12-19: "
                               "results of operations (earnings)"), eight_k["headline"]
assert eight_k["source"] == "SEC EDGAR"
assert eight_k["published_at"] == "2026-12-19T21:05:12.000Z"
assert eight_k["url"] == ("https://www.sec.gov/Archives/edgar/data/1045810/"
                          "000104581026000101/0001045810-26-000101-index.html"), eight_k["url"]
assert "accession 0001045810-26-000101" in eight_k["summary"]
assert filings[1]["headline"] == "NVDA 4 filed 2026-12-18: FORM 4", filings[1]
# Submissions URL is the zero-padded CIK endpoint.
assert any("CIK0001045810.json" in url for url, _ in fake.calls), fake.calls
# Declared User-Agent on every EDGAR request (placeholder default).
edgar_headers = [h for url, h in fake.calls if "sec.gov" in url]
assert edgar_headers and all("MeridianResearch" in h["User-Agent"]
                             for h in edgar_headers), edgar_headers
ok("EDGAR: material forms kept (8-K/4/SC 13G), 144 + stale 10-Q dropped, "
   "headline/url/source/published_at/symbols correct, UA declared")

# Env override for the contact UA; ticker map is cached across calls.
sources.clear_caches()
os.environ["MERIDIAN_EDGAR_UA"] = "Meridian Research admin@example.org"
try:
    fake = FakeFetcher()
    edgar_articles("NVDA", fetcher=fake, limiter=ZERO, now=NOW)
    edgar_articles("AAPL", fetcher=fake, limiter=ZERO, now=NOW)
    assert all(h["User-Agent"] == "Meridian Research admin@example.org"
               for url, h in fake.calls if "sec.gov" in url), fake.calls
    assert fake.count("company_tickers.json") == 1, fake.calls  # cached in-process
    assert fake.count("data.sec.gov/submissions") == 2, fake.calls
finally:
    del os.environ["MERIDIAN_EDGAR_UA"]
ok("EDGAR: MERIDIAN_EDGAR_UA override honoured; ticker map fetched once, cached")

# Unknown ticker -> [] (logged), never raises.
sources.clear_caches()
assert edgar_articles("ZZZZ", fetcher=FakeFetcher(), limiter=ZERO, now=NOW) == []
ok("EDGAR: unknown ticker returns []")

# --- GDELT parsing ------------------------------------------------------------
sources.clear_caches()
fake = FakeFetcher()
news = gdelt_articles("NVDA", company="NVIDIA CORP", days=7,
                      fetcher=fake, limiter=ZERO, now=NOW)
assert len(news) == 2, news  # dupe URL, German and stale rows gone
by_source = {a["source"]: a for a in news}
assert set(by_source) == {"reuters.com", "bloomberg.com"}, by_source  # www. stripped
for a in news:
    assert_article_shape(a)
    assert a["summary"] is None  # GDELT has no summary; honest None
assert by_source["reuters.com"]["published_at"] == "2026-12-19T21:30:00+00:00"
# Query carries the cleaned company name + ticker and the date window.
gdelt_url = next(url for url, _ in fake.calls if "gdelt" in url)
params = urllib.parse.parse_qs(urllib.parse.urlparse(gdelt_url).query)
assert params["query"] == ['("NVIDIA" OR NVDA)'], params
assert params["mode"] == ["ArtList"] and params["format"] == ["json"], params
assert params["startdatetime"] == ["20261213120000"], params
assert params["enddatetime"] == ["20261220120000"], params
# Per-symbol cache: a second call in the same run makes no request.
gdelt_articles("NVDA", company="NVIDIA CORP", days=7, fetcher=fake, limiter=ZERO, now=NOW)
assert fake.count("gdelt") == 1, fake.calls
sources.clear_caches()
gdelt_articles("NVDA", company="NVIDIA CORP", days=7, fetcher=fake, limiter=ZERO, now=NOW)
assert fake.count("gdelt") == 2, fake.calls
ok("GDELT: parsed to article dicts, source=publisher domain, dupe/non-English/"
   "stale filtered, query + window correct, cached per symbol per run")

# --- Corroboration: distinct sources -----------------------------------------
alpaca = normalize_articles([{
    "headline": "Nvidia beats earnings estimates as data-center sales surge",
    "url": "https://www.benzinga.com/nvidia-earnings", "source": "Benzinga",
    "created_at": "2026-12-19T21:10:00Z", "summary": "Beat and raise.",
    "symbols": ["NVDA"]}])
single = corroboration(alpaca)
assert single["corroborated"] is False and single["sources"] == ["benzinga"], single

sources.clear_caches()
merged = merge_evidence(alpaca, edgar_articles("NVDA", fetcher=FakeFetcher(),
                                               limiter=ZERO, now=NOW))
both = corroboration(merged)
assert both["corroborated"] is True, both
assert "sec edgar" in both["sources"] and "benzinga" in both["sources"], both

sources.clear_caches()
merged2 = merge_evidence(alpaca, gdelt_articles("NVDA", company="NVIDIA CORP",
                                                fetcher=FakeFetcher(), limiter=ZERO, now=NOW))
assert corroboration(merged2)["corroborated"] is True, corroboration(merged2)
ok("corroboration: single Alpaca headline uncorroborated; +EDGAR filing or "
   "+GDELT domain corroborates (distinct sources)")

# --- merge_evidence dedupe ----------------------------------------------------
dup = merge_evidence(alpaca, alpaca,
                     [{"headline": "Same story, other aggregator",
                       "url": "https://www.benzinga.com/nvidia-earnings/",
                       "source": "reuters.com", "published_at": "2026-12-19T21:12:00Z",
                       "summary": None, "symbols": ["NVDA"]}])
assert len(dup) == 1 and dup[0]["source"] == "Benzinga", dup  # same URL = one source
assert merge_evidence() == [] and merge_evidence([], None) == []
ok("merge_evidence: exact dupes and same-URL syndication deduped, first wins")

# --- Rate limiter spacing (fake clock/sleeper) --------------------------------
clock = {"t": 100.0}
sleeps = []


def fake_sleeper(delay):
    sleeps.append(delay)
    clock["t"] += delay


limiter = RateLimiter(5.0, clock=lambda: clock["t"], sleeper=fake_sleeper)
limiter.wait()                 # first call never waits
assert sleeps == []
clock["t"] += 2.0
limiter.wait()                 # only 2s elapsed -> sleep the remaining 3s
assert sleeps == [3.0], sleeps
limiter.wait()                 # immediate again -> full 5s spacing
assert sleeps == [3.0, 5.0], sleeps
clock["t"] += 60.0
limiter.wait()                 # long gap -> no sleep
assert sleeps == [3.0, 5.0], sleeps

# EDGAR path actually routes through the limiter (ticker map + submissions).
sources.clear_caches()
clock["t"], sleeps[:] = 0.0, []
edgar_articles("NVDA", fetcher=FakeFetcher(), now=NOW,
               limiter=RateLimiter(0.11, clock=lambda: clock["t"], sleeper=fake_sleeper))
assert sleeps == [0.11], sleeps  # second SEC request spaced ~9 req/s, under the 10/s cap
ok("rate limiter: min-interval spacing with fake clock; EDGAR requests spaced 0.11s")

# --- Failure isolation ---------------------------------------------------------
sources.clear_caches()
boom = FakeFetcher(fail=("sec.gov", "gdeltproject.org"))
assert edgar_articles("NVDA", fetcher=boom, limiter=ZERO, now=NOW) == []
assert gdelt_articles("NVDA", fetcher=boom, limiter=ZERO, now=NOW) == []
only_alpaca = recent_evidence("NVDA", alpaca_articles=alpaca, fetcher=boom,
                              edgar_limiter=ZERO, gdelt_limiter=ZERO, now=NOW)
assert [a["source"] for a in only_alpaca] == ["Benzinga"], only_alpaca

for bad in (FakeFetcher(status=503), FakeFetcher(body="<html>not json</html>")):
    sources.clear_caches()
    assert edgar_articles("NVDA", fetcher=bad, limiter=ZERO, now=NOW) == []
    assert gdelt_articles("NVDA", fetcher=bad, limiter=ZERO, now=NOW) == []

# One source down, the other still lands.
sources.clear_caches()
no_gdelt = FakeFetcher(fail=("gdeltproject.org",))
partial = recent_evidence("NVDA", alpaca_articles=alpaca, fetcher=no_gdelt,
                          edgar_limiter=ZERO, gdelt_limiter=ZERO, now=NOW)
assert "SEC EDGAR" in {a["source"] for a in partial}, partial
assert corroboration(partial)["corroborated"] is True, partial
ok("failure isolation: raising/503/bad-JSON fetchers -> []; recent_evidence "
   "keeps surviving sources")

# --- recent_evidence: all three legs ------------------------------------------
sources.clear_caches()
fake = FakeFetcher()
everything = recent_evidence("NVDA", alpaca_articles=alpaca, days=7, fetcher=fake,
                             edgar_limiter=ZERO, gdelt_limiter=ZERO, now=NOW)
sources_seen = {a["source"] for a in everything}
assert {"Benzinga", "SEC EDGAR", "reuters.com", "bloomberg.com"} <= sources_seen, sources_seen
for a in everything:
    assert_article_shape(a)
published = [a["published_at"] for a in everything]
assert published == sorted(published, reverse=True), published  # newest first
# Company name came from the cached ticker map (no extra ticker fetch).
assert fake.count("company_tickers.json") == 1, fake.calls
gdelt_params = urllib.parse.parse_qs(
    urllib.parse.urlparse(next(u for u, _ in fake.calls if "gdelt" in u)).query)
assert gdelt_params["query"] == ['("NVIDIA" OR NVDA)'], gdelt_params
ok("recent_evidence: Alpaca + EDGAR + GDELT merged, newest first, "
   "company name reused from ticker-map cache")

print("\nAll sources tests passed.")
