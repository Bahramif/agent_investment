"""
sources.py — Phase 1 independent evidence sources: SEC EDGAR + GDELT.

Frank's decision (Dec 20, 2026): corroboration comes from SEC EDGAR
filings plus one free second news source — no premium wire, respect
rate limits / ToS, cite every source. Alpaca remains the primary news
feed; this module adds the two independent legs so that
evidence.corroboration() can see genuinely distinct publishers
(Alpaca's publisher vs "SEC EDGAR" vs the second source's domain)
instead of one headline repeated.

Second-source choice: GDELT DOC 2.0 API, not Google News RSS.
  * GDELT is a documented, free, no-key API offered for programmatic
    use; Google News RSS is an undocumented feed whose terms do not
    sanction automated/commercial scraping, and its item URLs are
    obfuscated redirects that make the real publisher hard to cite.
  * GDELT returns the publisher `domain` per article, which is exactly
    the distinct-source signal corroboration() counts.
  * Politeness: GDELT asks for roughly one request per 5 seconds, so
    the default limiter spaces calls 5s apart and results are cached
    per symbol for the run. Callers scanning many symbols should
    expect that spacing (or pre-warm the cache), not bypass it.

EDGAR politeness (SEC fair access): a declared User-Agent identifying
Meridian with a contact (override via env MERIDIAN_EDGAR_UA — set a
real contact before relying on this in production), at most 10
requests/second (the default limiter uses ~9/s), no credentials.

Every public function is failure-isolated: network errors, non-200s,
bad JSON and unknown tickers log one line and return [] — they never
raise into the caller, so a dead source degrades corroboration to
"single source" instead of breaking a recalibration run.

All HTTP goes through an injectable fetcher:
    fetcher(url, headers) -> (status, text)
so tests run fully offline. The default fetcher is urllib with a
timeout and no credentials.

Articles are evidence.py dicts:
    {headline, url, source, published_at, summary, symbols, fetched_at}
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from evidence import normalize_articles

log = logging.getLogger(__name__)

Fetcher = Callable[[str, Dict[str, str]], Tuple[int, str]]

COMPANY_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FILING_INDEX_URL = ("https://www.sec.gov/Archives/edgar/data/{cik}/"
                    "{accession_nodash}/{accession}-index.html")
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

DEFAULT_TIMEOUT = 15.0
EDGAR_SOURCE = "SEC EDGAR"

# Material forms only: periodic/current reports, insider transactions,
# beneficial-ownership and tender-offer filings, proxy/merger material.
# Routine registrations/prospectuses (S-8, 424B*, 144, ...) are noise for
# a held position and would manufacture false "corroboration".
MATERIAL_FORMS = frozenset({
    "8-K", "8-K/A", "10-Q", "10-Q/A", "10-K", "10-K/A",
    "20-F", "20-F/A", "40-F", "40-F/A", "6-K", "6-K/A",
    "3", "3/A", "4", "4/A", "5", "5/A",
    "SC 13D", "SC 13D/A", "SC 13G", "SC 13G/A",
    "SC TO-T", "SC TO-T/A", "SC TO-I", "SC TO-I/A", "SC 14D9", "SC 14D9/A",
    "DEF 14A", "DEFM14A", "DEFA14A", "425", "S-4", "F-4",
})

# Common 8-K item numbers, so a headline says what happened, not "2.02".
_8K_ITEMS = {
    "1.01": "material agreement", "1.02": "agreement terminated",
    "1.03": "bankruptcy/receivership", "2.01": "acquisition/disposition",
    "2.02": "results of operations (earnings)", "2.03": "new direct obligation",
    "2.04": "triggering event / acceleration", "2.05": "exit/disposal costs",
    "2.06": "material impairment", "3.01": "delisting notice",
    "3.02": "unregistered securities sale", "4.01": "auditor change",
    "4.02": "financials no longer reliable", "5.01": "change of control",
    "5.02": "officer/director change", "5.03": "charter/bylaw amendment",
    "5.07": "shareholder vote results", "7.01": "Regulation FD disclosure",
    "8.01": "other events", "9.01": "financial statements/exhibits",
}


# ---------------------------------------------------------------------------
# Rate limiting (injectable clock/sleeper for offline tests)
# ---------------------------------------------------------------------------
class RateLimiter:
    """Minimum-interval limiter: successive wait() calls are spaced at
    least `min_interval` seconds apart (first call never waits)."""

    def __init__(self, min_interval: float, clock: Callable[[], float] = time.monotonic,
                 sleeper: Callable[[float], None] = time.sleep):
        self.min_interval = max(0.0, float(min_interval))
        self._clock = clock
        self._sleeper = sleeper
        self._last: Optional[float] = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = self._clock()
            if self._last is not None:
                delay = self.min_interval - (now - self._last)
                if delay > 0:
                    self._sleeper(delay)
                    now = self._clock()
            self._last = now


# SEC fair access caps at 10 req/s; stay under it. GDELT asks ~1 req/5s.
_EDGAR_LIMITER = RateLimiter(0.11)
_GDELT_LIMITER = RateLimiter(5.0)

# In-process caches ("per run"): ticker->CIK map and GDELT per symbol.
# Only successes are cached, so a transient failure can retry next call.
_ticker_cache: Optional[Dict[str, Dict[str, Any]]] = None
_gdelt_cache: Dict[Tuple[str, int, str], List[Dict[str, Any]]] = {}


def clear_caches() -> None:
    """Drop the ticker-map and GDELT caches (new run / tests)."""
    global _ticker_cache
    _ticker_cache = None
    _gdelt_cache.clear()


# ---------------------------------------------------------------------------
# HTTP plumbing
# ---------------------------------------------------------------------------
def edgar_user_agent() -> str:
    """SEC requires a declared UA with a contact. Override the
    placeholder via MERIDIAN_EDGAR_UA, e.g.
    'Meridian Research admin@example.com'."""
    return os.environ.get("MERIDIAN_EDGAR_UA") or (
        "MeridianResearch/1.0 (paper-trading research; "
        "contact: meridian-research@example.com)")


def default_fetcher(url: str, headers: Dict[str, str],
                    timeout: float = DEFAULT_TIMEOUT) -> Tuple[int, str]:
    """urllib fetcher: no credentials, bounded timeout, gzip-aware.
    HTTP error statuses are returned, not raised; transport errors
    propagate to the caller's failure isolation."""
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read()
            if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                body = gzip.decompress(body)
            return resp.status, body.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def _fetch_json(url: str, headers: Dict[str, str], *, fetcher: Optional[Fetcher],
                limiter: RateLimiter, timeout: float, label: str) -> Optional[Any]:
    """One rate-limited JSON GET, or None (logged) on any failure."""
    try:
        limiter.wait()
        fetch = fetcher or (lambda u, h: default_fetcher(u, h, timeout=timeout))
        status, text = fetch(url, headers)
        if status != 200:
            log.warning("sources: %s returned HTTP %s for %s", label, status, url)
            return None
        return json.loads(text)
    except Exception as e:  # never raise into the caller
        log.warning("sources: %s fetch failed for %s: %s", label, url, e)
        return None


def _parse_dt(value: Any) -> Optional[datetime]:
    """EDGAR acceptanceDateTime / GDELT seendate / filingDate -> aware UTC."""
    s = str(value or "").strip()
    if not s:
        return None
    for fmt in ("%Y%m%dT%H%M%SZ", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _in_window(published: Optional[datetime], *, now: datetime, days: int) -> bool:
    if published is None:
        return True  # unknown date: keep the evidence, don't invent one
    return now - timedelta(days=days) <= published <= now + timedelta(days=1)


def _dedupe_by_url(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same URL via two aggregators is one article, not corroboration."""
    out, seen = [], set()
    for a in articles:
        url = (a.get("url") or "").strip().lower().rstrip("/")
        if url:
            if url in seen:
                continue
            seen.add(url)
        out.append(a)
    return out


# ---------------------------------------------------------------------------
# SEC EDGAR
# ---------------------------------------------------------------------------
def _ticker_map(*, fetcher: Optional[Fetcher], limiter: RateLimiter,
                timeout: float) -> Dict[str, Dict[str, Any]]:
    global _ticker_cache
    if _ticker_cache is not None:
        return _ticker_cache
    data = _fetch_json(COMPANY_TICKERS_URL,
                       {"User-Agent": edgar_user_agent(),
                        "Accept-Encoding": "gzip, deflate",
                        "Host": "www.sec.gov"},
                       fetcher=fetcher, limiter=limiter, timeout=timeout,
                       label="EDGAR company_tickers")
    mapping: Dict[str, Dict[str, Any]] = {}
    if isinstance(data, dict):
        for row in data.values():
            if isinstance(row, dict) and row.get("ticker"):
                mapping[str(row["ticker"]).upper()] = {
                    "cik": int(row.get("cik_str") or 0),
                    "title": str(row.get("title") or "").strip(),
                }
    if mapping:
        _ticker_cache = mapping
    return mapping


def _filing_headline(symbol: str, form: str, filing_date: str,
                     description: str, items: str) -> str:
    detail = []
    desc = (description or "").strip()
    if desc and desc.upper() != form.upper():
        detail.append(desc)
    labels = [_8K_ITEMS.get(i.strip(), f"item {i.strip()}")
              for i in (items or "").split(",") if i.strip()]
    # 9.01 (exhibits) alone says nothing; drop it when other items speak.
    if len(labels) > 1:
        labels = [l for l in labels if l != _8K_ITEMS["9.01"]]
    if labels:
        detail.append(", ".join(labels))
    headline = f"{symbol} {form} filed {filing_date}"
    return headline + (f": {'; '.join(detail)}" if detail else "")


def edgar_articles(symbol: str, *, days: int = 7, limit: int = 20,
                   fetcher: Optional[Fetcher] = None,
                   limiter: Optional[RateLimiter] = None,
                   now: Optional[datetime] = None,
                   timeout: float = DEFAULT_TIMEOUT,
                   forms: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Recent material EDGAR filings for `symbol` as evidence articles.
    [] (logged) on unknown ticker or any fetch/parse failure."""
    symbol = str(symbol or "").strip().upper()
    if not symbol:
        return []
    limiter = limiter or _EDGAR_LIMITER
    now = now or datetime.now(timezone.utc)
    wanted = {f.upper() for f in forms} if forms else MATERIAL_FORMS
    try:
        info = _ticker_map(fetcher=fetcher, limiter=limiter, timeout=timeout).get(symbol)
        if not info or not info["cik"]:
            log.warning("sources: EDGAR has no CIK for ticker %s", symbol)
            return []
        data = _fetch_json(SUBMISSIONS_URL.format(cik=info["cik"]),
                           {"User-Agent": edgar_user_agent(),
                            "Accept-Encoding": "gzip, deflate",
                            "Host": "data.sec.gov"},
                           fetcher=fetcher, limiter=limiter, timeout=timeout,
                           label="EDGAR submissions")
        recent = ((data or {}).get("filings") or {}).get("recent") or {}
        cols = {k: recent.get(k) or [] for k in (
            "accessionNumber", "filingDate", "reportDate", "acceptanceDateTime",
            "form", "items", "primaryDocument", "primaryDocDescription")}
        out = []
        for i, form in enumerate(cols["form"]):
            form = str(form or "").strip().upper()
            if form not in wanted:
                continue
            get = lambda k: str(cols[k][i]).strip() if i < len(cols[k]) and cols[k][i] else ""
            accession, filing_date = get("accessionNumber"), get("filingDate")
            published = _parse_dt(get("acceptanceDateTime")) or _parse_dt(filing_date)
            if not accession or not _in_window(published, now=now, days=days):
                continue
            summary_bits = [f"SEC EDGAR {form} filing for {info['title'] or symbol} "
                            f"({symbol}), accession {accession}"]
            if get("reportDate"):
                summary_bits.append(f"report date {get('reportDate')}")
            if get("primaryDocument"):
                summary_bits.append(f"primary document {get('primaryDocument')}")
            out.append({
                "headline": _filing_headline(symbol, form, filing_date,
                                             get("primaryDocDescription"), get("items")),
                "url": FILING_INDEX_URL.format(
                    cik=info["cik"], accession=accession,
                    accession_nodash=accession.replace("-", "")),
                "source": EDGAR_SOURCE,
                "published_at": get("acceptanceDateTime") or filing_date or None,
                "summary": "; ".join(summary_bits),
                "symbols": [symbol],
            })
            if len(out) >= limit:
                break
        return _dedupe_by_url(normalize_articles(out))
    except Exception as e:  # belt and braces: never raise into the caller
        log.warning("sources: EDGAR lookup failed for %s: %s", symbol, e)
        return []


# ---------------------------------------------------------------------------
# GDELT DOC 2.0 (free second news source)
# ---------------------------------------------------------------------------
_COMPANY_SUFFIXES = {"CORP", "CORPORATION", "INC", "LTD", "LLC", "CO", "COMPANY",
                     "PLC", "NV", "SA", "AG", "THE"}


def _clean_company(company: str) -> str:
    words = [w.strip(",.") for w in str(company or "").split()]
    while words and words[-1].upper() in _COMPANY_SUFFIXES:
        words.pop()
    return " ".join(words).strip()


def _gdelt_query(symbol: str, company: Optional[str]) -> str:
    cleaned = _clean_company(company or "")
    if cleaned:
        return f'("{cleaned}" OR {symbol})'
    # Bare tickers like ON/ALL/IT are English words; anchor to markets.
    return f"{symbol} stock"


def gdelt_articles(symbol: str, *, company: Optional[str] = None, days: int = 7,
                   limit: int = 25, fetcher: Optional[Fetcher] = None,
                   limiter: Optional[RateLimiter] = None,
                   now: Optional[datetime] = None,
                   timeout: float = DEFAULT_TIMEOUT,
                   use_cache: bool = True) -> List[Dict[str, Any]]:
    """Recent GDELT news for `symbol` (query by company name when known,
    else ticker) as evidence articles with source=publisher domain.
    Cached per symbol per run; [] (logged) on any failure."""
    symbol = str(symbol or "").strip().upper()
    if not symbol:
        return []
    now = now or datetime.now(timezone.utc)
    cache_key = (symbol, days, _clean_company(company or "").lower())
    if use_cache and cache_key in _gdelt_cache:
        return list(_gdelt_cache[cache_key])
    params = {
        "query": _gdelt_query(symbol, company),
        "mode": "ArtList",
        "maxrecords": str(max(1, min(limit, 250))),
        "format": "json",
        "sort": "DateDesc",
        "startdatetime": (now - timedelta(days=days)).strftime("%Y%m%d%H%M%S"),
        "enddatetime": now.strftime("%Y%m%d%H%M%S"),
    }
    url = GDELT_URL + "?" + urllib.parse.urlencode(params)
    data = _fetch_json(url, {"User-Agent": "MeridianResearch/1.0 "
                                            "(paper-trading research)",
                             "Accept": "application/json"},
                       fetcher=fetcher, limiter=limiter or _GDELT_LIMITER,
                       timeout=timeout, label="GDELT")
    if not isinstance(data, dict):
        return []
    out = []
    for row in data.get("articles") or []:
        if not isinstance(row, dict):
            continue
        language = str(row.get("language") or "").strip()
        if language and language.lower() != "english":
            continue
        article_url = str(row.get("url") or "").strip()
        domain = str(row.get("domain") or "").strip().lower()
        if not domain and article_url:
            domain = urllib.parse.urlparse(article_url).netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
        published = _parse_dt(row.get("seendate"))
        if not article_url or not _in_window(published, now=now, days=days):
            continue
        out.append({
            "headline": str(row.get("title") or "").strip(),
            "url": article_url,
            "source": domain or None,
            "published_at": published.isoformat() if published else None,
            # GDELT ArtList carries no summary; honest None, not invented.
            "summary": None,
            "symbols": [symbol],
        })
    articles = _dedupe_by_url(normalize_articles(out))[:limit]
    if use_cache:
        _gdelt_cache[cache_key] = list(articles)
    return articles


# ---------------------------------------------------------------------------
# Merging / convenience
# ---------------------------------------------------------------------------
def merge_evidence(*article_lists: Sequence[Any]) -> List[Dict[str, Any]]:
    """Deduped, normalized union of article lists, newest first.
    Dedupes on headline+url (evidence.normalize_articles) and on url
    alone, so the same story arriving via Alpaca and GDELT counts as
    one source for corroboration(), not two."""
    flat = [a for lst in article_lists for a in (lst or [])]
    merged = _dedupe_by_url(normalize_articles(flat))
    merged.sort(key=lambda a: a.get("published_at") or "", reverse=True)
    return merged


def recent_evidence(symbol: str, *, alpaca_articles: Sequence[Any] = (),
                    days: int = 7, fetcher: Optional[Fetcher] = None,
                    company: Optional[str] = None,
                    now: Optional[datetime] = None,
                    edgar_limiter: Optional[RateLimiter] = None,
                    gdelt_limiter: Optional[RateLimiter] = None,
                    timeout: float = DEFAULT_TIMEOUT) -> List[Dict[str, Any]]:
    """Alpaca (provided) + EDGAR filings + GDELT news for `symbol`,
    merged for corroboration(). Each source is failure-isolated: one
    dead source still returns the others. When `company` is omitted it
    is taken from the (cached) EDGAR ticker map to sharpen the GDELT
    query."""
    edgar = edgar_articles(symbol, days=days, fetcher=fetcher,
                           limiter=edgar_limiter, now=now, timeout=timeout)
    if company is None and _ticker_cache:
        company = (_ticker_cache.get(str(symbol).strip().upper()) or {}).get("title")
    gdelt = gdelt_articles(symbol, company=company, days=days, fetcher=fetcher,
                           limiter=gdelt_limiter, now=now, timeout=timeout)
    return merge_evidence(alpaca_articles, edgar, gdelt)
