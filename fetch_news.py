#!/usr/bin/env python3
"""Collect news articles from the portals in feeds.json into a local SQLite file.

An RSS feed only lists its latest 20 to 50 items, so one pass sees just the last
few hours of a busy portal. Run `loop` and leave it on: each pass keeps only the
articles it has not seen before, and a day of hourly passes gives a full day.

Commands
  python fetch_news.py once                 one pass over every feed
  python fetch_news.py once --no-text       quick check: feeds only, no article pages
  python fetch_news.py loop --every 60      a pass every 60 minutes until you press Ctrl+C
  python fetch_news.py report --hours 24    articles per portal in the last 24 hours
  python fetch_news.py export --hours 24    write those articles to articles.json
"""
import argparse
import json
import re
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import feedparser
import requests

try:
    import trafilatura
except ImportError:  # full text is optional; RSS summaries still work without it
    trafilatura = None

HERE = Path(__file__).resolve().parent
USER_AGENT = "ExecNewsDigestPrototype/0.1 (student project; non-commercial)"
TIMEOUT = 20
PAUSE_BETWEEN_PAGES = 1.0   # seconds between article downloads, to stay polite
MAX_TEXT_PER_PASS = 400     # article pages downloaded per pass; the rest wait for the next pass
TRACKING = re.compile(r"^(utm_.*|fbclid|gclid|mc_.*|ref|ref_src|cmpid|from|src)$", re.I)

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    url TEXT PRIMARY KEY,
    portal TEXT, section TEXT, grp TEXT,
    title TEXT, summary TEXT,
    published_utc TEXT, fetched_utc TEXT,
    text TEXT, text_status TEXT
);
CREATE TABLE IF NOT EXISTS feed_runs (
    run_utc TEXT, portal TEXT, section TEXT, feed_url TEXT,
    status TEXT, items INTEGER, new_items INTEGER, error TEXT
);
"""


def utc_now():
    return datetime.now(timezone.utc)


def stamp(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_url(url):
    """Same article, same key: lower-case host, no tracking parameters, no #fragment."""
    parts = urlsplit(url.strip())
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not TRACKING.match(k)])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, query, ""))


def plain_text(html):
    text = re.sub(r"<[^>]+>", " ", html or "")
    return re.sub(r"\s+", " ", text).strip()


def published_time(entry):
    for key in ("published_parsed", "updated_parsed"):
        value = entry.get(key)
        if value:
            return datetime(*value[:6], tzinfo=timezone.utc)
    return None


def load_feeds(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    feeds = []
    for portal in data["portals"]:
        for feed in portal["feeds"]:
            feeds.append({"portal": portal["portal"], "group": portal["group"],
                          "section": feed["section"], "url": feed["url"]})
    return feeds


class Robots:
    """Respect each site's robots.txt before downloading an article page."""

    def __init__(self, session):
        self.session = session
        self.cache = {}

    def allowed(self, url):
        parts = urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        if host not in self.cache:
            parser = None
            try:
                r = self.session.get(host + "/robots.txt", timeout=TIMEOUT)
                if r.status_code == 200:
                    parser = RobotFileParser()
                    parser.parse(r.text.splitlines())
                elif r.status_code in (401, 403):
                    parser = "deny"
            except requests.RequestException:
                parser = None
            self.cache[host] = parser
        parser = self.cache[host]
        if parser == "deny":
            return False
        return parser is None or parser.can_fetch(USER_AGENT, url)


def fetch_text(session, robots, url):
    if trafilatura is None:
        return None, "no_extractor"
    if not robots.allowed(url):
        return None, "robots"
    try:
        r = session.get(url, timeout=TIMEOUT)
    except requests.RequestException:
        return None, "error"
    if r.status_code != 200:
        return None, f"http_{r.status_code}"
    text = trafilatura.extract(r.text, include_comments=False, include_tables=False)
    if not text:
        return None, "empty"
    # Under ~400 characters usually means a paywall or a teaser page.
    return text, ("ok" if len(text) >= 400 else "short")


def run_once(conn, feeds, session, robots, want_text=True):
    run = stamp(utc_now())
    total_new = 0
    print(f"\nPass at {run}")
    for feed in feeds:
        items = new = 0
        status, error = "ok", None
        try:
            r = session.get(feed["url"], timeout=TIMEOUT)
            r.raise_for_status()
            parsed = feedparser.parse(r.content)
            if not parsed.entries and parsed.bozo:
                raise ValueError(f"not a readable feed ({parsed.bozo_exception})")
            for entry in parsed.entries:
                link = entry.get("link")
                if not link:
                    continue
                items += 1
                published = published_time(entry)
                cur = conn.execute(
                    "INSERT OR IGNORE INTO articles (url, portal, section, grp, title, summary,"
                    " published_utc, fetched_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (canonical_url(link), feed["portal"], feed["section"], feed["group"],
                     plain_text(entry.get("title")), plain_text(entry.get("summary")),
                     stamp(published) if published else None, run))
                new += cur.rowcount
            if items == 0:
                status = "empty"
        except (requests.RequestException, ValueError) as exc:
            status, error = "failed", str(exc)[:200]
        conn.execute("INSERT INTO feed_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                     (run, feed["portal"], feed["section"], feed["url"], status, items, new, error))
        conn.commit()
        total_new += new
        note = f"  {error}" if error else ""
        print(f"  {feed['portal'][:24]:24} {feed['section'][:14]:14} {status:6} items={items:3} new={new:3}{note}")

    print(f"New articles this pass: {total_new}")
    if want_text:
        # Full text only for the last 48 hours, newest first: older articles never reach a digest.
        pending = conn.execute(
            "SELECT url FROM articles WHERE text_status IS NULL AND COALESCE(published_utc, fetched_utc) >= ?"
            " ORDER BY COALESCE(published_utc, fetched_utc) DESC LIMIT ?",
            (window_start(48), MAX_TEXT_PER_PASS)).fetchall()
        if pending:
            print(f"Downloading full text for {len(pending)} articles ...")
        ok = 0
        for (url,) in pending:
            text, text_status = fetch_text(session, robots, url)
            conn.execute("UPDATE articles SET text = ?, text_status = ? WHERE url = ?", (text, text_status, url))
            conn.commit()
            ok += text_status == "ok"
            time.sleep(PAUSE_BETWEEN_PAGES)
        if pending:
            print(f"Full text ok for {ok} of {len(pending)}")


def window_start(hours):
    return stamp(utc_now() - timedelta(hours=hours))


def report(conn, feeds, hours):
    since = window_start(hours)
    rows = conn.execute(
        "SELECT portal, COUNT(*), SUM(text_status = 'ok') FROM articles"
        " WHERE COALESCE(published_utc, fetched_utc) >= ? GROUP BY portal ORDER BY COUNT(*) DESC",
        (since,)).fetchall()
    counts = {portal: (n, ok or 0) for portal, n, ok in rows}
    newest = dict(conn.execute(
        "SELECT portal, MAX(published_utc) FROM articles WHERE published_utc IS NOT NULL GROUP BY portal").fetchall())
    now = utc_now()
    print(f"\nArticles in the last {hours} hours, by portal")
    print(f"  {'Portal':26} {'Articles':>8} {'Full text':>10}   Newest article")
    total = total_ok = 0
    for portal in dict.fromkeys(f["portal"] for f in feeds):
        n, ok = counts.get(portal, (0, 0))
        total += n
        total_ok += ok
        latest = newest.get(portal)
        if latest:
            age_h = (now - datetime.strptime(latest, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds() / 3600
            age = f"{age_h:.0f} h ago" if age_h < 72 else f"{age_h / 24:.0f} days ago"
        else:
            age_h, age = None, "none"
        flag = ""
        if n == 0:
            if age_h is None:
                flag = "   <- no articles: check its feeds"
            elif age_h > 72:
                flag = "   <- stale feed: replace it"
            else:
                flag = "   <- quiet: low volume or weekend"
        print(f"  {portal[:26]:26} {n:8} {ok:10}   {age:>13}{flag}")
    print(f"  {'Total':26} {total:8} {total_ok:10}")

    failing = conn.execute(
        "SELECT r.portal, r.section, r.status, r.error, r.feed_url FROM feed_runs r"
        " JOIN (SELECT feed_url, MAX(run_utc) AS last FROM feed_runs GROUP BY feed_url) m"
        " ON r.feed_url = m.feed_url AND r.run_utc = m.last WHERE r.status != 'ok'").fetchall()
    current = {f["url"] for f in feeds}
    failing = [row for row in failing if row[4] in current]  # ignore feeds already removed from feeds.json
    if failing:
        print("\nFeeds that failed on their last pass (replace these in feeds.json)")
        for portal, section, status, error, url in failing:
            print(f"  {portal} / {section}: {status} {error or ''}\n    {url}")
    passes = conn.execute("SELECT COUNT(DISTINCT run_utc) FROM feed_runs").fetchone()[0]
    print(f"\nPasses so far: {passes}")


def export(conn, hours, out):
    since = window_start(hours)
    cur = conn.execute(
        "SELECT url, portal, section, grp, title, summary, published_utc, fetched_utc, text, text_status"
        " FROM articles WHERE COALESCE(published_utc, fetched_utc) >= ?"
        " ORDER BY COALESCE(published_utc, fetched_utc) DESC", (since,))
    cols = [c[0] for c in cur.description]
    articles = [dict(zip(cols, row)) for row in cur.fetchall()]
    Path(out).write_text(json.dumps(articles, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Wrote {len(articles)} articles from the last {hours} hours to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["once", "loop", "report", "export"])
    ap.add_argument("--every", type=int, default=60, help="minutes between passes in loop mode")
    ap.add_argument("--hours", type=int, default=24, help="time window for report and export")
    ap.add_argument("--no-text", action="store_true", help="skip downloading article pages")
    ap.add_argument("--feeds", default=str(HERE / "feeds.json"))
    ap.add_argument("--db", default=str(HERE / "articles.db"))
    ap.add_argument("--out", default=str(HERE / "articles.json"))
    args = ap.parse_args()

    feeds = load_feeds(args.feeds)
    conn = sqlite3.connect(args.db)
    conn.executescript(SCHEMA)

    if args.command in ("once", "loop"):
        session = requests.Session()
        session.headers.update({"User-Agent": USER_AGENT,
                                "Accept": "application/rss+xml, application/xml, text/html;q=0.9, */*;q=0.8"})
        robots = Robots(session)
        try:
            while True:
                feeds = load_feeds(args.feeds)  # re-read each pass, so feed edits apply without a restart
                run_once(conn, feeds, session, robots, want_text=not args.no_text)
                report(conn, feeds, args.hours)
                if args.command == "once":
                    break
                print(f"\nNext pass in {args.every} minutes. Press Ctrl+C to stop.")
                time.sleep(args.every * 60)
        except KeyboardInterrupt:
            print("\nStopped. Everything collected so far is saved in", args.db)
    elif args.command == "report":
        report(conn, feeds, args.hours)
    else:
        export(conn, args.hours, args.out)


if __name__ == "__main__":
    main()
