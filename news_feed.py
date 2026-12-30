from datetime import datetime
from urllib.parse import quote_plus
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import streamlit as st
import yfinance as yf

POS_WORDS = ("新高", "大增", "創高", "調升", "買超", "利多", "beat", "surge", "upgrade", "record")
NEG_WORDS = ("下修", "衰退", "虧損", "裁員", "調查", "違約", "miss", "plunge", "downgrade", "lawsuit")


def _tag_headline(title: str) -> str:
    low = title.lower()
    pos = any(w in title or w in low for w in POS_WORDS)
    neg = any(w in title or w in low for w in NEG_WORDS)
    if pos and not neg:
        return "偏多關鍵字"
    if neg and not pos:
        return "偏空關鍵字"
    return "中性/待判讀"


def _fetch_google_rss(query: str, limit: int = 8) -> list[dict]:
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    items = []
    try:
        with urlopen(req, timeout=8) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for item in root.findall(".//item")[:limit]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "").strip()
            source = (item.findtext("source") or "Google News").strip()
            if title and link:
                items.append({
                    "時間": pub,
                    "來源": source,
                    "標籤": _tag_headline(title),
                    "標題": title,
                    "連結": link,
                })
    except Exception:
        pass
    return items


@st.cache_data(ttl=600, show_spinner=False)
def get_latest_news(stock: str, company_name: str = "", limit: int = 10) -> list[dict]:
    ticker = stock.strip().upper()
    results = []

    # 1. yfinance 新聞
    try:
        raw_news = yf.Ticker(ticker).news or []
        for n in raw_news[:limit]:
            content = n.get("content") or n
            title = (content.get("title") or "").strip()
            url = (
                (content.get("canonicalUrl") or {}).get("url")
                or (content.get("clickThroughUrl") or {}).get("url")
                or content.get("link")
                or ""
            )
            pub = content.get("pubDate") or content.get("providerPublishTime") or ""
            if isinstance(pub, (int, float)):
                pub = datetime.fromtimestamp(pub).strftime("%Y-%m-%d %H:%M")
            provider = ((content.get("provider") or {}).get("displayName")) or "Yahoo Finance"
            if title and url:
                results.append({
                    "時間": str(pub),
                    "來源": provider,
                    "標籤": _tag_headline(title),
                    "標題": title,
                    "連結": url,
                })
    except Exception:
        pass

    # 2. Google News RSS 補齊中文與即時coverage
    query = f"{ticker} {company_name}".strip() if company_name and company_name != ticker else ticker
    results.extend(_fetch_google_rss(query, limit=limit))

    # 依標題去重
    seen = set()
    deduped = []
    for r in results:
        key = r["標題"].lower()
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    return deduped[:limit]