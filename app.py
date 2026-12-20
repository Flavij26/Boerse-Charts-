# -*- coding: utf-8 -*-
"""
Börsen-Charts (Streamlit)

- Kursverlauf als Kerzen- oder Liniendiagramm, Zeitraum frei wählbar
- Vergleich mit DAX & Co. (alle Kurse auf 100 % normiert)
- Hoch/Tief, Trendlinie und Trendkanal (Regression) mit Messwerten
- Eigene Linien per Eingabefelder (Trendlinie, waagerechte Linie, Fibonacci)
- Übersicht/Scanner für die ganze Watchlist (RSI, ATR, SMA, Trend)

Daten: Yahoo Finance (yfinance), können verzögert sein.
Das Programm zeigt nur Daten und gibt keine Anlageempfehlungen.
"""

import json
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

st.set_page_config(page_title="Börsen-Charts", page_icon="📈", layout="wide")

# --------------------------------------------------------------------------
# Einstellungen
# --------------------------------------------------------------------------
UP, DOWN, ACCENT = "#10b981", "#ef4444", "#3b82f6"
MONTH_BARS = 21  # ein Monat = 21 Handelstage

# Yahoo-Ticker (nicht das Google-Format wie ETR:EVT!)
WATCHLIST = {
    "Evotec": "EVT.DE",
    "Bayer": "BAYN.DE",
    "BASF": "BAS.DE",
    "Siemens": "SIE.DE",
    "Siemens Energy": "ENR.DE",
    "Allianz": "ALV.DE",
    "Mercedes-Benz": "MBG.DE",
    "Deutsche Post (DHL)": "DHL.DE",
    "Alphabet": "GOOGL",
    "Nvidia": "NVDA",
}
INDICES = {
    "DAX": "^GDAXI",
    "MDAX": "^MDAXI",
    "TecDAX": "^TECDAX",
    "EURO STOXX 50": "^STOXX50E",
    "S&P 500": "^GSPC",
    "Nasdaq Composite": "^IXIC",
    "Dow Jones": "^DJI",
    "VIX": "^VIX",
}
TIMEFRAMES = {"1M": 22, "3M": 66, "6M": 132, "1J": 252, "2J": 504, "5J": 1260, "10J": 2520, "Max": 0}
SMA_COLORS = {9: "#f59e0b", 26: "#ec4899", 30: "#8b5cf6", 90: "#22c55e", 200: "#38bdf8"}
LINE_COLORS = ["#f97316", "#e879f9", "#facc15", "#2dd4bf", "#f43f5e", "#a3e635"]
FIB_LEVELS = [0.0, 0.236, 0.382, 0.5, 0.618, 0.786, 1.0]

IND_OPTIONS = [
    "SMA 9", "SMA 26", "SMA 30", "SMA 90", "SMA 200",
    "Kanal 20 (Hoch/Tief)", "Bollinger (20, 2)",
    "Volumen", "RSI 14",
    "Trend & Kanal (Regression)", "Hoch/Tief markieren",
]
IND_DEFAULT = ["SMA 30", "SMA 90", "Volumen", "RSI 14", "Trend & Kanal (Regression)", "Hoch/Tief markieren"]

EUR_SUFFIX = (".DE", ".F", ".PA", ".MI", ".AS", ".MC", ".BR", ".VI", ".HE", ".LS")


# --------------------------------------------------------------------------
# Formatierung (deutsch)
# --------------------------------------------------------------------------
def _bad(x):
    return x is None or (isinstance(x, (float, int, np.floating, np.integer)) and not np.isfinite(x))


def de(x, dec=2, suffix="", sign=False):
    """Zahl deutsch formatieren: 1.234,56"""
    if _bad(x):
        return "–"
    fmt = "{:" + ("+" if sign else "") + ",." + str(dec) + "f}"
    s = fmt.format(float(x)).replace(",", "§").replace(".", ",").replace("§", ".")
    return s + suffix


def pct(x, dec=2, sign=True):
    return de(x, dec, " %", sign)


def unit_of(ticker):
    t = ticker.upper()
    if t.startswith("^"):
        return "Pkt."
    if t.endswith(EUR_SUFFIX):
        return "€"
    if "." not in t:
        return "$"
    return ""


def money(x, ticker, dec=2, sign=False):
    if _bad(x):
        return "–"
    return (de(x, dec, "", sign) + " " + unit_of(ticker)).strip()


def fdate(ts):
    return pd.Timestamp(ts).strftime("%d.%m.%Y")


# --------------------------------------------------------------------------
# Daten laden
# --------------------------------------------------------------------------
def _clean(df):
    if df is None or len(df) == 0:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        for lvl in range(df.columns.nlevels):
            if "Close" in df.columns.get_level_values(lvl):
                df.columns = df.columns.get_level_values(lvl)
                break
    df = df.loc[:, ~df.columns.duplicated()]
    need = ["Open", "High", "Low", "Close"]
    if not all(c in df.columns for c in need):
        return pd.DataFrame()
    if "Volume" not in df.columns:
        df["Volume"] = 0
    df = df[need + ["Volume"]].copy()
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna(subset=["Close"])
    df["Volume"] = df["Volume"].fillna(0)
    df = df.ffill()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def _download(ticker, period="max"):
    raw = yf.download(
        ticker, period=period, interval="1d", auto_adjust=False,
        progress=False, threads=False,
    )
    return _clean(raw)


@st.cache_data(ttl=900, show_spinner="Lade Kursdaten …")
def load_history(ticker):
    df = _download(ticker, "max")
    if df.empty:
        # Ausnahme statt leerem Ergebnis: so wird ein Fehlversuch nicht zwischengespeichert
        raise ValueError(f"Keine Kursdaten für „{ticker}“ gefunden.")
    return df


# --------------------------------------------------------------------------
# Kennzahlen
# --------------------------------------------------------------------------
def true_range(df):
    pc = df["Close"].shift(1)
    return pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)


def wilder_smooth(x, n=14):
    """Wilder-Glättung (wie bei ATR/RSI üblich); das erste Element wird ignoriert."""
    v = x.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    if len(v) <= n:
        return pd.Series(out, index=x.index)
    out[n] = np.nanmean(v[1:n + 1])
    for i in range(n + 1, len(v)):
        out[i] = (out[i - 1] * (n - 1) + v[i]) / n
    return pd.Series(out, index=x.index)


def atr(df, n=14):
    return wilder_smooth(true_range(df), n)


def rsi(close, n=14):
    d = close.diff()
    ag = wilder_smooth(d.clip(lower=0), n)
    al = wilder_smooth((-d).clip(lower=0), n)
    out = 100 - 100 / (1 + ag / al)
    return out.where(~(al == 0), 100.0)


def trend_label(close, sma90, sma200):
    if not _bad(sma90) and not _bad(sma200):
        if close > sma90 and sma90 >= sma200:
            return "Aufwärts"
        if close < sma90 and sma90 <= sma200:
            return "Abwärts"
        return "Neutral"
    if not _bad(sma90):
        return "Aufwärts" if close > sma90 else "Abwärts"
    return "Neutral"


def compute_metrics(df):
    close = df["Close"]
    n = len(df)
    last = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if n > 1 else np.nan
    sma = lambda k: float(close.rolling(k).mean().iloc[-1]) if n >= k else np.nan
    a = atr(df).iloc[-1] if n > 15 else np.nan
    r = rsi(close).iloc[-1] if n > 15 else np.nan
    w = df.iloc[-252:]
    m = {
        "close": last,
        "prev": prev,
        "day_pct": (last / prev - 1) * 100 if prev and not _bad(prev) else np.nan,
        "sma9": sma(9), "sma26": sma(26), "sma30": sma(30), "sma90": sma(90), "sma200": sma(200),
        "atr": float(a), "rsi": float(r),
        "tr_max28": float(true_range(df).iloc[-28:].max()) if n > 2 else np.nan,
        "hi52": float(w["High"].max()), "lo52": float(w["Low"].min()),
    }
    m["atr_pct"] = m["atr"] / last * 100 if last else np.nan
    m["d90"] = (last / m["sma90"] - 1) * 100 if not _bad(m["sma90"]) else np.nan
    m["d200"] = (last / m["sma200"] - 1) * 100 if not _bad(m["sma200"]) else np.nan
    m["d_hi52"] = (last / m["hi52"] - 1) * 100
    m["d_lo52"] = (last / m["lo52"] - 1) * 100
    m["trend"] = trend_label(last, m["sma90"], m["sma200"])
    return m


def high_low(vis):
    hi_date = vis["High"].idxmax()
    lo_date = vis["Low"].idxmin()
    hi, lo = float(vis["High"].max()), float(vis["Low"].min())
    return {
        "hi": hi, "lo": lo, "hi_date": hi_date, "lo_date": lo_date,
        "diff": hi - lo, "diff_pct": (hi / lo - 1) * 100 if lo else np.nan,
        "up_first": lo_date < hi_date,  # Tief vor Hoch = Anstieg
        "bars": abs(int(vis.index.get_loc(hi_date)) - int(vis.index.get_loc(lo_date))),
    }


def regression_channel(close, mode, k):
    """Lineare Regression über den Zeitraum plus Kanal (Standardabweichung oder Extremwerte)."""
    x = np.arange(len(close), dtype=float)
    y = close.to_numpy(dtype=float)
    b, a = np.polyfit(x, y, 1)
    trend = a + b * x
    resid = y - trend
    if mode == "Extremwerte":
        up, lo = float(resid.max()), float(resid.min())
    else:
        sd = float(resid.std(ddof=1))
        up, lo = k * sd, -k * sd
    var = float(y.var())
    return {
        "trend": pd.Series(trend, index=close.index),
        "upper": pd.Series(trend + up, index=close.index),
        "lower": pd.Series(trend + lo, index=close.index),
        "slope": float(b),
        "width": up - lo,
        "r2": 1 - float(resid.var()) / var if var > 0 else np.nan,
    }


# --------------------------------------------------------------------------
# Eigene Linien
# --------------------------------------------------------------------------
def bar_at(df, d):
    """Position des Handelstags an oder vor dem Datum d."""
    i = int(df.index.searchsorted(pd.Timestamp(d), side="right")) - 1
    return max(0, min(i, len(df) - 1))


def line_measures(df, ln, ticker):
    n = len(df)
    last = float(df["Close"].iloc[-1])
    i1, p1 = bar_at(df, ln["d1"]), float(ln["p1"])
    out = []
    if ln["type"] == "trend":
        i2, p2 = bar_at(df, ln["d2"]), float(ln["p2"])
        bars = i2 - i1
        delta = p2 - p1
        slope = delta / bars if bars else np.nan
        days = abs((df.index[i2] - df.index[i1]).days)
        now = p1 + slope * (n - 1 - i1)
        out += [
            ("Punkt 1", f"{fdate(df.index[i1])} · {money(p1, ticker)}"),
            ("Punkt 2", f"{fdate(df.index[i2])} · {money(p2, ticker)}"),
            ("Abstand", f"{money(delta, ticker, sign=True)} ({pct(delta / p1 * 100 if p1 else np.nan)})"),
            ("Zeit", f"{days} Kalendertage · {abs(bars)} Handelstage"),
            ("Steigung", f"{money(slope, ticker, sign=True)} je Handelstag · {money(slope * MONTH_BARS, ticker, sign=True)} je Monat"),
            ("Linie heute (verlängert)", money(now, ticker)),
            ("Kurs zur Linie", f"{money(last - now, ticker, sign=True)} ({pct((last / now - 1) * 100 if now > 0 else np.nan)})"),
        ]
    elif ln["type"] == "hline":
        out += [
            ("Kurslinie", money(p1, ticker)),
            ("Kurs zur Linie", f"{money(last - p1, ticker, sign=True)} ({pct((last / p1 - 1) * 100 if p1 > 0 else np.nan)})"),
        ]
    else:  # fib
        i2, p2 = bar_at(df, ln["d2"]), float(ln["p2"])
        move = p2 - p1
        out += [
            ("Bewegung", f"{fdate(df.index[i1])} {money(p1, ticker)} → {fdate(df.index[i2])} {money(p2, ticker)}"),
            ("Größe", f"{money(move, ticker, sign=True)} ({pct(move / p1 * 100 if p1 else np.nan)})"),
        ]
        levels = " · ".join(f"{de(r * 100, 1)} %: {de(p2 - move * r)}" for r in FIB_LEVELS)
        out.append(("Rücksetzer-Marken", levels))
    return out


def draw_line(fig, df, ln, v0, v1, idx):
    color = LINE_COLORS[idx % len(LINE_COLORS)]
    i1, p1 = bar_at(df, ln["d1"]), float(ln["p1"])
    if ln["type"] == "trend":
        i2, p2 = bar_at(df, ln["d2"]), float(ln["p2"])
        if i2 == i1:
            return
        slope = (p2 - p1) / (i2 - i1)
        start = min(i1, i2)
        end = v1 if ln.get("extend") else max(i1, i2)
        lo, hi = max(start, v0), min(end, v1)
        if hi < lo:
            return
        y = lambda i: p1 + slope * (i - i1)
        fig.add_trace(go.Scatter(
            x=[df.index[lo], df.index[hi]], y=[y(lo), y(hi)], mode="lines",
            line=dict(width=2.2, color=color), name=ln["name"]), row=1, col=1)
        pts = [(i, p) for i, p in ((i1, p1), (i2, p2)) if v0 <= i <= v1]
        if pts:
            fig.add_trace(go.Scatter(
                x=[df.index[i] for i, _ in pts], y=[p for _, p in pts], mode="markers",
                marker=dict(size=8, color=color), showlegend=False, hoverinfo="skip"), row=1, col=1)
    elif ln["type"] == "hline":
        fig.add_trace(go.Scatter(
            x=[df.index[v0], df.index[v1]], y=[p1, p1], mode="lines",
            line=dict(width=2, color=color, dash="dash"), name=ln["name"]), row=1, col=1)
    else:  # fib
        i2, p2 = bar_at(df, ln["d2"]), float(ln["p2"])
        move = p2 - p1
        lo = max(min(i1, i2), v0)
        if lo > v1:
            return
        for r in FIB_LEVELS:
            price = p2 - move * r
            fig.add_trace(go.Scatter(
                x=[df.index[lo], df.index[v1]], y=[price, price], mode="lines+text",
                text=["", f"{de(r * 100, 1)} %  {de(price)}"], textposition="top left",
                line=dict(width=1, color=color, dash="dot"),
                name=ln["name"] if r == 0 else None, showlegend=(r == 0),
                hoverinfo="skip"), row=1, col=1)


# --------------------------------------------------------------------------
# Diagramm
# --------------------------------------------------------------------------
def build_chart(df, v0, ticker, chart_type, inds, lines, reg_mode, reg_k):
    vis = df.iloc[v0:]
    close = df["Close"]
    show_vol = "Volumen" in inds and float(vis["Volume"].sum()) > 0
    show_rsi = "RSI 14" in inds
    rows = 1 + int(show_vol) + int(show_rsi)
    heights = [0.62] + ([0.14] if show_vol else []) + ([0.24] if show_rsi else [])
    total = sum(heights)
    heights = [h / total for h in heights]
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03, row_heights=heights)
    x = vis.index

    if chart_type == "Kerzen":
        fig.add_trace(go.Candlestick(
            x=x, open=vis["Open"], high=vis["High"], low=vis["Low"], close=vis["Close"],
            name="Kurs", increasing_line_color=UP, decreasing_line_color=DOWN, showlegend=False),
            row=1, col=1)
    else:
        fig.add_trace(go.Scatter(
            x=x, y=vis["Close"], mode="lines", name="Schlusskurs",
            line=dict(width=2, color=ACCENT)), row=1, col=1)

    for n_, col in SMA_COLORS.items():
        if f"SMA {n_}" in inds:
            fig.add_trace(go.Scatter(
                x=x, y=close.rolling(n_).mean().iloc[v0:], mode="lines", name=f"SMA {n_}",
                line=dict(width=1.4, color=col)), row=1, col=1)

    if "Kanal 20 (Hoch/Tief)" in inds:
        for ser, nm in ((df["High"].rolling(20).max(), "Kanal 20 oben"), (df["Low"].rolling(20).min(), "Kanal 20 unten")):
            fig.add_trace(go.Scatter(
                x=x, y=ser.iloc[v0:], mode="lines", name=nm,
                line=dict(width=1, color="#06b6d4", dash="dot")), row=1, col=1)

    if "Bollinger (20, 2)" in inds:
        mid = close.rolling(20).mean()
        sd = close.rolling(20).std(ddof=0)
        for ser, nm in ((mid + 2 * sd, "Bollinger oben"), (mid - 2 * sd, "Bollinger unten")):
            fig.add_trace(go.Scatter(
                x=x, y=ser.iloc[v0:], mode="lines", name=nm,
                line=dict(width=1, color="#94a3b8")), row=1, col=1)

    reg = None
    if "Trend & Kanal (Regression)" in inds and len(vis) >= 10:
        reg = regression_channel(vis["Close"], reg_mode, reg_k)
        fig.add_trace(go.Scatter(
            x=x, y=reg["lower"], mode="lines", name="Kanal unten",
            line=dict(width=1, color="rgba(251,146,60,0.7)")), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=x, y=reg["upper"], mode="lines", name="Kanal oben", fill="tonexty",
            fillcolor="rgba(251,146,60,0.10)", line=dict(width=1, color="rgba(251,146,60,0.7)")),
            row=1, col=1)
        fig.add_trace(go.Scatter(
            x=x, y=reg["trend"], mode="lines", name="Trend",
            line=dict(width=2, color="#fb923c", dash="dash")), row=1, col=1)

    hl = high_low(vis)
    if "Hoch/Tief markieren" in inds:
        fig.add_trace(go.Scatter(
            x=[hl["hi_date"]], y=[hl["hi"]], mode="markers+text", text=[f"Hoch {de(hl['hi'])}"],
            textposition="top center", marker=dict(symbol="triangle-down", size=12, color=DOWN),
            showlegend=False, hoverinfo="skip"), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[hl["lo_date"]], y=[hl["lo"]], mode="markers+text", text=[f"Tief {de(hl['lo'])}"],
            textposition="bottom center", marker=dict(symbol="triangle-up", size=12, color=UP),
            showlegend=False, hoverinfo="skip"), row=1, col=1)

    for k, ln in enumerate(lines):
        draw_line(fig, df, ln, v0, len(df) - 1, k)

    r = 2
    if show_vol:
        colors = np.where(vis["Close"] >= vis["Open"], UP, DOWN)
        fig.add_trace(go.Bar(x=x, y=vis["Volume"], marker_color=colors, name="Volumen", showlegend=False),
                      row=r, col=1)
        fig.update_yaxes(title_text="Volumen", row=r, col=1)
        r += 1
    if show_rsi:
        fig.add_trace(go.Scatter(
            x=x, y=rsi(close).iloc[v0:], mode="lines", name="RSI 14",
            line=dict(width=1.5, color="#a78bfa"), showlegend=False), row=r, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=DOWN, row=r, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=UP, row=r, col=1)
        fig.update_yaxes(range=[0, 100], title_text="RSI 14", row=r, col=1)

    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
    fig.update_layout(
        height=760 if rows > 1 else 560,
        margin=dict(l=8, r=8, t=30, b=8),
        legend=dict(orientation="h", y=1.04, x=0),
        hovermode="x unified",
        dragmode="pan",
    )
    return fig, reg, hl


PLOT_CONFIG = {
    "scrollZoom": True,
    "displaylogo": False,
    "modeBarButtonsToAdd": ["drawline", "drawopenpath", "drawrect", "eraseshape"],
}


# --------------------------------------------------------------------------
# Watchlist
# --------------------------------------------------------------------------
DEFAULT_WL_TEXT = "\n".join(f"{t}, {n}" for n, t in WATCHLIST.items())


def parse_watchlist(text):
    out = {}
    for line in str(text).splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.replace(";", ",").split(",", 1)]
        t = parts[0].upper()
        if not t:
            continue
        name = parts[1] if len(parts) > 1 and parts[1] else t
        out[name] = t
    return out


def resolve(name, wl):
    if name in INDICES:
        return INDICES[name]
    if name in wl:
        return wl[name]
    return name.upper()


# --------------------------------------------------------------------------
# Session-Zustand
# --------------------------------------------------------------------------
if "lines" not in st.session_state:
    st.session_state["lines"] = {}
if "imported_sig" not in st.session_state:
    st.session_state["imported_sig"] = None

wl = parse_watchlist(st.session_state.get("wl_text", DEFAULT_WL_TEXT)) or dict(WATCHLIST)

# --------------------------------------------------------------------------
# Seitenleiste
# --------------------------------------------------------------------------
with st.sidebar:
    st.title("📈 Börsen-Charts")
    choice = st.selectbox("Aktie / Wert", list(wl.keys()) + ["Eigener Ticker …"], index=0)
    if choice == "Eigener Ticker …":
        main_ticker = st.text_input("Yahoo-Ticker (z. B. SAP.DE)", value="SAP.DE", key="custom_main").strip().upper()
        main_name = main_ticker
    else:
        main_ticker, main_name = wl[choice], choice

    tf_label = st.radio("Zeitraum", list(TIMEFRAMES), index=3, horizontal=True)
    chart_type = st.radio("Diagramm", ["Kerzen", "Linie"], horizontal=True)
    inds = st.multiselect("Anzeigen", IND_OPTIONS, default=IND_DEFAULT)

    with st.expander("Trendkanal-Einstellungen"):
        reg_mode = st.radio("Kanalart", ["Standardabweichung", "Extremwerte"],
                            help="Standardabweichung: Kanal aus k × Streuung um die Trendlinie. "
                                 "Extremwerte: Parallelen durch den höchsten und tiefsten Kurs.")
        reg_k = st.slider("k (Standardabweichungen)", 1.0, 3.0, 2.0, 0.5, disabled=(reg_mode == "Extremwerte"))

    st.markdown("**Vergleich**")
    comp_options = list(INDICES) + [n for n in wl if n != main_name]
    comp_sel = st.multiselect("Vergleichswerte", comp_options, default=["DAX"])
    comp_extra = st.text_input("Weitere Ticker (mit Komma getrennt)", value="", placeholder="z. B. SAP.DE, ^GDAXI")

    if st.button("🔄 Daten neu laden"):
        st.cache_data.clear()
        st.rerun()
    st.caption("Datenquelle: Yahoo Finance, evtl. verzögert. Keine Anlageempfehlung.")

# --------------------------------------------------------------------------
# Hauptdaten
# --------------------------------------------------------------------------
if not main_ticker:
    st.info("Bitte einen Ticker eingeben.")
    st.stop()

try:
    df = load_history(main_ticker)
except Exception as e:  # noqa: BLE001
    st.error(f"Keine Daten für „{main_ticker}“: {e}")
    st.caption("Tipp: Yahoo-Ticker verwenden, z. B. EVT.DE für Evotec, ^GDAXI für den DAX. "
               "Das Google-Format (ETR:EVT) funktioniert hier nicht.")
    st.stop()

if len(df) < 5:
    st.warning("Zu wenige Kursdaten für eine Auswertung.")
    st.stop()

bars = TIMEFRAMES[tf_label]
v0 = max(0, len(df) - bars) if bars else 0
vis = df.iloc[v0:]
M = compute_metrics(df)

st.subheader(f"{main_name} · {main_ticker}")
st.caption(f"Letzter Handelstag in den Daten: {fdate(df.index[-1])}")

tab_chart, tab_cmp, tab_ov, tab_help = st.tabs(["📈 Chart", "⚖️ Vergleich", "📋 Übersicht", "ℹ️ Hilfe"])

# ==========================================================================
# TAB 1: Chart
# ==========================================================================
with tab_chart:
    c = st.columns(4)
    c[0].metric("Kurs", money(M["close"], main_ticker), pct(M["day_pct"]))
    rsi_zone = "überkauft" if M["rsi"] > 70 else "überverkauft" if M["rsi"] < 30 else "neutral"
    c[1].metric("RSI (14)", de(M["rsi"], 1), rsi_zone, delta_color="off")
    c[2].metric("ATR (14)", money(M["atr"], main_ticker), pct(M["atr_pct"], sign=False) + " vom Kurs", delta_color="off")
    c[3].metric("Trend (SMA 90/200)", M["trend"])
    c = st.columns(4)
    last = df.iloc[-1]
    c[0].metric("Hoch / Tief (letzter Tag)", f"{de(last['High'])} / {de(last['Low'])}")
    c[1].metric("SMA 90", money(M["sma90"], main_ticker), pct(M["d90"]) + " Abstand", delta_color="off")
    c[2].metric("SMA 200", money(M["sma200"], main_ticker), pct(M["d200"]) + " Abstand", delta_color="off")
    c[3].metric("52-Wochen Hoch / Tief", f"{de(M['hi52'])} / {de(M['lo52'])}",
                f"{pct(M['d_hi52'])} vom Hoch", delta_color="off")

    lines = st.session_state["lines"].setdefault(main_ticker, [])
    fig, reg, hl = build_chart(df, v0, main_ticker, chart_type, inds, lines, reg_mode, reg_k)
    st.plotly_chart(fig, width="stretch", config=PLOT_CONFIG)
    st.caption("Mit dem Finger verschieben, mit zwei Fingern zoomen. Die Zeichenwerkzeuge in der Symbolleiste "
               "des Diagramms (Linie, Rechteck, Radierer) sind nur zum Anschauen: Sie werden nicht gespeichert "
               "und nicht gemessen. Zum Messen die Felder unten benutzen.")

    # ---- Hoch / Tief
    with st.expander("📏 Hoch / Tief im Zeitraum", expanded=True):
        c = st.columns(4)
        c[0].metric("Hoch", money(hl["hi"], main_ticker), fdate(hl["hi_date"]), delta_color="off")
        c[1].metric("Tief", money(hl["lo"], main_ticker), fdate(hl["lo_date"]), delta_color="off")
        c[2].metric("Abstand Hoch–Tief", money(hl["diff"], main_ticker),
                    pct(hl["diff_pct"], sign=False) + " vom Tief", delta_color="off")
        c[3].metric("Dazwischen", f"{hl['bars']} Handelstage",
                    "Anstieg (Tief → Hoch)" if hl["up_first"] else "Rückgang (Hoch → Tief)", delta_color="off")
        cur = float(vis["Close"].iloc[-1])
        st.caption(f"Aktueller Kurs: {pct((cur / hl['hi'] - 1) * 100)} zum Hoch, "
                   f"{pct((cur / hl['lo'] - 1) * 100)} zum Tief.")

    # ---- Trend / Kanal
    if reg is not None:
        with st.expander("📐 Trend und Kanal (Regression über den Zeitraum)", expanded=True):
            slope_m = reg["slope"] * MONTH_BARS
            end_trend = float(reg["trend"].iloc[-1])
            width_pct = reg["width"] / end_trend * 100 if end_trend > 0 else np.nan
            lo_e, up_e = float(reg["lower"].iloc[-1]), float(reg["upper"].iloc[-1])
            pos = (cur - lo_e) / (up_e - lo_e) * 100 if up_e > lo_e else np.nan
            c = st.columns(4)
            c[0].metric("Steigung je Monat", money(slope_m, main_ticker, sign=True),
                        pct(slope_m / end_trend * 100 if end_trend > 0 else np.nan) + " vom Trendwert", delta_color="off")
            c[1].metric("Kanalbreite", money(reg["width"], main_ticker), pct(width_pct, sign=False) + " vom Trendwert", delta_color="off")
            c[2].metric("Kurs im Kanal", pct(pos, 0, sign=False), "0 % = unten, 100 % = oben", delta_color="off")
            c[3].metric("Bestimmtheit R²", de(reg["r2"], 2), "1 = sehr gerader Trend", delta_color="off")
            st.caption(f"Ein Monat = {MONTH_BARS} Handelstage. Kanal: "
                       f"{'k = ' + de(reg_k, 1) + ' × Standardabweichung' if reg_mode != 'Extremwerte' else 'durch Höchst- und Tiefstwerte'}.")

    # ---- Eigene Linien
    with st.expander("✏️ Eigene Linien zeichnen und messen", expanded=False):
        dmin, dmax = df.index[0].date(), df.index[-1].date()
        typ = st.selectbox("Linienart", ["Trendlinie (2 Punkte)", "Waagerechte Linie (1 Kurs)", "Fibonacci (2 Punkte)"],
                           key=f"typ_{main_ticker}")
        two = not typ.startswith("Waagerecht")
        c1, c2 = st.columns(2)
        d1 = c1.date_input("Punkt 1 – Datum", value=vis.index[0].date(), min_value=dmin, max_value=dmax, key=f"d1_{main_ticker}")
        d2 = c2.date_input("Punkt 2 – Datum", value=dmax, min_value=dmin, max_value=dmax,
                           key=f"d2_{main_ticker}", disabled=not two)
        manual = st.checkbox("Kurse selbst eingeben (sonst Schlusskurs des Tages)", key=f"man_{main_ticker}")
        p1 = float(df["Close"].iloc[bar_at(df, d1)])
        p2 = float(df["Close"].iloc[bar_at(df, d2)])
        if manual:
            c1, c2 = st.columns(2)
            p1 = c1.number_input("Punkt 1 – Kurs" if two else "Kurs", value=round(p1, 2), step=0.01, format="%.2f",
                                 key=f"p1_{main_ticker}_{d1}")
            if two:
                p2 = c2.number_input("Punkt 2 – Kurs", value=round(p2, 2), step=0.01, format="%.2f",
                                     key=f"p2_{main_ticker}_{d2}")
        extend = False
        if typ.startswith("Trend"):
            extend = st.checkbox("Bis zum letzten Handelstag verlängern", value=True, key=f"ext_{main_ticker}")

        if st.button("Linie zeichnen", key="add_line", type="primary"):
            if two and bar_at(df, d1) == bar_at(df, d2):
                st.error("Die beiden Punkte liegen auf demselben Handelstag. Bitte zwei verschiedene Tage wählen.")
            elif p1 <= 0 or (two and p2 <= 0):
                st.error("Der Kurs muss größer als 0 sein.")
            else:
                kind = "trend" if typ.startswith("Trend") else "hline" if not two else "fib"
                label = {"trend": "Trend", "hline": "Linie", "fib": "Fibonacci"}[kind]
                count = sum(1 for x in lines if x["type"] == kind) + 1
                lines.append({
                    "id": uuid.uuid4().hex[:8], "type": kind, "name": f"{label} {count}",
                    "d1": str(d1), "p1": p1, "d2": str(d2), "p2": p2 if two else p1, "extend": extend,
                })
                st.rerun()

        if lines:
            st.markdown("**Gezeichnete Linien**")
        for ln in list(lines):
            with st.container(border=True):
                a, b = st.columns([6, 1])
                a.markdown(f"**{ln['name']}**")
                a.markdown("  \n".join(f"{lab}: {val}" for lab, val in line_measures(df, ln, main_ticker)))
                if b.button("🗑", key=f"del_{ln['id']}", help="Linie löschen"):
                    lines.remove(ln)
                    st.rerun()

        st.markdown("**Sichern**")
        st.caption("Linien bleiben nur, solange die Seite offen ist. Zum Aufheben exportieren und später wieder importieren.")
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Linien exportieren (JSON)", data=json.dumps(st.session_state["lines"], ensure_ascii=False, indent=1),
                           file_name="linien.json", mime="application/json")
        up = c2.file_uploader("Linien importieren", type="json", label_visibility="collapsed")
        if up is not None:
            sig = (up.name, up.size)
            if st.session_state["imported_sig"] != sig:
                try:
                    data = json.loads(up.getvalue().decode("utf-8"))
                    for t, items in data.items():
                        have = {x["id"] for x in st.session_state["lines"].setdefault(t, [])}
                        st.session_state["lines"][t] += [x for x in items if x.get("id") not in have]
                    st.session_state["imported_sig"] = sig
                    st.rerun()
                except Exception:  # noqa: BLE001
                    st.error("Die Datei konnte nicht gelesen werden.")

# ==========================================================================
# TAB 2: Vergleich
# ==========================================================================
with tab_cmp:
    names = {main_name: main_ticker}
    for nm in comp_sel:
        names[nm] = resolve(nm, wl)
    for t in [s.strip().upper() for s in comp_extra.replace(";", ",").split(",") if s.strip()]:
        names[t] = t

    if len(names) < 2:
        st.info("Wähle links mindestens einen Vergleichswert, z. B. den DAX.")
    else:
        closes, failed = {}, []
        for nm, t in names.items():
            try:
                closes[nm] = load_history(t)["Close"]
            except Exception:  # noqa: BLE001
                failed.append(f"{nm} ({t})")
        if failed:
            st.warning("Keine Daten für: " + ", ".join(failed))

        if len(closes) >= 2 and main_name in closes:
            frame = pd.concat(closes, axis=1).sort_index().ffill()
            frame = frame.iloc[-bars:] if bars else frame
            frame = frame.dropna()
            if len(frame) < 3:
                st.warning("Zu wenige gemeinsame Handelstage im gewählten Zeitraum.")
            else:
                norm = frame / frame.iloc[0] * 100
                st.caption(f"Alle Kurse starten am {fdate(frame.index[0])} bei 100 %. "
                           "Das ist der erste Tag, an dem alle gewählten Werte Kurse haben.")
                f2 = go.Figure()
                for col in norm.columns:
                    is_main = col == main_name
                    f2.add_trace(go.Scatter(
                        x=norm.index, y=norm[col], mode="lines", name=col,
                        line=dict(width=3 if is_main else 1.8)))
                f2.add_hline(y=100, line_dash="dot", line_color="#94a3b8")
                f2.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                f2.update_layout(height=480, margin=dict(l=8, r=8, t=30, b=8), hovermode="x unified",
                                 dragmode="pan", legend=dict(orientation="h", y=1.08, x=0),
                                 yaxis_title="Entwicklung (Start = 100)")
                st.plotly_chart(f2, width="stretch", config={"scrollZoom": True, "displaylogo": False})

                rets = frame.pct_change().dropna()
                rows_ = []
                for col in frame.columns:
                    s = frame[col]
                    dd = (s / s.cummax() - 1).min() * 100
                    rows_.append({
                        "Wert": col,
                        "Entwicklung %": (s.iloc[-1] / s.iloc[0] - 1) * 100,
                        "Größter Rückgang %": dd,
                        "Schwankung p. a. %": rets[col].std() * np.sqrt(252) * 100,
                        "Korrelation zu " + main_name: rets[col].corr(rets[main_name]),
                    })
                tbl = pd.DataFrame(rows_)
                st.dataframe(tbl, hide_index=True, width="stretch", column_config={
                    "Entwicklung %": st.column_config.NumberColumn(format="%.2f"),
                    "Größter Rückgang %": st.column_config.NumberColumn(format="%.2f"),
                    "Schwankung p. a. %": st.column_config.NumberColumn(format="%.1f"),
                    "Korrelation zu " + main_name: st.column_config.NumberColumn(format="%.2f"),
                })
                st.caption("Größter Rückgang: tiefster Abstand zum jeweils vorherigen Höchststand im Zeitraum. "
                           "Korrelation: 1 = bewegt sich gleich, 0 = unabhängig, −1 = gegenläufig (Tagesrenditen).")

                others = [c for c in frame.columns if c != main_name]
                bench = st.selectbox("Relative Stärke gegenüber", others, key="rel_bench")
                ratio = frame[main_name] / frame[bench]
                ratio = ratio / ratio.iloc[0] * 100
                f3 = go.Figure(go.Scatter(x=ratio.index, y=ratio, mode="lines", line=dict(width=2, color="#fb923c"),
                                          name=f"{main_name} / {bench}"))
                f3.add_hline(y=100, line_dash="dot", line_color="#94a3b8")
                f3.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
                f3.update_layout(height=300, margin=dict(l=8, r=8, t=10, b=8), dragmode="pan", hovermode="x unified")
                st.plotly_chart(f3, width="stretch", config={"scrollZoom": True, "displaylogo": False})
                diff = ratio.iloc[-1] - 100
                st.caption(f"Steigt die Linie, entwickelt sich {main_name} besser als {bench}. "
                           f"Im Zeitraum: {de(diff, 1, ' Punkte', sign=True)} "
                           f"({'besser' if diff > 0 else 'schlechter'} als {bench}).")

# ==========================================================================
# TAB 3: Übersicht / Scanner
# ==========================================================================
with tab_ov:
    st.markdown("**Watchlist** (eine Zeile pro Wert: `Ticker, Name`)")
    st.text_area("Watchlist", value=DEFAULT_WL_TEXT, key="wl_text", height=190, label_visibility="collapsed")
    st.caption("Änderungen gelten, solange die Seite offen ist. Dauerhaft änderst du die Liste im Programmcode (WATCHLIST).")

    def scan(items):
        def work(item):
            nm, t = item
            try:
                d = _download(t, "3y")
                if len(d) < 5:
                    return None
                m = compute_metrics(d)
                return {
                    "Name": nm, "Ticker": t, "Kurs": m["close"], "Tag %": m["day_pct"], "RSI 14": m["rsi"],
                    "ATR %": m["atr_pct"], "zu SMA 90 %": m["d90"], "zu SMA 200 %": m["d200"],
                    "zum 52W-Hoch %": m["d_hi52"], "zum 52W-Tief %": m["d_lo52"], "Trend": m["trend"],
                }
            except Exception:  # noqa: BLE001
                return None
        with ThreadPoolExecutor(max_workers=6) as ex:
            res = list(ex.map(work, items))
        return [r for r in res if r], [it[0] for it, r in zip(items, res) if r is None]

    if st.button("🔍 Watchlist scannen", key="scan", type="primary"):
        with st.spinner("Scanne alle Werte …"):
            rows_, miss = scan(list(wl.items()))
        st.session_state["scan_df"] = pd.DataFrame(rows_)
        st.session_state["scan_missing"] = miss

    sdf = st.session_state.get("scan_df")
    if sdf is not None and len(sdf):
        if st.session_state.get("scan_missing"):
            st.warning("Keine Daten für: " + ", ".join(st.session_state["scan_missing"]))
        flt = st.radio("Filter", ["Alle", "Aufwärtstrend", "Abwärtstrend", "RSI < 35", "RSI > 65"], horizontal=True)
        v = sdf
        if flt == "Aufwärtstrend":
            v = sdf[sdf["Trend"] == "Aufwärts"]
        elif flt == "Abwärtstrend":
            v = sdf[sdf["Trend"] == "Abwärts"]
        elif flt == "RSI < 35":
            v = sdf[sdf["RSI 14"] < 35]
        elif flt == "RSI > 65":
            v = sdf[sdf["RSI 14"] > 65]
        c = st.columns(3)
        c[0].metric("Werte", f"{len(v)} von {len(sdf)}")
        c[1].metric("Aufwärts / Abwärts", f"{int((sdf['Trend'] == 'Aufwärts').sum())} / {int((sdf['Trend'] == 'Abwärts').sum())}")
        c[2].metric("RSI < 30 / > 70", f"{int((sdf['RSI 14'] < 30).sum())} / {int((sdf['RSI 14'] > 70).sum())}")
        num = st.column_config.NumberColumn
        st.dataframe(v, hide_index=True, width="stretch", column_config={
            "Kurs": num(format="%.2f"), "Tag %": num(format="%.2f"), "RSI 14": num(format="%.1f"),
            "ATR %": num(format="%.2f"), "zu SMA 90 %": num(format="%.1f"), "zu SMA 200 %": num(format="%.1f"),
            "zum 52W-Hoch %": num(format="%.1f"), "zum 52W-Tief %": num(format="%.1f"),
        })
        st.caption("Trend: Aufwärts = Kurs über SMA 90 und SMA 90 über SMA 200; Abwärts = Kurs unter SMA 90 und SMA 90 "
                   "unter SMA 200; sonst Neutral. Spalten sortierst du per Tipp auf die Überschrift.")
    elif sdf is not None:
        st.warning("Es konnten keine Daten geladen werden.")

# ==========================================================================
# TAB 4: Hilfe
# ==========================================================================
with tab_help:
    st.markdown(
        """
**So funktioniert es**

1. Links den Wert und den Zeitraum wählen. Ist die Seitenleiste zu, öffnest du sie oben links mit dem Pfeil.
2. Im Tab **Chart** siehst du Kurs, Kennzahlen, Hoch/Tief sowie Trend und Kanal.
3. Im Tab **Vergleich** werden der Hauptwert und die Vergleichswerte auf 100 % gesetzt, dazu Entwicklung, größter Rückgang, Schwankung und Korrelation.
4. Im Tab **Übersicht** scannst du die ganze Watchlist.

**Eigene Linien messen:** Im Tab Chart bei „Eigene Linien“ zwei Daten wählen, auf „Linie zeichnen“ tippen. Der Kurs kommt automatisch aus den Daten, oder du gibst ihn selbst ein.
Angezeigt werden Abstand in Euro und Prozent, Zeitspanne, Steigung und der Abstand des aktuellen Kurses zur Linie.

**Ticker:** Hier gelten Yahoo-Ticker, nicht das Google-Format. Beispiele: Evotec `EVT.DE`, Bayer `BAYN.DE`, DAX `^GDAXI`, S&P 500 `^GSPC`, Nvidia `NVDA`.

**Hinweise**

- Ein Monat sind 21 Handelstage. Steigungen beziehen sich auf Handelstage.
- Kurse sind nicht um Dividenden bereinigt. Die Daten können verzögert sein oder Lücken haben.
- Kennzahlen (SMA, RSI, ATR) werden aus den Tageskursen berechnet und können von anderen Anbietern leicht abweichen.
- Dieses Programm zeigt Daten und gibt keine Anlageempfehlungen.
        """
    )
