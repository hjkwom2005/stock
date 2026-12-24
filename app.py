import numpy as np, pandas as pd, streamlit as st, yfinance as yf
import plotly.graph_objects as go
import pandas_market_calendars as mcal

st.set_page_config(page_title="미국주식 예측", page_icon="📈")

@st.cache_data(ttl=86400)
def tickers():
    base = "https://www.nasdaqtrader.com/dynamic/symdir/"
    out = {}
    for f, col in [("nasdaqlisted.txt", "Symbol"), ("otherlisted.txt", "ACT Symbol")]:
        d = pd.read_csv(base + f, sep="|", keep_default_na=False)
        d = d[d["Test Issue"] == "N"]
        for s, n in zip(d[col], d["Security Name"]):
            out[s.replace(".", "-")] = n
    return out

@st.cache_data(ttl=3600)
def prices(sym):
    d = yf.Ticker(sym).history(period="10y", auto_adjust=True)
    d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
    if len(d):
        d.index = d.index.tz_localize(None).normalize()
        # 아직 끝나지 않은 오늘 봉은 제외
        now = pd.Timestamp.now(tz="America/New_York")
        if d.index[-1].date() == now.date() and now.hour < 16:
            d = d.iloc[:-1]
    return d

def patterns(d):
    o, h, l, c = d.Open, d.High, d.Low, d.Close
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    low_w = np.minimum(o, c) - l
    up_w = h - np.maximum(o, c)
    down = c.shift(1) < c.shift(6)
    up = c.shift(1) > c.shift(6)
    po, pc = o.shift(1), c.shift(1)
    return pd.DataFrame({
        "망치형": down & (low_w >= 2 * body) & (up_w <= .3 * rng),
        "유성형": up & (up_w >= 2 * body) & (low_w <= .3 * rng),
        "상승장악형": (pc < po) & (c > o) & (o <= pc) & (c >= po),
        "하락장악형": (pc > po) & (c < o) & (o >= pc) & (c <= po),
        "도지": body <= .1 * rng,
    })

def features(d):
    o, h, l, c = d.Open, d.High, d.Low, d.Close
    rng = (h - l).replace(0, np.nan)
    diff = c.diff()
    rsi = diff.clip(lower=0).rolling(14).mean() / diff.abs().rolling(14).mean()
    f = pd.DataFrame({
        "body": (c - o) / rng,
        "upper": (h - np.maximum(o, c)) / rng,
        "lower": (np.minimum(o, c) - l) / rng,
        "r5": c.pct_change(5), "r20": c.pct_change(20),
        "ma50": c / c.rolling(50).mean() - 1,
        "rsi": rsi,
        "vol": c.pct_change().rolling(20).std(),
        "volume": d.Volume / d.Volume.rolling(20).mean(),
    })
    f = f.replace([np.inf, -np.inf], np.nan)
    # 과거 값만 사용해 표준화 (미래 정보 차단)
    z = (f - f.expanding(60).mean()) / f.expanding(60).std()
    return z.clip(-3, 3)

# 예측 방식 후보: (이름, 비교할 지표, 비슷한 사례 수)
MODELS = [
    ("캔들 모양 중심", ["body", "upper", "lower", "r5"], 50),
    ("추세 중심", ["r5", "r20", "ma50", "rsi"], 50),
    ("캔들+추세+거래량", None, 40),
    ("전체 기간 평균", [], 0),
]

def forecast(Z, ret, t, h, cols, k):
    """t일 시점에 알 수 있던 자료만으로 h거래일 뒤 수익률 분포 추정"""
    end = t - h + 1
    past = ret[:end]
    ok = ~np.isnan(past)
    if k:
        X = Z[cols] if cols else Z
        X = X.values
        ok &= ~np.isnan(X[:end]).any(axis=1)
        if np.isnan(X[t]).any():
            return None
        idx = np.flatnonzero(ok)
        dist = ((X[idx] - X[t]) ** 2).sum(axis=1)
        idx = idx[np.argsort(dist)][:k]
    else:
        idx = np.flatnonzero(ok)
    if len(idx) < 30:
        return None
    return np.quantile(past[idx], [.1, .5, .9]), (past[idx] > 0).mean()

def backtest(Z, ret, h, cols, k, points):
    rows = []
    for t in points:
        r = forecast(Z, ret, t, h, cols, k)
        if r:
            (lo, mid, hi), p = r
            a = ret[t]
            rows.append((p >= .5, a > 0, abs(mid - a), lo <= a <= hi, abs(a)))
    return pd.DataFrame(rows, columns=["pred", "real", "err", "inside", "naive"])

st.title("미국주식 가격 예측")
st.warning("미래 가격은 누구도 맞힐 수 없습니다. 아래 숫자는 과거 통계일 뿐이며 투자 권유가 아닙니다.")

try:
    names = tickers()
    opts = sorted(names)
    sym = st.selectbox("종목 (티커를 입력해 검색)", opts,
                       index=opts.index("AAPL") if "AAPL" in opts else 0,
                       format_func=lambda s: f"{s}  {names[s][:45]}")
except Exception:
    sym = st.text_input("종목 목록을 못 불러왔어요. 티커 직접 입력", "AAPL").strip().upper()

today = pd.Timestamp.now(tz="America/New_York").date()
target = st.date_input("예측할 날짜", today + pd.Timedelta(days=30),
                       min_value=today + pd.Timedelta(days=1),
                       max_value=today + pd.Timedelta(days=365))

if st.button("예측하기", type="primary", width="stretch"):
    try:
        with st.spinner("시세를 불러와 백테스트 중..."):
            d = prices(sym)
    except Exception:
        st.error("시세를 불러오지 못했어요. 잠시 후 다시 눌러주세요.")
        st.stop()
    if len(d) < 500:
        st.error("과거 자료가 2년보다 짧거나 불러오지 못했어요. 다른 종목을 골라주세요.")
        st.stop()

    last = d.index[-1]
    days = mcal.get_calendar("NYSE").valid_days(last + pd.Timedelta(days=1), pd.Timestamp(target))
    h = len(days)
    if h == 0:
        st.info("그 날짜까지 새 거래일이 없어요. 더 뒤 날짜를 골라주세요.")
        st.stop()
    real_day = days[-1].date()
    if real_day != target:
        st.info(f"선택한 날은 휴장일이라 {real_day} 종가를 예측합니다.")

    Z = features(d)
    c = d.Close.values
    n = len(c)
    ret = np.full(n, np.nan)
    if h < n:
        ret[:-h] = c[h:] / c[:-h] - 1

    # 앞 구간에서 방식을 고르고, 뒤 구간(처음 보는 자료)에서 성적을 매김
    step = max(5, h // 4)
    points = np.arange(n // 2, n - h, step)
    split = len(points) * 2 // 3
    select, test = points[:split], points[split:]
    select = select[select + h <= test[0]] if len(test) else select
    scores = []
    for name, cols, k in MODELS:
        b = backtest(Z, ret, h, cols, k, select)
        if len(b):
            scores.append((b.err.mean(), name, cols, k))
    if not scores or not len(test):
        st.error("이 기간을 검증할 자료가 부족해요. 더 가까운 날짜를 골라주세요.")
        st.stop()
    _, name, cols, k = min(scores, key=lambda x: x[0])
    r = forecast(Z, ret, n - 1, h, cols, k)
    b = backtest(Z, ret, h, cols, k, test)
    if r is None or not len(b):
        st.error("비슷한 과거 사례가 부족해요.")
        st.stop()
    (lo, mid, hi), p = r
    now = c[-1]

    st.subheader(f"{sym}  {real_day}")
    st.metric("예측 중앙값", f"${now*(1+mid):,.2f}", f"{mid:+.1%}")
    st.write(f"기준 종가 ${now:,.2f} ({last.date()})")
    st.write(f"예상 범위(목표 80%): **${now*(1+lo):,.2f} ~ ${now*(1+hi):,.2f}**")
    st.write(f"비슷한 과거 사례 중 오른 비율: **{p:.0%}** · 선택된 방식: {name}")

    st.subheader("이 예측을 얼마나 믿을 수 있나")
    hit = (b.pred == b.real).mean()
    always = b.real.mean()
    a, e = st.columns(2)
    a.metric("방향 적중률", f"{hit:.0%}")
    e.metric("무조건 '상승'이라 할 때", f"{always:.0%}")
    a.metric("평균 가격 오차", f"{b.err.mean():.1%}")
    e.metric("'그대로'라 할 때 오차", f"{b.naive.mean():.1%}")
    st.write(f"실제 가격이 예상 범위 안에 든 비율: {b.inside.mean():.0%} (검증 {len(b)}회)")
    independent = max(1, (test[-1] - test[0]) // h + 1)
    if independent < 20:
        st.warning(f"기간이 겹치지 않는 검증은 약 {independent}회뿐이라 성적을 믿기 어렵습니다.")
    if hit <= always or b.err.mean() >= b.naive.mean():
        st.error("단순한 추측보다 낫지 않습니다. 이 예측은 참고하지 마세요.")
    else:
        st.success("과거 검증에서는 단순한 추측보다 나았습니다. 앞으로도 그렇다는 보장은 없습니다.")

    st.subheader("차트")
    v = d.tail(120)
    fig = go.Figure(go.Candlestick(x=v.index, open=v.Open, high=v.High, low=v.Low, close=v.Close, name="실제"))
    for q, label in [(hi, "상단"), (mid, "중앙"), (lo, "하단")]:
        fig.add_scatter(x=[last, pd.Timestamp(real_day)], y=[now, now*(1+q)], name=label, line=dict(dash="dot"))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_rangeslider_visible=False, legend_orientation="h")
    st.plotly_chart(fig, width="stretch")

    st.subheader(f"캔들패턴 백테스트 ({h}거래일 뒤)")
    P = patterns(d)
    rows = []
    for col in P:
        x = ret[P[col].values & ~np.isnan(ret)]
        rows.append({"패턴": col, "횟수": len(x),
                     "상승 비율": f"{(x > 0).mean():.0%}" if len(x) else "-",
                     "평균 수익": f"{x.mean():+.1%}" if len(x) else "-",
                     "오늘": "✅" if P[col].iloc[-1] else ""})
    rows.append({"패턴": "아무 날이나", "횟수": int((~np.isnan(ret)).sum()),
                 "상승 비율": f"{(ret[~np.isnan(ret)] > 0).mean():.0%}",
                 "평균 수익": f"{np.nanmean(ret):+.1%}", "오늘": ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
