import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime

st.set_page_config(
    page_title="SCRIPT VIP • Escáner Web",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #0F172A; color: #F8FAFC; }
    .card-ind {
        background-color: #1E293B;
        padding: 12px 16px;
        border-radius: 10px;
        border: 1px solid #334155;
        margin-bottom: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .badge-up {
        background-color: #064E3B;
        color: #34D399;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 13px;
    }
    .badge-down {
        background-color: #7F1D1D;
        color: #F87171;
        padding: 4px 10px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 13px;
    }
</style>
""", unsafe_allow_html=True)

PARES_MAP = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "AUD/USD": "AUDUSD=X",
    "EUR/JPY": "EURJPY=X",
    "ORO (XAU)": "GC=F",
    "ONDO": "ONDO-USD",
    "RAYDIUM": "RAY-USD",
    "RENDER": "RENDER-USD"
}

DECIMALES_MAP = {
    "EUR/USD": 5, "GBP/USD": 5, "USD/JPY": 3,
    "AUD/USD": 5, "EUR/JPY": 3, "ORO (XAU)": 2,
    "ONDO": 4, "RAYDIUM": 4, "RENDER": 4
}

def calcular_6_indicadores(df):
    close, high, low = df["Close"], df["High"], df["Low"]

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    sig_line = macd_line.ewm(span=9, adjust=False).mean()
    voto_macd = "SUBIDA" if macd_line.iloc[-1] > sig_line.iloc[-1] else "BAJADA"

    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    voto_ema = "SUBIDA" if ema9.iloc[-1] > ema21.iloc[-1] else "BAJADA"

    tenkan = (high.rolling(9).max() + low.rolling(9).min()) / 2
    kijun = (high.rolling(26).max() + low.rolling(26).min()) / 2
    voto_ichi = "SUBIDA" if (tenkan.iloc[-1] > kijun.iloc[-1] and close.iloc[-1] >= kijun.iloc[-1]) else "BAJADA"

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(10).mean()
    hl2 = (high + low) / 2
    upper = hl2 + 3 * atr
    lower = hl2 - 3 * atr
    st_dir = 1
    for i in range(11, len(df)):
        if close.iloc[i] > upper.iloc[i - 1]:
            st_dir = 1
        elif close.iloc[i] < lower.iloc[i - 1]:
            st_dir = -1
    voto_st = "SUBIDA" if st_dir == 1 else "BAJADA"

    psar = close.iloc[0]
    bull = True
    af = 0.02
    ep = high.iloc[0]
    for i in range(1, len(df)):
        psar = psar + af * (ep - psar)
        if bull:
            if low.iloc[i] < psar:
                bull, psar, ep, af = False, ep, low.iloc[i], 0.02
            elif high.iloc[i] > ep:
                ep, af = high.iloc[i], min(af + 0.02, 0.2)
        else:
            if high.iloc[i] > psar:
                bull, psar, ep, af = True, ep, high.iloc[i], 0.02
            elif low.iloc[i] < ep:
                ep, af = low.iloc[i], min(af + 0.02, 0.2)
    voto_psar = "SUBIDA" if bull else "BAJADA"

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr14 = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14)
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / tr14)
    voto_adx = "SUBIDA" if plus_di.iloc[-1] > minus_di.iloc[-1] else "BAJADA"

    return {
        "MACD": voto_macd,
        "SuperTrend": voto_st,
        "Cruce EMA": voto_ema,
        "Ichimoku": voto_ichi,
        "Parabolic SAR": voto_psar,
        "ADX / DI": voto_adx
    }
st.title("⚡ SCRIPT VIP • Escáner Web en Tiempo Real")
st.caption("Consulta instantánea de los 6 indicadores y niveles institucionales para PC y Celular")

col1, col2, col3 = st.columns([2, 1, 2])
with col1:
    par = st.selectbox("Selecciona el Par:", list(PARES_MAP.keys()), index=0)
with col2:
    tf = st.selectbox("Temporalidad:", ["1m", "5m"], index=0)
with col3:
    st.write("")
    st.write("")
    analizar = st.button("⚡ ANALIZAR MERCADO AHORA", use_container_width=True, type="primary")

if analizar:
    ticker = PARES_MAP[par]
    periodo = "5d" if tf == "5m" else "1d"
    tf_caja = "1h" if tf == "5m" else "15m"
    etiqueta_caja = "H1" if tf == "5m" else "M15"
    dec = DECIMALES_MAP.get(par, 5)

    with st.spinner(f"Analizando {par} ({tf}) en vivo..."):
        df = yf.Ticker(ticker).history(period=periodo, interval=tf)
        df_caja = yf.Ticker(ticker).history(period="5d", interval=tf_caja)

    if df.empty or len(df) < 40:
        st.error("⚠️ Sin datos suficientes del servidor en este momento (prueba cambiar Temporalidad a 5m).")
    else:
        resultados = calcular_6_indicadores(df)
        precio_act = float(df["Close"].iloc[-1])
        techo = float(df_caja["High"].iloc[-1]) if not df_caja.empty else 0.0
        piso = float(df_caja["Low"].iloc[-1]) if not df_caja.empty else 0.0

        subidas = sum(1 for v in resultados.values() if v == "SUBIDA")
        bajadas = 6 - subidas

        if subidas > bajadas:
            pct = int(round((subidas / 6) * 100))
            st.success(f"### 📈 {par} ({tf}) @ {precio_act:.{dec}f} → MAYOR POSIBILIDAD DE SUBIDA ({pct}% • {subidas}/6)")
        elif bajadas > subidas:
            pct = int(round((bajadas / 6) * 100))
            st.error(f"### 📉 {par} ({tf}) @ {precio_act:.{dec}f} → MAYOR POSIBILIDAD DE BAJADA ({pct}% • {bajadas}/6)")
        else:
            st.warning(f"### ⚖️ {par} ({tf}) @ {precio_act:.{dec}f} → MERCADO DIVIDIDO / EMPATE (50% • 3/6)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Precio Actual", f"{precio_act:.{dec}f}")
        m2.metric(f"Techo {etiqueta_caja}", f"{techo:.{dec}f}")
        m3.metric(f"Piso {etiqueta_caja}", f"{piso:.{dec}f}")

        st.subheader("Lectura de los 6 Indicadores")
        c_izq, c_der = st.columns(2)
        items = list(resultados.items())
        for idx, (nombre, voto) in enumerate(items):
            clase = "badge-up" if voto == "SUBIDA" else "badge-down"
            html = f"""
            <div class="card-ind">
                <span style="font-weight:bold; font-size:15px;">{nombre}</span>
                <span class="{clase}">{voto}</span>
            </div>
            """
            if idx % 2 == 0:
                c_izq.markdown(html, unsafe_allow_html=True)
            else:
                c_der.markdown(html, unsafe_allow_html=True)

        st.caption(f"Última actualización: {datetime.now().strftime('%H:%M:%S')} hs")

