import time
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

st.set_page_config(
    page_title="SCRIPT VIP • Radar & Escáner Web",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
<style>
    .stApp { background-color: #0F172A; color: #F8FAFC; }
    [data-testid="stMetricValue"] { color: #38BDF8 !important; font-weight: bold !important; }
    [data-testid="stMetricLabel"] { color: #CBD5E1 !important; font-weight: bold !important; }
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
        background-color: #064E3B; color: #34D399;
        padding: 4px 10px; border-radius: 6px;
        font-weight: bold; font-size: 13px;
    }
    .badge-down {
        background-color: #7F1D1D; color: #F87171;
        padding: 4px 10px; border-radius: 6px;
        font-weight: bold; font-size: 13px;
    }
    .senal-card {
        background-color: #1E293B;
        padding: 12px 16px;
        border-radius: 10px;
        margin-bottom: 8px;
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

MA_FAST = 1
MA_SLOW = 34
SIGNAL_PERIOD = 5

for clave, valor in [
    ("historial", []),
    ("ultima_vela_alertada", None),
    ("pendiente_eval", None),
    ("ganadas", 0),
    ("perdidas", 0)
]:
    if clave not in st.session_state:
        st.session_state[clave] = valor

def reproducir_sonido_web(tipo="COMPRA", nivel=1):
    freqs = [1000, 1300] if tipo == "COMPRA" else [650, 450]
    if nivel >= 2:
        freqs.append(1600 if tipo == "COMPRA" else 320)
    if nivel == 3:
        freqs.append(1950 if tipo == "COMPRA" else 220)
    js_freqs = str(freqs)
    components.html(f"""
    <script>
    try {{
        const ctx = new (window.AudioContext || window.webkitAudioContext)();
        const freqs = {js_freqs};
        freqs.forEach((f, i) => {{
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.value = f;
            gain.gain.setValueAtTime(0.25, ctx.currentTime + i * 0.16);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + i * 0.16 + 0.15);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start(ctx.currentTime + i * 0.16);
            osc.stop(ctx.currentTime + i * 0.16 + 0.15);
        }});
    }} catch (e) {{}}
    </script>
    """, height=0, width=0)

def calcular_wma(series, period):
    w = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda p: np.dot(p, w) / w.sum(), raw=True)

def detectar_fractales(df):
    h, l, n = df["High"].values, df["Low"].values, len(df)
    fh, fl = np.nan, np.nan
    for i in range(n - 3, 2, -1):
        if h[i+2] <= h[i] and h[i+1] <= h[i] and h[i-1] <= h[i] and h[i-2] <= h[i]:
            fh = h[i]
            break
    for i in range(n - 3, 2, -1):
        if l[i+2] >= l[i] and l[i+1] >= l[i] and l[i-1] >= l[i] and l[i-2] >= l[i]:
            fl = l[i]
            break
    return fh, fl

def evaluar_nivel_senal(df, tipo, fh, fl, c1, c2, tol):
    h, l = df["High"].values, df["Low"].values
    precio_cierre = float(df["Close"].iloc[-2])
    min_reciente, max_reciente = min(l[-2], l[-3]), max(h[-2], h[-3])
    if tipo == "COMPRA":
        if (abs(precio_cierre - c1) <= tol) or ((not np.isnan(fh)) and abs(precio_cierre - fh) <= tol):
            return 1, True
        giro = (l[-2] <= l[-3] and l[-2] <= l[-4]) or (l[-3] <= l[-4] and l[-3] <= l[-5])
        toque = (not np.isnan(fl)) and (abs(precio_cierre - fl) <= tol)
        ok = giro or toque
        ideal = ok and (abs(min_reciente - c2) <= tol or abs(precio_cierre - c2) <= tol)
        return (3 if ideal else (2 if ok else 1)), False
    else:
        if (abs(precio_cierre - c2) <= tol) or ((not np.isnan(fl)) and abs(precio_cierre - fl) <= tol):
            return 1, True
        giro = (h[-2] >= h[-3] and h[-2] >= h[-4]) or (h[-3] >= h[-4] and h[-3] >= h[-5])
        toque = (not np.isnan(fh)) and (abs(precio_cierre - fh) <= tol)
        ok = giro or toque
        ideal = ok and (abs(max_reciente - c1) <= tol or abs(precio_cierre - c1) <= tol)
        return (3 if ideal else (2 if ok else 1)), False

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
        "MACD": voto_macd, "SuperTrend": voto_st, "Cruce EMA": voto_ema,
        "Ichimoku": voto_ichi, "Parabolic SAR": voto_psar, "ADX / DI": voto_adx
    }
st.title("⚡ SCRIPT VIP • Radar Automático & Escáner Web")

c1_top, c2_top, c3_top, c4_top = st.columns([2, 1, 1.6, 1.6])
with c1_top:
    par = st.selectbox("Par:", list(PARES_MAP.keys()), index=0)
with c2_top:
    tf = st.selectbox("Vela:", ["1m", "5m"], index=0)
with c3_top:
    st.write("")
    radar_activo = st.toggle("📡 Radar Automático", value=False)
with c4_top:
    st.write("")
    sonido_activo = st.toggle("🔊 Sonido Web", value=True)

col_btn1, col_btn2 = st.columns([3, 1])
with col_btn1:
    analizar_manual = st.button("⚡ ANALIZAR MERCADO AHORA (6 Indicadores)", use_container_width=True, type="primary")
with col_btn2:
    if st.button("🗑️ Limpiar Historial", use_container_width=True):
        st.session_state["historial"] = []
        st.session_state["ganadas"] = 0
        st.session_state["perdidas"] = 0
        st.session_state["pendiente_eval"] = None
        st.rerun()

if radar_activo or analizar_manual:
    ticker = PARES_MAP[par]
    mult = 2.0 if tf == "5m" else 1.0
    dec = DECIMALES_MAP.get(par, 5)
    paso_precio = 0.50 if "ORO" in par else (0.015 if "JPY" in par else (0.002 if dec == 4 else 0.00015))
    tol = paso_precio * mult
    periodo = "5d" if tf == "5m" else "1d"
    tf_caja = "1h" if tf == "5m" else "15m"
    etiqueta_caja = "H1" if tf == "5m" else "M15"

    df = yf.Ticker(ticker).history(period=periodo, interval=tf)
    df_caja = yf.Ticker(ticker).history(period="5d", interval=tf_caja)

    if df.empty or len(df) < 40:
        st.error("⚠️ Sin datos suficientes del servidor en este momento (prueba cambiar Vela a 5m).")
    else:
        precio_act = float(df["Close"].iloc[-1])
        precio_cerrado = float(df["Close"].iloc[-2])
        techo = float(df_caja["High"].iloc[-1]) if not df_caja.empty else 0.0
        piso = float(df_caja["Low"].iloc[-1]) if not df_caja.empty else 0.0

        # Evaluar resultado de señal anterior si el radar está activo
        id_vela = str(df.index[-2])
        if st.session_state["pendiente_eval"] and id_vela > st.session_state["pendiente_eval"]["id_vela"]:
            ev = st.session_state["pendiente_eval"]
            st.session_state["pendiente_eval"] = None
            if precio_cerrado == ev["precio"]:
                estado_res = "➖ EMPATE"
            elif (ev["tipo"] == "COMPRA" and precio_cerrado > ev["precio"]) or (ev["tipo"] == "VENDE" and precio_cerrado < ev["precio"]):
                st.session_state["ganadas"] += 1
                estado_res = "✅ GANADA"
            else:
                st.session_state["perdidas"] += 1
                estado_res = "❌ PERDIDA"
            if st.session_state["historial"]:
                st.session_state["historial"][0]["estado"] = estado_res

        # Lógica de detección automática de cruces del Radar
        if radar_activo:
            close = df["Close"]
            b1 = close.rolling(MA_FAST).mean() - close.rolling(MA_SLOW).mean()
            b2 = calcular_wma(b1, SIGNAL_PERIOD)

            if st.session_state["ultima_vela_alertada"] is None:
                st.session_state["ultima_vela_alertada"] = id_vela
            elif id_vela != st.session_state["ultima_vela_alertada"]:
                st.session_state["ultima_vela_alertada"] = id_vela
                fh, fl = detectar_fractales(df.iloc[:-1])
                niveles = {
                    f"Techo {etiqueta_caja}": techo, f"Piso {etiqueta_caja}": piso,
                    "Fractal High": fh, "Fractal Low": fl,
                    "HH30": float(df["High"].iloc[-32:-2].max()), "LL30": float(df["Low"].iloc[-32:-2].min())
                }
                conf = [k for k, v in niveles.items() if not np.isnan(v) and abs(precio_cerrado - v) <= tol]

                tipo_senal = None
                if (b1.iloc[-2] > b2.iloc[-2]) and (b1.iloc[-3] < b2.iloc[-3]):
                    tipo_senal = "COMPRA"
                elif (b1.iloc[-2] < b2.iloc[-2]) and (b1.iloc[-3] > b2.iloc[-3]):
                    tipo_senal = "VENDE"

                if tipo_senal:
                    nivel, contra = evaluar_nivel_senal(df, tipo_senal, fh, fl, techo, piso, tol)
                    nueva = {
                        "hora": (pd.Timestamp.now(tz="America/Argentina/Buenos_Aires")).strftime("%H:%M:%S"),
                        "par": par, "tf": tf, "tipo": tipo_senal,
                        "precio": f"{precio_cerrado:.{dec}f}",
                        "nivel": nivel, "contra": contra,
                        "conf": ", ".join(conf) if conf else "Zona abierta",
                        "estado": "⏳ Evaluando..."
                    }
                    st.session_state["historial"].insert(0, nueva)
                    st.session_state["pendiente_eval"] = {"tipo": tipo_senal, "precio": precio_cerrado, "id_vela": id_vela}
                    if sonido_activo:
                        reproducir_sonido_web(tipo_senal, nivel)

        # Panel de los 6 Indicadores
        resultados = calcular_6_indicadores(df)
        subidas = sum(1 for v in resultados.values() if v == "SUBIDA")
        bajadas = 6 - subidas

        if subidas > bajadas:
            pct = int(round((subidas / 6) * 100))
            st.success(f"### 📈 {par} ({tf}) @ {precio_act:.{dec}f} → MAYOR POSIBILIDAD DE SUBIDA ({pct}% • {subidas}/6)")
            if analizar_manual and sonido_activo and pct >= 67:
                reproducir_sonido_web("COMPRA", 2 if pct >= 83 else 1)
        elif bajadas > subidas:
            pct = int(round((bajadas / 6) * 100))
            st.error(f"### 📉 {par} ({tf}) @ {precio_act:.{dec}f} → MAYOR POSIBILIDAD DE BAJADA ({pct}% • {bajadas}/6)")
            if analizar_manual and sonido_activo and pct >= 67:
                reproducir_sonido_web("VENDE", 2 if pct >= 83 else 1)
        else:
            st.warning(f"### ⚖️ {par} ({tf}) @ {precio_act:.{dec}f} → MERCADO DIVIDIDO / EMPATE (50% • 3/6)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Precio Actual", f"{precio_act:.{dec}f}")
        m2.metric(f"Techo {etiqueta_caja}", f"{techo:.{dec}f}")
        m3.metric(f"Piso {etiqueta_caja}", f"{piso:.{dec}f}")

        st.subheader("Lectura de los 6 Indicadores")
        c_izq, c_der = st.columns(2)
        for idx, (nombre, voto) in enumerate(resultados.items()):
            clase = "badge-up" if voto == "SUBIDA" else "badge-down"
            html = f'<div class="card-ind"><span style="font-weight:bold;font-size:15px;">{nombre}</span><span class="{clase}">{voto}</span></div>'
            (c_izq if idx % 2 == 0 else c_der).markdown(html, unsafe_allow_html=True)

# Historial de Señales del Radar
evals = st.session_state["ganadas"] + st.session_state["perdidas"]
ef_txt = f"{int(round((st.session_state['ganadas']/evals)*100))}%" if evals > 0 else "--%"
st.subheader(f"📡 Historial del Radar ({len(st.session_state['historial'])} señales | Efectividad: {ef_txt} • {st.session_state['ganadas']}G / {st.session_state['perdidas']}P)")

if not st.session_state["historial"]:
    st.info("Activa el interruptor **📡 Radar Automático** arriba para vigilar cierres de vela en vivo.")
else:
    for s in st.session_state["historial"][:15]:
        borde = "#06B6D4" if s["nivel"] == 3 else ("#F59E0B" if s["nivel"] == 2 else ("#10B981" if s["tipo"] == "COMPRA" else "#EF4444"))
        etq_extra = " 💎 ZONA IDEAL" if s["nivel"] == 3 else (" 🔥 FRACTAL" if s["nivel"] == 2 else (" ⚠️ CONTRA MURO" if s["contra"] else ""))
        st.markdown(f"""
        <div class="senal-card" style="border-left: 5px solid {borde};">
            <strong>{s['hora']} • {s['tipo']} ({s['tf']}) — {s['par']} @ {s['precio']}</strong>{etq_extra}
            <span style="float:right; font-weight:bold;">{s['estado']}</span><br>
            <small style="color:#94A3B8;">Niveles: {s['conf']}</small>
        </div>
        """, unsafe_allow_html=True)

if radar_activo:
    espera = 15 if tf == "1m" else 30
    st.caption(f"🟢 Radar en vivo activo • Próxima verificación automática en {espera} segundos...")
    time.sleep(espera)
    st.rerun()

