# =============================================================================
# MESA DE COMMODITIES — Volatilidade Implícita e VaR
# Projeto: Modelagem Aplicada ao Mercado Financeiro
# Prof. João Luiz Chela — 2026
# =============================================================================
# COMO RODAR:
#   pip install -r requirements.txt
#   streamlit run mesa_commodities.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from scipy.stats import norm
from scipy.optimize import brentq
import plotly.graph_objects as go
import plotly.express as px
import time
import warnings

warnings.filterwarnings("ignore")

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================
st.set_page_config(
    page_title="Mesa de Commodities | VaR & Vol Implícita",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background-color: #0A0F1E; }
    [data-testid="stSidebar"]          { display:none; }
    [data-testid="collapsedControl"]   { display:none; }
    [data-testid="stMetric"]           { background-color: #0F1A2E; border:1px solid #1E3A4A;
                                         border-radius:8px; padding:12px; }
    div[data-testid="stMetricValue"]   { color:#F59E0B !important; font-size:1.5rem !important; }
    div[data-testid="stMetricLabel"]   { color:#64748B !important; }
    h1,h2,h3                           { color:#FEF3C7 !important; }
    p,li,label                         { color:#94A3B8; }
    .stTabs [data-baseweb="tab-list"]  { background-color:#0F1A2E; border-radius:8px; padding:4px; gap:2px; }
    .stTabs [data-baseweb="tab"]       { background-color:transparent; color:#64748B;
                                         border-radius:6px; padding:5px 12px; font-size:0.85rem; font-weight:500; }
    .stTabs [aria-selected="true"]     { background-color:#92400E !important; color:#FEF3C7 !important; font-weight:700; }
    .stTabs [data-baseweb="tab-panel"] { padding-top:1rem; }
    .stDataFrame                       { border:1px solid #1E3A4A; border-radius:8px; }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# SESSION STATE
# =============================================================================
defaults = {
    "dados":       None,   # dict {ticker: DataFrame retornos}
    "precos":      None,   # dict {ticker: último preço}
    "carteira":    None,   # DataFrame carteira
    "vol_hist":    None,   # dict {ticker: vol anual}
    "resultados_iv": None, # resultados volatilidade implícita
    "var_results": {},
    "es_results":  {},
    "params": {"confianca": 0.95, "horizonte": 1, "janela": 252, "n_sim": 10_000, "r": 0.05},
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# =============================================================================
# CONSTANTES — CARTEIRA DA MESA
# =============================================================================
CARTEIRA_PADRAO = pd.DataFrame({
    "Ativo":      ["CL=F",  "GC=F",   "ZS=F",  "NG=F",   "GLD",        "USO",       "SLV"],
    "Instrumento":["Futuro","Futuro",  "Futuro","Futuro",  "Call",       "Put",       "Call"],
    "Modelo":     ["Black76","Black76","Black76","Black76","BlackScholes","BlackScholes","BlackScholes"],
    "Direcao":    ["Comprado","Vendido","Comprado","Vendido","Comprado","Vendido","Vendido"],
    "T_dias":     [90,        180,       120,      60,       90,           120,          180],
    "Quantidade": [120,        80,        150,      100,      25_000,       40_000,       30_000],
    "Strike_pct": [1.0,        1.0,       1.0,      1.0,      1.05,         0.95,         1.05],
})

TICKERS_COMMODITIES = {
    "CL=F": "Petróleo WTI", "GC=F": "Ouro", "SI=F": "Prata",
    "NG=F": "Gás Natural",  "ZS=F": "Soja", "ZC=F": "Milho",
    "GLD":  "Ouro ETF",     "USO":  "Petróleo ETF", "SLV": "Prata ETF",
}

CORES = {
    "CL=F":"#F59E0B","GC=F":"#FBBF24","ZS=F":"#34D399",
    "NG=F":"#60A5FA","GLD":"#FCD34D","USO":"#F87171","SLV":"#A78BFA",
}

# =============================================================================
# FUNÇÕES — PRECIFICAÇÃO
# =============================================================================

def black_scholes(S, K, T, r, sigma, tipo):
    """Black-Scholes para opções sobre ETFs (ações)."""
    if T <= 0:
        return max(0.0, S-K) if tipo=="Call" else max(0.0, K-S)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if tipo == "Call":
        return S*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)


def black76(F, K, T, r, sigma, tipo):
    """Black-76 para opções sobre futuros de commodities."""
    if T <= 0:
        return max(0.0, F-K) if tipo=="Call" else max(0.0, K-F)
    d1 = (np.log(F/K) + 0.5*sigma**2*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if tipo == "Call":
        return np.exp(-r*T) * (F*norm.cdf(d1) - K*norm.cdf(d2))
    return np.exp(-r*T) * (K*norm.cdf(-d2) - F*norm.cdf(-d1))


def preco_modelo(sigma, S, K, T, r, tipo, modelo):
    """Wrapper unificado para BS ou Black-76."""
    if modelo == "BlackScholes":
        return black_scholes(S, K, T, r, sigma, tipo)
    return black76(S, K, T, r, sigma, tipo)  # S = F para futuros


def vega(S, K, T, r, sigma, modelo):
    """Vega: derivada do preço em relação a sigma."""
    if T <= 0 or sigma <= 0:
        return 1e-8
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    if modelo == "BlackScholes":
        return S * np.sqrt(T) * norm.pdf(d1)
    return np.exp(-r*T) * S * np.sqrt(T) * norm.pdf(d1)


# =============================================================================
# FUNÇÕES — VOLATILIDADE IMPLÍCITA (4 MÉTODOS NUMÉRICOS)
# =============================================================================

def iv_bissecao(preco_mkt, S, K, T, r, tipo, modelo, tol=1e-6, max_iter=500):
    """Bisseção no intervalo [0.0001, 5.0]."""
    t0 = time.perf_counter()
    a, b = 0.0001, 5.0
    fa = preco_modelo(a,S,K,T,r,tipo,modelo) - preco_mkt
    iters = 0
    for i in range(max_iter):
        iters += 1
        m = (a+b)/2
        fm = preco_modelo(m,S,K,T,r,tipo,modelo) - preco_mkt
        if abs(fm) < tol:
            break
        if fa*fm < 0:
            b = m
        else:
            a, fa = m, fm
    return m, iters, abs(fm), time.perf_counter()-t0


def iv_newton(preco_mkt, S, K, T, r, tipo, modelo, tol=1e-6, max_iter=100):
    """Newton-Raphson usando Vega como derivada."""
    t0 = time.perf_counter()
    sigma = 0.30
    iters = 0
    for i in range(max_iter):
        iters += 1
        f  = preco_modelo(sigma,S,K,T,r,tipo,modelo) - preco_mkt
        vg = vega(S,K,T,r,sigma,modelo)
        if abs(vg) < 1e-10:
            break
        sigma_new = sigma - f/vg
        if sigma_new <= 0:
            sigma_new = sigma/2
        if abs(sigma_new - sigma) < tol:
            sigma = sigma_new
            break
        sigma = sigma_new
    f_final = preco_modelo(sigma,S,K,T,r,tipo,modelo) - preco_mkt
    return sigma, iters, abs(f_final), time.perf_counter()-t0


def iv_secante(preco_mkt, S, K, T, r, tipo, modelo, tol=1e-6, max_iter=100):
    """Método da Secante."""
    t0 = time.perf_counter()
    s0, s1 = 0.20, 0.40
    f0 = preco_modelo(s0,S,K,T,r,tipo,modelo) - preco_mkt
    iters = 0
    for i in range(max_iter):
        iters += 1
        f1 = preco_modelo(s1,S,K,T,r,tipo,modelo) - preco_mkt
        if abs(f1-f0) < 1e-12:
            break
        s2 = s1 - f1*(s1-s0)/(f1-f0)
        s2 = max(0.0001, min(s2, 5.0))
        if abs(s2-s1) < tol:
            s1 = s2
            break
        s0, f0, s1 = s1, f1, s2
    f_final = preco_modelo(s1,S,K,T,r,tipo,modelo) - preco_mkt
    return s1, iters, abs(f_final), time.perf_counter()-t0


def iv_brent(preco_mkt, S, K, T, r, tipo, modelo):
    """Brent via scipy.optimize.brentq."""
    t0 = time.perf_counter()
    try:
        f = lambda sig: preco_modelo(sig,S,K,T,r,tipo,modelo) - preco_mkt
        result = brentq(f, 0.0001, 5.0, xtol=1e-6, full_output=True)
        sigma, info = result
        iters = info.iterations
        erro  = abs(f(sigma))
    except Exception:
        sigma, iters, erro = 0.30, 0, float("nan")
    return sigma, iters, erro, time.perf_counter()-t0


# =============================================================================
# FUNÇÕES — GREEKS COMPLETOS
# =============================================================================

def calcular_greeks(S, K, T, r, sigma, tipo, modelo="BlackScholes"):
    """Delta, Gamma, Vega, Theta, Rho para BS ou Black-76."""
    if T <= 0 or sigma <= 0:
        return {g:0.0 for g in ["Delta","Gamma","Vega","Theta","Rho"]}
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)

    if modelo == "BlackScholes":
        delta = norm.cdf(d1)  if tipo=="Call" else norm.cdf(d1)-1
        gamma = norm.pdf(d1) / (S*sigma*np.sqrt(T))
        vg    = S*norm.pdf(d1)*np.sqrt(T)
        if tipo == "Call":
            theta = (-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d2)) / 252
            rho   = K*T*np.exp(-r*T)*norm.cdf(d2) / 100
        else:
            theta = (-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d2)) / 252
            rho   = -K*T*np.exp(-r*T)*norm.cdf(-d2) / 100
    else:  # Black-76
        delta = np.exp(-r*T)*(norm.cdf(d1) if tipo=="Call" else norm.cdf(d1)-1)
        gamma = np.exp(-r*T)*norm.pdf(d1)/(S*sigma*np.sqrt(T))
        vg    = np.exp(-r*T)*S*norm.pdf(d1)*np.sqrt(T)
        if tipo == "Call":
            theta = np.exp(-r*T)*(-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) - r*(S*norm.cdf(d1)-K*norm.cdf(d2))) / 252
        else:
            theta = np.exp(-r*T)*(-(S*norm.pdf(d1)*sigma)/(2*np.sqrt(T)) + r*(K*norm.cdf(-d2)-S*norm.cdf(-d1))) / 252
        rho = -T*preco_modelo(sigma,S,K,T,r,tipo,modelo) / 100

    return {"Delta":round(delta,5),"Gamma":round(gamma,6),
            "Vega":round(vg/100,5),"Theta":round(theta,5),"Rho":round(rho,5)}


# =============================================================================
# FUNÇÕES — VaR
# =============================================================================

def calcular_var_hist(ret_carteira, V, confianca, horizonte):
    alpha = 1.0 - confianca
    var   = -np.percentile(ret_carteira, alpha*100) * V * np.sqrt(horizonte)
    return max(0.0, var)


def calcular_var_param(ret_carteira, V, confianca, horizonte):
    z     = norm.ppf(confianca)
    sigma = np.std(ret_carteira, ddof=1)
    return max(0.0, z * sigma * V * np.sqrt(horizonte))


def calcular_var_mc(ret_carteira, V, confianca, horizonte, n_sim):
    mu    = np.mean(ret_carteira)
    sigma = np.std(ret_carteira, ddof=1)
    np.random.seed(42)
    Z      = np.random.standard_normal(n_sim)
    ratio  = np.exp((mu - 0.5*sigma**2)*horizonte + sigma*np.sqrt(horizonte)*Z)
    perdas = (1.0 - ratio) * V
    alpha  = 1.0 - confianca
    return max(0.0, np.percentile(perdas, (1-alpha)*100)), perdas


def calcular_es(perdas_ordenadas, V, confianca):
    """Expected Shortfall = média das perdas além do VaR."""
    alpha     = 1.0 - confianca
    threshold = np.percentile(perdas_ordenadas, (1-alpha)*100)
    tail      = perdas_ordenadas[perdas_ordenadas >= threshold]
    return float(np.mean(tail)) if len(tail) > 0 else 0.0


def backtesting_kupiec(ret_carteira, V, confianca, janela=250):
    """Backtesting com janela móvel e teste de Kupiec."""
    resultados = []
    for i in range(janela, len(ret_carteira)):
        janela_ret = ret_carteira[i-janela:i]
        var_d      = calcular_var_hist(janela_ret, V, confianca, 1)
        pl_real    = ret_carteira[i] * V
        resultados.append({"data": i, "VaR": -var_d, "PL": pl_real,
                            "violacao": pl_real < -var_d})
    df = pd.DataFrame(resultados)
    N = df["violacao"].sum()
    T = len(df)
    p = 1.0 - confianca
    if N == 0 or N == T:
        LR = 0.0
    else:
        LR = -2*np.log(((1-p)**(T-N) * p**N) /
                       ((1-N/T)**(T-N) * (N/T)**N))
    return df, N, T, LR


# =============================================================================
# FUNÇÃO — BAIXAR DADOS
# =============================================================================

def baixar_dados(tickers, janela=252):
    dados, precos, vols = {}, {}, {}
    for t in tickers:
        try:
            df = yf.download(t, period=f"{int(janela*1.6)}d", progress=False, auto_adjust=True)
            if df.empty:
                continue
            close = df["Close"].squeeze()
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:,0]
            ret = np.log(close / close.shift(1)).dropna()
            if len(ret) < 30:
                continue
            dados[t]  = ret.tail(janela)
            precos[t] = float(close.iloc[-1])
            vols[t]   = float(ret.std(ddof=1) * np.sqrt(252))
        except Exception:
            pass
    return dados, precos, vols


# =============================================================================
# HEADER
# =============================================================================
p = st.session_state["params"]
carregado = "✅" if st.session_state["dados"] else "❌"

col_t, col_s = st.columns([3,2])
col_t.markdown("## 🛢️ Mesa de Commodities — Volatilidade Implícita & VaR")
col_s.markdown(
    f"<div style='text-align:right;color:#64748B;font-size:0.8rem;padding-top:16px'>"
    f"r={p['r']*100:.1f}% | Confiança={p['confianca']*100:.0f}% | "
    f"Horizonte={p['horizonte']}d | Dados: <b style='color:#F59E0B'>{carregado}</b></div>",
    unsafe_allow_html=True,
)
st.divider()

(tab_dash, tab_dados, tab_prec, tab_iv, tab_metodos,
 tab_smile, tab_greeks, tab_var, tab_es,
 tab_bt, tab_stress) = st.tabs([
    "🏠 Dashboard",
    "📊 Dados",
    "💰 Precificação",
    "🔍 Vol Implícita",
    "🔢 Métodos Numéricos",
    "📈 Smile de Vol",
    "🇬 Greeks",
    "📉 VaR",
    "⚡ Exp. Shortfall",
    "🔄 Backtesting",
    "💥 Stress Test",
])

# =============================================================================
# ABA 1 — DASHBOARD
# =============================================================================
with tab_dash:
    st.title("🏠 Dashboard Principal")
    st.markdown("""
    **Mesa de Commodities — Banco Alpha Trading**

    Ferramenta quantitativa para monitoramento diário de risco de opções e futuros
    sobre commodities: petróleo, ouro, soja e gás natural.
    """)

    col1, col2, col3 = st.columns(3)
    col1.info("**🔍 Volatilidade Implícita**\nCálculo por 4 métodos numéricos: Bisseção, Newton-Raphson, Secante e Brent.")
    col2.info("**💰 Black-Scholes & Black-76**\nPrecificação de opções sobre ETFs (BS) e sobre futuros (Black-76).")
    col3.info("**📉 VaR & Expected Shortfall**\nHistórico, Paramétrico, Monte Carlo + Full Valuation + Backtesting Kupiec.")

    st.divider()
    st.subheader("Carteira da Mesa")
    st.dataframe(CARTEIRA_PADRAO, use_container_width=True, hide_index=True)

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Tickers da Mesa")
        for t, nome in TICKERS_COMMODITIES.items():
            st.markdown(f"- `{t}` — {nome}")
    with col2:
        st.subheader("Cenários de Stress Pré-Configurados")
        stress_info = [
            "Petróleo cai 25% (Recessão global)",
            "Ouro sobe 15% (Fuga para segurança)",
            "Gás Natural +40% (Choque de oferta)",
            "Soja cai 20% (Safra recorde)",
            "Volatilidade +50% (Crise de mercado)",
            "Correlação = 0,85 (Contágio sistêmico)",
        ]
        for sc in stress_info:
            st.markdown(f"- {sc}")


# =============================================================================
# ABA 2 — DADOS
# =============================================================================
with tab_dados:
    st.title("📊 Captura e Tratamento de Dados")

    tickers_sel = st.multiselect(
        "Selecione os ativos:",
        options=list(TICKERS_COMMODITIES.keys()),
        default=["CL=F","GC=F","ZS=F","NG=F","GLD","USO","SLV"],
        format_func=lambda x: f"{x} — {TICKERS_COMMODITIES.get(x,x)}",
    )
    janela = st.slider("Janela histórica (dias úteis):", 60, 504, p["janela"], step=21)

    if st.button("📥 Baixar dados do Yahoo Finance", type="primary"):
        with st.spinner("Baixando dados..."):
            dados, precos, vols = baixar_dados(tickers_sel, janela)
        st.session_state["dados"]    = dados
        st.session_state["precos"]   = precos
        st.session_state["vol_hist"] = vols
        st.session_state["params"]["janela"] = janela
        st.session_state["carteira"] = CARTEIRA_PADRAO.copy()
        st.success(f"✅ {len(dados)} ativos carregados!")

    if st.session_state["dados"]:
        dados  = st.session_state["dados"]
        precos = st.session_state["precos"]
        vols   = st.session_state["vol_hist"]

        # KPIs
        cols = st.columns(min(len(precos), 4))
        for i, (t, pr) in enumerate(precos.items()):
            cols[i % 4].metric(f"{t}", f"${pr:.2f}", f"Vol: {vols.get(t,0)*100:.1f}%")

        st.divider()
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Volatilidade Histórica Anualizada")
            df_vol = pd.DataFrame({"Ativo": list(vols.keys()),
                                   "Vol Anual (%)": [v*100 for v in vols.values()]})
            fig = go.Figure(go.Bar(
                x=df_vol["Ativo"], y=df_vol["Vol Anual (%)"],
                marker_color=[CORES.get(t,"#F59E0B") for t in df_vol["Ativo"]],
                text=[f"{v:.1f}%" for v in df_vol["Vol Anual (%)"]],
                textposition="outside",
            ))
            fig.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                              font_color="#FEF3C7", height=350,
                              yaxis=dict(gridcolor="#1E3A4A"),
                              xaxis=dict(gridcolor="#1E3A4A"))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Evolução dos Retornos")
            ativo_sel = st.selectbox("Ativo:", list(dados.keys()), key="dados_ativo")
            ret = dados[ativo_sel]
            fig2 = go.Figure(go.Scatter(
                x=ret.index, y=ret.values*100,
                mode="lines", line=dict(color="#F59E0B", width=1),
                fill="tozeroy", fillcolor="rgba(245,158,11,0.07)",
            ))
            fig2.add_hline(y=0, line_color="#475569", line_width=1)
            fig2.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                               font_color="#FEF3C7", height=350,
                               xaxis_title="Data", yaxis_title="Retorno (%)",
                               yaxis=dict(gridcolor="#1E3A4A"),
                               xaxis=dict(gridcolor="#1E3A4A"))
            st.plotly_chart(fig2, use_container_width=True)

        st.divider()
        st.subheader("Matriz de Correlação")
        df_ret = pd.DataFrame({t: r for t, r in dados.items()}).dropna()
        if not df_ret.empty:
            corr = df_ret.corr()
            fig3 = px.imshow(corr.round(3), color_continuous_scale="RdYlGn",
                             text_auto=True, aspect="auto",
                             color_continuous_midpoint=0)
            fig3.update_layout(paper_bgcolor="#0A0F1E", font_color="#FEF3C7", height=400)
            st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Matriz de Covariância")
        if not df_ret.empty:
            cov = df_ret.cov()
            st.dataframe(cov.style.format("{:.8f}"), use_container_width=True)


# =============================================================================
# ABA 3 — PRECIFICAÇÃO
# =============================================================================
with tab_prec:
    st.title("💰 Precificação de Opções")
    st.markdown("**Black-Scholes** para ETFs · **Black-76** para futuros de commodities")

    r_prec = st.session_state["params"]["r"]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        modelo_sel = st.selectbox("Modelo:", ["BlackScholes","Black76"])
        tipo_sel   = st.selectbox("Tipo:", ["Call","Put"])
    with col2:
        S_val  = st.number_input("S / F (Preço ou Futuro)", min_value=0.01, value=100.0, step=0.5)
        K_val  = st.number_input("Strike (K)", min_value=0.01, value=100.0, step=0.5)
    with col3:
        T_val   = st.number_input("Vencimento (dias)", min_value=1, value=90, step=1)
        sig_val = st.number_input("Volatilidade (%)", min_value=0.1, value=25.0, step=0.5)
    with col4:
        r_val = st.number_input("Taxa livre de risco (%)", min_value=0.0, value=r_prec*100, step=0.1)

    if st.button("📊 Calcular preço", type="primary"):
        T   = T_val / 252
        sig = sig_val / 100
        r   = r_val / 100
        if modelo_sel == "BlackScholes":
            preco = black_scholes(S_val, K_val, T, r, sig, tipo_sel)
        else:
            preco = black76(S_val, K_val, T, r, sig, tipo_sel)

        col1, col2, col3 = st.columns(3)
        col1.metric("Preço da Opção", f"${preco:.4f}")
        g = calcular_greeks(S_val, K_val, T, r, sig, tipo_sel, modelo_sel)
        col2.metric("Delta", f"{g['Delta']:.4f}")
        col3.metric("Vega (por 1%)", f"{g['Vega']:.4f}")

        st.divider()
        st.subheader("Perfil de Payoff e Preço por Spot")
        spots   = np.linspace(S_val*0.6, S_val*1.4, 200)
        T_ano   = T_val / 252
        precos_opt = []
        payoffs    = []
        for sp in spots:
            if modelo_sel == "BlackScholes":
                precos_opt.append(black_scholes(sp, K_val, T_ano, r, sig, tipo_sel))
            else:
                precos_opt.append(black76(sp, K_val, T_ano, r, sig, tipo_sel))
            payoffs.append(max(0, sp-K_val) if tipo_sel=="Call" else max(0, K_val-sp))

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=spots, y=precos_opt, mode="lines",
                                 line=dict(color="#F59E0B", width=2), name="Preço BS/B76"))
        fig.add_trace(go.Scatter(x=spots, y=payoffs, mode="lines",
                                 line=dict(color="#94A3B8", width=1, dash="dash"), name="Payoff"))
        fig.add_vline(x=K_val, line_dash="dot", line_color="#EF4444",
                      annotation_text=f"Strike={K_val}")
        fig.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                          font_color="#FEF3C7", height=380,
                          xaxis_title="Spot", yaxis_title="Valor",
                          legend=dict(bgcolor="#0F1A2E"),
                          yaxis=dict(gridcolor="#1E3A4A"),
                          xaxis=dict(gridcolor="#1E3A4A"))
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# ABA 4 — VOLATILIDADE IMPLÍCITA
# =============================================================================
with tab_iv:
    st.title("🔍 Volatilidade Implícita")
    st.markdown("Inverte o modelo de precificação para encontrar σ tal que **P_modelo(σ) = P_mercado**.")

    col1, col2, col3 = st.columns(3)
    with col1:
        modelo_iv = st.selectbox("Modelo:", ["BlackScholes","Black76"], key="iv_mod")
        tipo_iv   = st.selectbox("Tipo:", ["Call","Put"], key="iv_tipo")
    with col2:
        S_iv = st.number_input("S / F", min_value=0.01, value=100.0, key="iv_S")
        K_iv = st.number_input("Strike", min_value=0.01, value=100.0, key="iv_K")
    with col3:
        T_iv    = st.number_input("Vencimento (dias)", min_value=1, value=90, key="iv_T")
        Pm_iv   = st.number_input("Preço de Mercado ($)", min_value=0.001, value=5.0, step=0.1, key="iv_Pm")
        r_iv    = st.number_input("Taxa (%)", min_value=0.0, value=5.0, step=0.1, key="iv_r") / 100

    if st.button("🔍 Calcular Volatilidade Implícita pelos 4 métodos", type="primary"):
        T = T_iv / 252
        resultados = {}
        try:
            resultados["Bisseção"]       = iv_bissecao(Pm_iv, S_iv, K_iv, T, r_iv, tipo_iv, modelo_iv)
        except Exception as e:
            resultados["Bisseção"]       = (0, 0, float("nan"), 0)
        try:
            resultados["Newton-Raphson"] = iv_newton(Pm_iv, S_iv, K_iv, T, r_iv, tipo_iv, modelo_iv)
        except Exception:
            resultados["Newton-Raphson"] = (0, 0, float("nan"), 0)
        try:
            resultados["Secante"]        = iv_secante(Pm_iv, S_iv, K_iv, T, r_iv, tipo_iv, modelo_iv)
        except Exception:
            resultados["Secante"]        = (0, 0, float("nan"), 0)
        try:
            resultados["Brent"]          = iv_brent(Pm_iv, S_iv, K_iv, T, r_iv, tipo_iv, modelo_iv)
        except Exception:
            resultados["Brent"]          = (0, 0, float("nan"), 0)

        st.session_state["resultados_iv"] = resultados

        rows = [{"Método": m, "Vol Implícita": f"{v[0]*100:.4f}%",
                 "Iterações": v[1], "Erro Final": f"{v[2]:.2e}",
                 "Tempo (ms)": f"{v[3]*1000:.3f}"}
                for m, v in resultados.items()]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Gráfico comparativo
        vols_iv = {m: v[0]*100 for m, v in resultados.items() if v[0] > 0}
        fig = go.Figure(go.Bar(
            x=list(vols_iv.keys()), y=list(vols_iv.values()),
            marker_color=["#F59E0B","#60A5FA","#34D399","#A78BFA"],
            text=[f"{v:.4f}%" for v in vols_iv.values()], textposition="outside",
        ))
        fig.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                          font_color="#FEF3C7", height=320,
                          yaxis_title="Vol Implícita (%)",
                          yaxis=dict(gridcolor="#1E3A4A"),
                          xaxis=dict(gridcolor="#1E3A4A"))
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# ABA 5 — COMPARAÇÃO MÉTODOS NUMÉRICOS
# =============================================================================
with tab_metodos:
    st.title("🔢 Comparação dos Métodos Numéricos")

    st.markdown("""
    | Método | Convergência | Hipótese | Derivada? |
    |---|---|---|---|
    | **Bisseção** | Garantida (se raiz existe no intervalo) | f contínua em [a,b] e f(a)·f(b)<0 | Não |
    | **Newton-Raphson** | Quadrática (muito rápida) | f diferenciável, boa estimativa inicial | Sim (Vega) |
    | **Secante** | Superlinear (~1.618) | f contínua, dois pontos iniciais distintos | Não |
    | **Brent** | Garante convergência + velocidade | Combina bisseção, secante e interpolação | Não |
    """)

    st.divider()
    st.subheader("Convergência — Bisseção vs Newton-Raphson")

    col1, col2 = st.columns(2)
    with col1:
        S_c, K_c, T_c = 100.0, 100.0, 90/252
        Pm_c, r_c = 8.0, 0.05
        iters_bt = []
        a_bt, b_bt = 0.0001, 5.0
        sigma = (a_bt+b_bt)/2
        for i in range(50):
            fm = black_scholes(sigma, K_c, T_c, r_c, sigma, "Call") - Pm_c
            try:
                fm_real = black_scholes(sigma, K_c, T_c, r_c, sigma, "Call") - Pm_c
            except:
                fm_real = 0
            iters_bt.append(abs(black_scholes((a_bt+b_bt)/2, K_c, T_c, r_c, (a_bt+b_bt)/2, "Call") - Pm_c))
            mid = (a_bt+b_bt)/2
            fa = black_scholes(a_bt, K_c, T_c, r_c, a_bt, "Call") - Pm_c
            fm2 = black_scholes(mid, K_c, T_c, r_c, mid, "Call") - Pm_c
            if fa*fm2 < 0: b_bt = mid
            else: a_bt = mid

        fig_conv = go.Figure()
        fig_conv.add_trace(go.Scatter(y=iters_bt, mode="lines",
                                      line=dict(color="#F59E0B"), name="Bisseção |f(σ)|"))
        fig_conv.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                               font_color="#FEF3C7", height=320,
                               xaxis_title="Iteração", yaxis_title="|Erro|",
                               yaxis=dict(gridcolor="#1E3A4A", type="log"),
                               xaxis=dict(gridcolor="#1E3A4A"))
        st.plotly_chart(fig_conv, use_container_width=True)

    with col2:
        st.subheader("Quando Newton-Raphson falha")
        st.markdown("""
        **Newton-Raphson pode falhar quando:**
        - Vega ≈ 0: opções muito fora do dinheiro (deep OTM) ou com vencimento muito curto
        - Estimativa inicial longe da raiz: pode divergir ou oscilar
        - Opções de baixo preço: f(σ) quase zero → divisão por Vega instável
        - Volatilidade muito alta: d₁ e d₂ muito grandes → N(d) ≈ 1 ou 0

        **Por isso Brent é recomendado em produção:**
        combina a garantia da bisseção com a velocidade da interpolação.
        """)


# =============================================================================
# ABA 6 — SMILE DE VOLATILIDADE
# =============================================================================
with tab_smile:
    st.title("📈 Smile de Volatilidade")

    if not st.session_state["dados"]:
        st.info("⬅️ Baixe os dados primeiro na aba **📊 Dados**.")
    else:
        precos = st.session_state["precos"]
        vols   = st.session_state["vol_hist"]
        ativo_smile = st.selectbox("Ativo:", list(precos.keys()), key="smile_ativo")

        S0     = precos[ativo_smile]
        sig0   = vols.get(ativo_smile, 0.30)
        r_smile = st.session_state["params"]["r"]
        T_smile = st.slider("Vencimento (dias):", 30, 360, 90, key="smile_T") / 252
        tipo_smile = st.radio("Tipo:", ["Call","Put"], horizontal=True, key="smile_tipo")
        modelo_smile = "BlackScholes" if ativo_smile in ["GLD","USO","SLV"] else "Black76"

        # Gera preços simulados com smile (vol sorriso)
        moneyness = np.array([0.80,0.85,0.90,0.95,1.00,1.05,1.10,1.15,1.20])
        strikes   = S0 * moneyness
        # Vol smile: U-shape com mínimo no ATM
        vol_smile_arr = sig0 * (1 + 0.15*(moneyness-1)**2 - 0.05*(moneyness-1))

        smile_data = []
        for K_s, vol_s, mn in zip(strikes, vol_smile_arr, moneyness):
            if modelo_smile == "BlackScholes":
                preco_s = black_scholes(S0, K_s, T_smile, r_smile, sig0, tipo_smile)
            else:
                preco_s = black76(S0, K_s, T_smile, r_smile, sig0, tipo_smile)
            if preco_s < 0.001:
                preco_s = 0.001
            try:
                iv_s, _, _, _ = iv_brent(preco_s, S0, K_s, T_smile, r_smile, tipo_smile, modelo_smile)
            except:
                iv_s = vol_s
            smile_data.append({"Strike": round(K_s,2), "Moneyness": mn,
                                "Preço": round(preco_s,4), "Vol Implícita (%)": round(iv_s*100,2)})

        df_smile = pd.DataFrame(smile_data)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Smile de Volatilidade")
            fig_smile = go.Figure()
            fig_smile.add_trace(go.Scatter(
                x=df_smile["Strike"], y=df_smile["Vol Implícita (%)"],
                mode="lines+markers", line=dict(color="#F59E0B", width=2),
                marker=dict(size=8, color="#F59E0B"), name="Vol Implícita",
            ))
            fig_smile.add_hline(y=sig0*100, line_dash="dash", line_color="#94A3B8",
                                annotation_text="Vol Histórica")
            fig_smile.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                                    font_color="#FEF3C7", height=380,
                                    xaxis_title="Strike", yaxis_title="Vol Implícita (%)",
                                    yaxis=dict(gridcolor="#1E3A4A"),
                                    xaxis=dict(gridcolor="#1E3A4A"))
            st.plotly_chart(fig_smile, use_container_width=True)

        with col2:
            st.subheader("Superfície de Volatilidade")
            vencimentos = [30, 60, 90, 120, 180]
            Z_surf = []
            for tv in vencimentos:
                linha = []
                for mn in moneyness:
                    v_surf = sig0 * (1 + 0.15*(mn-1)**2 - 0.05*(mn-1)) * (1 + 0.02*np.sqrt(tv/30))
                    linha.append(v_surf*100)
                Z_surf.append(linha)
            fig_surf = go.Figure(go.Surface(
                z=Z_surf, x=moneyness, y=vencimentos,
                colorscale="YlOrRd", opacity=0.85,
            ))
            fig_surf.update_layout(
                scene=dict(
                    xaxis_title="Moneyness", yaxis_title="Venc. (dias)",
                    zaxis_title="Vol (%)",
                    xaxis=dict(backgroundcolor="#0A0F1E"),
                    yaxis=dict(backgroundcolor="#0A0F1E"),
                    zaxis=dict(backgroundcolor="#0A0F1E"),
                ),
                paper_bgcolor="#0A0F1E", font_color="#FEF3C7", height=380,
            )
            st.plotly_chart(fig_surf, use_container_width=True)

        st.dataframe(df_smile, use_container_width=True, hide_index=True)


# =============================================================================
# ABA 7 — GREEKS
# =============================================================================
with tab_greeks:
    st.title("🇬 Greeks da Carteira")

    if not st.session_state["dados"]:
        st.info("⬅️ Baixe os dados primeiro na aba **📊 Dados**.")
    else:
        precos = st.session_state["precos"]
        vols   = st.session_state["vol_hist"]
        r_g    = st.session_state["params"]["r"]
        cart   = CARTEIRA_PADRAO.copy()

        rows_g = []
        total_delta, total_vega, total_gamma, total_theta = 0,0,0,0

        for _, row in cart.iterrows():
            ativo = row["Ativo"]
            if ativo not in precos:
                continue
            S   = precos[ativo]
            sig = vols.get(ativo, 0.25)
            T   = row["T_dias"] / 252
            K   = S * row["Strike_pct"]
            tipo_op = row["Instrumento"] if row["Instrumento"] in ["Call","Put"] else "Call"
            modelo_op = row["Modelo"]
            qtd = row["Quantidade"]
            sinal = 1 if row["Direcao"] == "Comprado" else -1

            if tipo_op in ["Call","Put"]:
                g = calcular_greeks(S, K, T, r_g, sig, tipo_op, modelo_op)
                rows_g.append({
                    "Ativo": ativo, "Tipo": tipo_op, "Direção": row["Direcao"],
                    "Delta": round(g["Delta"]*qtd*sinal,2),
                    "Gamma": round(g["Gamma"]*qtd*sinal,4),
                    "Vega":  round(g["Vega"]*qtd*sinal,2),
                    "Theta": round(g["Theta"]*qtd*sinal,2),
                    "Rho":   round(g["Rho"]*qtd*sinal,4),
                })
                total_delta += g["Delta"]*qtd*sinal
                total_vega  += g["Vega"]*qtd*sinal
                total_gamma += g["Gamma"]*qtd*sinal
                total_theta += g["Theta"]*qtd*sinal

        if rows_g:
            col1,col2,col3,col4 = st.columns(4)
            col1.metric("Delta Total", f"{total_delta:,.0f}")
            col2.metric("Vega Total",  f"{total_vega:,.0f}")
            col3.metric("Gamma Total", f"{total_gamma:.4f}")
            col4.metric("Theta Total", f"{total_theta:,.0f}")

            if total_vega > 0:
                st.success("✅ Carteira **COMPRADA** em volatilidade (Vega positivo) — ganha com aumento de vol.")
            else:
                st.error("🔴 Carteira **VENDIDA** em volatilidade (Vega negativo) — perde com aumento de vol.")

            st.divider()
            df_g = pd.DataFrame(rows_g)
            st.dataframe(df_g, use_container_width=True, hide_index=True)

            # Gráfico Vega por ativo
            fig_vega = go.Figure(go.Bar(
                x=df_g["Ativo"], y=df_g["Vega"],
                marker_color=["#22C55E" if v>0 else "#EF4444" for v in df_g["Vega"]],
                text=[f"{v:.0f}" for v in df_g["Vega"]], textposition="outside",
            ))
            fig_vega.add_hline(y=0, line_color="#475569")
            fig_vega.update_layout(title="Vega por Posição", paper_bgcolor="#0A0F1E",
                                   plot_bgcolor="#0A0F1E", font_color="#FEF3C7", height=320,
                                   yaxis=dict(gridcolor="#1E3A4A"),
                                   xaxis=dict(gridcolor="#1E3A4A"))
            st.plotly_chart(fig_vega, use_container_width=True)


# =============================================================================
# ABA 8 — VaR
# =============================================================================
with tab_var:
    st.title("📉 Value at Risk")

    if not st.session_state["dados"]:
        st.info("⬅️ Baixe os dados primeiro na aba **📊 Dados**.")
    else:
        dados  = st.session_state["dados"]
        precos = st.session_state["precos"]
        vols   = st.session_state["vol_hist"]
        r_var  = st.session_state["params"]["r"]

        col1, col2, col3 = st.columns(3)
        with col1:
            conf_var = st.select_slider("Nível de Confiança:", [0.90,0.95,0.99,0.995],
                                        value=0.95, format_func=lambda x:f"{x*100:.1f}%")
        with col2:
            hor_var = st.radio("Horizonte:", [1,5,10], horizontal=True,
                               format_func=lambda x:f"{x}d")
        with col3:
            nsim_var = st.select_slider("Simulações MC:", [1000,5000,10000,50000],
                                        value=10000, format_func=lambda x:f"{x:,}")

        # Constrói retorno da carteira igualmente ponderada (ativos disponíveis)
        tickers_disp = [t for t in precos.keys() if t in dados]
        if not tickers_disp:
            st.warning("Nenhum ativo com dados disponíveis.")
        else:
            df_ret = pd.DataFrame({t: dados[t] for t in tickers_disp}).dropna()
            V_total = sum(precos[t] for t in tickers_disp)
            pesos = np.array([precos[t]/V_total for t in tickers_disp])
            ret_cart = df_ret.values @ pesos

            if st.button("📉 Calcular VaR", type="primary"):
                var_h = calcular_var_hist(ret_cart, V_total, conf_var, hor_var)
                var_p = calcular_var_param(ret_cart, V_total, conf_var, hor_var)
                var_mc, perdas_mc = calcular_var_mc(ret_cart, V_total, conf_var, hor_var, nsim_var)

                st.session_state["var_results"] = {
                    "Histórico": var_h, "Paramétrico": var_p, "Monte Carlo": var_mc
                }
                st.session_state["_perdas_mc"] = perdas_mc
                st.session_state["_ret_cart"]  = ret_cart
                st.session_state["_V_var"]     = V_total

            if st.session_state["var_results"]:
                vr = st.session_state["var_results"]
                V_total_s = st.session_state.get("_V_var", V_total)
                col1,col2,col3,col4 = st.columns(4)
                col1.metric("💼 Carteira",       f"${V_total_s:,.0f}")
                col2.metric("📜 VaR Histórico",  f"${vr.get('Histórico',0):,.0f}")
                col3.metric("📐 VaR Paramétrico",f"${vr.get('Paramétrico',0):,.0f}")
                col4.metric("🎲 VaR Monte Carlo",f"${vr.get('Monte Carlo',0):,.0f}")

                st.divider()
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Distribuição de Retornos")
                    rc = st.session_state.get("_ret_cart", ret_cart)
                    alpha_v = 1 - conf_var
                    var_pct = np.percentile(rc, alpha_v*100)
                    fig_h = go.Figure()
                    fig_h.add_trace(go.Histogram(x=rc*100, nbinsx=60,
                                                  marker_color="#F59E0B", opacity=0.7))
                    fig_h.add_vline(x=var_pct*100, line_dash="dash", line_color="#EF4444",
                                    annotation_text=f"VaR {conf_var*100:.0f}%")
                    fig_h.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                                        font_color="#FEF3C7", height=350,
                                        xaxis_title="Retorno (%)", yaxis_title="Freq.",
                                        yaxis=dict(gridcolor="#1E3A4A"),
                                        xaxis=dict(gridcolor="#1E3A4A"))
                    st.plotly_chart(fig_h, use_container_width=True)

                with col2:
                    st.subheader("Perdas Simuladas (Monte Carlo)")
                    pm = st.session_state.get("_perdas_mc")
                    if pm is not None:
                        fig_mc = go.Figure()
                        fig_mc.add_trace(go.Histogram(x=pm, nbinsx=80,
                                                       marker_color="#A78BFA", opacity=0.75))
                        var_mc_v = vr.get("Monte Carlo",0)
                        fig_mc.add_vline(x=var_mc_v, line_dash="dash", line_color="#EF4444",
                                         annotation_text=f"VaR MC")
                        fig_mc.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                                             font_color="#FEF3C7", height=350,
                                             xaxis_title="Perda ($)", yaxis_title="Freq.",
                                             yaxis=dict(gridcolor="#1E3A4A"),
                                             xaxis=dict(gridcolor="#1E3A4A"))
                        st.plotly_chart(fig_mc, use_container_width=True)

                # VaR por múltiplos níveis
                st.divider()
                st.subheader("VaR por Nível de Confiança")
                niveis = [0.90, 0.95, 0.99, 0.995]
                rc2 = st.session_state.get("_ret_cart", ret_cart)
                V2  = st.session_state.get("_V_var", V_total)
                rows_var = [{"Confiança": f"{nc*100:.1f}%",
                             "VaR Histórico":   f"${calcular_var_hist(rc2,V2,nc,hor_var):,.0f}",
                             "VaR Paramétrico": f"${calcular_var_param(rc2,V2,nc,hor_var):,.0f}"}
                            for nc in niveis]
                st.dataframe(pd.DataFrame(rows_var), use_container_width=True, hide_index=True)


# =============================================================================
# ABA 9 — EXPECTED SHORTFALL
# =============================================================================
with tab_es:
    st.title("⚡ Expected Shortfall (CVaR)")
    st.markdown("""
    O **Expected Shortfall** (ES) responde: *dado que a perda excedeu o VaR, qual é a perda esperada?*

    $$ES_\\alpha = E[L \\mid L > VaR_\\alpha]$$

    É uma medida **sub-aditiva** (ao contrário do VaR) e captura melhor o risco de cauda.
    """)

    if not st.session_state["var_results"]:
        st.info("⬅️ Execute o **📉 VaR** primeiro.")
    else:
        pm_es = st.session_state.get("_perdas_mc")
        rc_es = st.session_state.get("_ret_cart")
        V_es  = st.session_state.get("_V_var", 1.0)
        vr_es = st.session_state["var_results"]

        if pm_es is not None and rc_es is not None:
            rows_es = []
            for nc in [0.90, 0.95, 0.99, 0.995]:
                var_v  = calcular_var_hist(rc_es, V_es, nc, 1)
                perdas_hist = -rc_es * V_es
                es_v   = calcular_es(perdas_hist, V_es, nc)
                rows_es.append({
                    "Confiança": f"{nc*100:.1f}%",
                    "VaR Histórico":    f"${var_v:,.0f}",
                    "Expected Shortfall": f"${es_v:,.0f}",
                    "ES / VaR":         f"{es_v/var_v:.2f}x" if var_v>0 else "—",
                })
            st.dataframe(pd.DataFrame(rows_es), use_container_width=True, hide_index=True)

            st.divider()
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Distribuição de Perdas com ES e VaR")
                perdas_ord = np.sort(-rc_es * V_es)
                alpha_es = 0.05
                var95 = np.percentile(perdas_ord, 95)
                fig_es = go.Figure()
                fig_es.add_trace(go.Histogram(x=perdas_ord, nbinsx=60,
                                               marker_color="#F59E0B", opacity=0.6, name="Perdas"))
                fig_es.add_vline(x=var95, line_dash="dash", line_color="#EF4444",
                                 annotation_text="VaR 95%")
                tail = perdas_ord[perdas_ord >= var95]
                es95 = float(np.mean(tail)) if len(tail)>0 else var95
                fig_es.add_vline(x=es95, line_dash="dot", line_color="#A78BFA",
                                 annotation_text="ES 95%")
                fig_es.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                                     font_color="#FEF3C7", height=350,
                                     xaxis_title="Perda ($)", yaxis_title="Freq.",
                                     yaxis=dict(gridcolor="#1E3A4A"),
                                     xaxis=dict(gridcolor="#1E3A4A"))
                st.plotly_chart(fig_es, use_container_width=True)

            with col2:
                st.subheader("Por que ES é melhor que VaR?")
                st.markdown("""
                **VaR** diz: "Com 95% de confiança, não perderei mais que $X."

                **ES** diz: "Quando a perda ultrapassar o VaR, perderei em média $Y."

                **Vantagens do ES:**
                - Captura a severidade das perdas extremas
                - É sub-aditivo (diversificação sempre reduz o risco)
                - Exigido pelo regulador em Basileia IV
                - Mais sensível ao formato da cauda da distribuição

                **Limitação:** Mais difícil de realizar backtesting estatístico.
                """)


# =============================================================================
# ABA 10 — BACKTESTING
# =============================================================================
with tab_bt:
    st.title("🔄 Backtesting do VaR — Teste de Kupiec")
    st.markdown("""
    Compara o VaR estimado com o P&L realizado.
    Uma **violação** ocorre quando a perda real supera o VaR previsto.
    """)

    if not st.session_state["dados"]:
        st.info("⬅️ Baixe os dados na aba **📊 Dados**.")
    else:
        dados_bt = st.session_state["dados"]
        precos_bt = st.session_state["precos"]
        tickers_bt = [t for t in precos_bt if t in dados_bt]

        if tickers_bt:
            df_ret_bt = pd.DataFrame({t:dados_bt[t] for t in tickers_bt}).dropna()
            V_bt = sum(precos_bt[t] for t in tickers_bt)
            pesos_bt = np.array([precos_bt[t]/V_bt for t in tickers_bt])
            rc_bt = df_ret_bt.values @ pesos_bt
            conf_bt = st.select_slider("Confiança:", [0.90,0.95,0.99],
                                       value=0.95, format_func=lambda x:f"{x*100:.0f}%",
                                       key="bt_conf")

            if st.button("🔄 Executar Backtesting", type="primary"):
                df_bt, N, T_bt, LR = backtesting_kupiec(rc_bt, V_bt, conf_bt)

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Observações (T)", T_bt)
                col2.metric("Violações (N)", N)
                col3.metric("Taxa de Violação", f"{N/T_bt*100:.2f}%")
                col4.metric("LR Kupiec", f"{LR:.4f}")

                p_esperado = 1 - conf_bt
                chi2_critico = 3.841  # chi²(1) a 5%

                if LR < chi2_critico:
                    st.success(f"✅ Modelo aprovado no teste de Kupiec (LR={LR:.4f} < {chi2_critico}). "
                               f"Taxa de violação ({N/T_bt*100:.1f}%) consistente com {p_esperado*100:.0f}% esperado.")
                else:
                    st.error(f"🔴 Modelo reprovado no teste de Kupiec (LR={LR:.4f} > {chi2_critico}). "
                             f"Taxa de violação elevada — VaR subestima o risco.")

                st.divider()
                st.subheader("VaR vs P&L Realizado")
                fig_bt = go.Figure()
                fig_bt.add_trace(go.Scatter(
                    x=df_bt.index, y=df_bt["VaR"],
                    mode="lines", line=dict(color="#F59E0B", width=1), name="VaR (negativo)",
                ))
                fig_bt.add_trace(go.Scatter(
                    x=df_bt.index, y=df_bt["PL"],
                    mode="lines", line=dict(color="#94A3B8", width=1), name="P&L Real",
                ))
                violacoes = df_bt[df_bt["violacao"]]
                fig_bt.add_trace(go.Scatter(
                    x=violacoes.index, y=violacoes["PL"],
                    mode="markers", marker=dict(color="#EF4444", size=8, symbol="x"),
                    name=f"Violações ({N})",
                ))
                fig_bt.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                                     font_color="#FEF3C7", height=380,
                                     xaxis_title="Dias", yaxis_title="$",
                                     legend=dict(bgcolor="#0F1A2E"),
                                     yaxis=dict(gridcolor="#1E3A4A"),
                                     xaxis=dict(gridcolor="#1E3A4A"))
                st.plotly_chart(fig_bt, use_container_width=True)

                st.subheader("Fórmula do Teste de Kupiec")
                st.latex(r"LR_{uc} = -2\ln\left[\frac{(1-p)^{T-N} p^N}{\left(1-\frac{N}{T}\right)^{T-N}\left(\frac{N}{T}\right)^N}\right]")
                st.markdown(f"p esperado = {p_esperado:.2f} | N = {N} | T = {T_bt} | LR = {LR:.4f} | χ²(1) crítico = {chi2_critico}")


# =============================================================================
# ABA 11 — STRESS TESTING
# =============================================================================
with tab_stress:
    st.title("💥 Stress Testing")
    st.markdown("Aplica choques extremos na carteira e calcula o impacto financeiro por ativo e instrumento.")

    if not st.session_state["dados"]:
        st.info("⬅️ Baixe os dados na aba **📊 Dados**.")
    else:
        precos_st = st.session_state["precos"]
        vols_st   = st.session_state["vol_hist"]
        r_st      = st.session_state["params"]["r"]

        cenarios = {
            "Petróleo -25% (Recessão)":  {"CL=F":-0.25,"USO":-0.25},
            "Ouro +15% (Fuga segurança)": {"GC=F":+0.15,"GLD":+0.15},
            "Gás Natural +40% (Choque)":  {"NG=F":+0.40},
            "Soja -20% (Safra recorde)":  {"ZS=F":-0.20},
            "Vol +50% (Crise mercado)":   {"_vol": +0.50},
            "Correlação = 0,85 (Contágio)": {"_corr": 0.85},
        }

        resultados_stress = []
        for nome_cen, choques in cenarios.items():
            pl_total = 0
            for _, row in CARTEIRA_PADRAO.iterrows():
                ativo = row["Ativo"]
                if ativo not in precos_st:
                    continue
                S    = precos_st[ativo]
                sig  = vols_st.get(ativo, 0.25)
                T    = row["T_dias"] / 252
                K    = S * row["Strike_pct"]
                qtd  = row["Quantidade"]
                tipo_op = row["Instrumento"]
                modelo_op = row["Modelo"]
                sinal = 1 if row["Direcao"] == "Comprado" else -1

                choque_ativo = choques.get(ativo, 0)
                choque_vol   = choques.get("_vol", 0)
                S_stress  = S * (1 + choque_ativo)
                sig_stress = sig * (1 + choque_vol)

                if tipo_op in ["Call","Put"]:
                    p0 = preco_modelo(sig,     S,        K, T, r_st, tipo_op, modelo_op)
                    p1 = preco_modelo(sig_stress, S_stress, K, T, r_st, tipo_op, modelo_op)
                    pl = (p1 - p0) * qtd * sinal
                else:
                    # Futuro
                    pl = (S_stress - S) * qtd * sinal * 100  # multiplicador simplificado

                pl_total += pl

            V_total_st = sum(precos_st.get(t,0)*CARTEIRA_PADRAO.loc[
                CARTEIRA_PADRAO["Ativo"]==t,"Quantidade"].values[0]
                for t in precos_st if t in CARTEIRA_PADRAO["Ativo"].values)
            resultados_stress.append({
                "Cenário": nome_cen,
                "P&L ($)": round(pl_total, 0),
                "% Carteira": round(pl_total/V_total_st*100, 2) if V_total_st else 0,
            })

        df_stress = pd.DataFrame(resultados_stress)

        col1, col2 = st.columns([1,2])
        with col1:
            def cor_stress(v):
                if isinstance(v,(int,float)):
                    return "color:#22C55E" if v>0 else "color:#EF4444"
                return ""
            st.dataframe(df_stress.style.map(cor_stress, subset=["P&L ($)","% Carteira"])
                         .format({"P&L ($)":"${:,.0f}","% Carteira":"{:.2f}%"}),
                         use_container_width=True)

        with col2:
            cores_s = ["#22C55E" if v>0 else "#EF4444" for v in df_stress["P&L ($)"]]
            fig_st = go.Figure(go.Bar(
                x=df_stress["Cenário"], y=df_stress["P&L ($)"],
                marker_color=cores_s,
                text=[f"${v:,.0f}" for v in df_stress["P&L ($)"]],
                textposition="outside",
            ))
            fig_st.add_hline(y=0, line_color="#475569")
            fig_st.update_layout(paper_bgcolor="#0A0F1E", plot_bgcolor="#0A0F1E",
                                  font_color="#FEF3C7", height=380,
                                  yaxis_title="P&L ($)",
                                  yaxis=dict(gridcolor="#1E3A4A"),
                                  xaxis=dict(gridcolor="#1E3A4A", tickangle=-20))
            st.plotly_chart(fig_st, use_container_width=True)

        pior = df_stress.loc[df_stress["P&L ($)"].idxmin()]
        st.error(f"💥 Pior cenário: **{pior['Cenário']}** com P&L de **${pior['P&L ($)']:,.0f}** ({pior['% Carteira']:.2f}% da carteira)")
