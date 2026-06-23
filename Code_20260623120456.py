# -*- coding: utf-8 -*-
"""
沪A股每日涨停预测小程序 — Streamlit 网页版
运行: streamlit run limit_up_app.py

数据说明:
  - 默认使用内置模拟数据(确保可用)
  - 可切换至 akshare 真实数据模式(需网络畅通)
  - 真实模式获取失败时自动降级为模拟数据
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib
matplotlib.rcParams['font.family'] = 'WenQuanYi Micro Hei'
matplotlib.rcParams['axes.unicode_minus'] = False
import plotly.graph_objects as go
import plotly.express as px

import streamlit as st

# ============================================================
# 模拟数据 (真实数据不可用时降级使用)
# ============================================================

def get_mock_data():
    """生成模拟的沪A涨停数据，结构与 akshare 返回一致"""
    np.random.seed(42)
    n = 35

    names_pool = [
        '华远控股','津投城开','华安证券','拱东医疗','海欣股份',
        '宏柏新材','亚泰集团','宝光股份','上工申贝','合富中国',
        '张江高科','浦东金桥','外高桥','陆家嘴','城投控股',
        '中芯国际','华虹公司','澜起科技','寒武纪','海光信息',
        '贵州茅台','中国平安','招商银行','工商银行','中国石油',
        '中国石化','中国移动','宁德时代','比亚迪','隆基绿能',
        '药明康德','恒瑞医药','片仔癀','云南白药','白云山'
    ]
    codes_pool = [f'600{str(i).zfill(3)}' for i in range(100, 900)]
    sectors = ['房地产','证券','医疗器械','医药','新材料','综合','电气设备',
               '工业机械','医疗流通','园区开发','半导体','金融','白酒','银行',
               '能源','通信','新能源','CXO','中药']

    data = []
    for i in range(n):
        code = codes_pool[i]
        name = names_pool[i]
        sector = np.random.choice(sectors)
        price = round(np.random.uniform(1.5, 80), 2)
        change = round(np.random.uniform(9.8, 10.1), 2)
        boards = np.random.choice([1, 2, 3, 4, 5], p=[0.4, 0.3, 0.15, 0.1, 0.05])
        turnover = round(np.random.uniform(0.5, 25), 2)
        mkt_cap = round(np.random.uniform(5, 500), 1)
        seal_money = round(np.random.uniform(100, 50000), 0)
        seal_time = np.random.choice(['0930','0931','0935','0940','0945','0950','1000','1030','1100','1300','1330','1400'])
        炸板 = np.random.choice([0, 1, 2], p=[0.7, 0.2, 0.1])

        data.append({
            '代码': code, '名称': name, '所属行业': sector,
            '最新价': price, '涨跌幅': change, '连板数': boards,
            '换手率': turnover, '流通市值': mkt_cap, '封板资金': seal_money,
            '首次封板时间': seal_time, '炸板次数': 炸板
        })

    return pd.DataFrame(data)


def get_real_data():
    """尝试从 akshare 获取真实涨停数据"""
    try:
        import akshare as ak
        for i in range(0, 8):
            d = (datetime.now() - timedelta(days=i)).strftime('%Y%m%d')
            try:
                df = ak.stock_zt_pool_em(date=d)
                if not df.empty:
                    return d, df
            except:
                continue
        return None, pd.DataFrame()
    except ImportError:
        return None, pd.DataFrame()


# ============================================================
# 预测模型
# ============================================================

def predict_limit_up(df):
    """多因子涨停概率预测模型"""
    if df.empty:
        return df

    df = df.copy()
    df = df[df['代码'].str.startswith('60')]
    if df.empty:
        return df

    df['连板数']   = pd.to_numeric(df.get('连板数', 1), errors='coerce').fillna(1)
    df['换手率']   = pd.to_numeric(df.get('换手率', 0), errors='coerce').fillna(0)
    df['流通市值']  = pd.to_numeric(df.get('流通市值', 0), errors='coerce').fillna(0)
    df['最新价']   = pd.to_numeric(df.get('最新价', 0), errors='coerce').fillna(0)
    df['涨跌幅']   = pd.to_numeric(df.get('涨跌幅', 0), errors='coerce').fillna(0)
    df['封板资金']  = pd.to_numeric(df.get('封板资金', 0), errors='coerce').fillna(0)
    df['首次封板时间'] = df.get('首次封板时间', '')
    df['炸板次数']  = pd.to_numeric(df.get('炸板次数', 0), errors='coerce').fillna(0)

    def norm(s):
        s = pd.to_numeric(s, errors='coerce')
        mn, mx = s.min(), s.max()
        if mx - mn < 1e-9:
            return pd.Series(0.5, index=s.index)
        return (s - mn) / (mx - mn)

    def time_score(t):
        try:
            t = str(t).zfill(4)
            h = int(t[:2]) if len(t) >= 2 else 9
            m = int(t[2:4]) if len(t) >= 4 else 30
            total_min = (h - 9) * 60 + (m - 30)
            return max(0, 1 - total_min / 390)
        except:
            return 0.5

    df['s_连板']    = norm(df['连板数'])
    df['s_低价']    = 1 - norm(df['最新价'])
    df['s_换手']    = norm(np.clip(df['换手率'], 0, 35))
    df['s_小市值']  = 1 - norm(np.clip(df['流通市值'], 0, 500))
    df['s_封板早']  = df['首次封板时间'].apply(time_score)
    df['s_未炸板']  = 1 - norm(df['炸板次数'])

    df['s_封板强度'] = (
        norm(df['封板资金']) * 0.4 +
        df['s_未炸板'] * 0.3 +
        df['s_封板早'] * 0.3
    )

    df['涨停概率'] = (
        df['s_连板']    * 0.22 +
        df['s_封板强度'] * 0.25 +
        df['s_换手']    * 0.18 +
        df['s_低价']    * 0.15 +
        df['s_小市值']  * 0.20
    ) * 100

    df = df.sort_values('涨停概率', ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = '排名'

    def risk(p):
        if p >= 85: return '🔴 极高'
        if p >= 70: return '🟠 高'
        if p >= 55: return '🟡 中'
        return '🟢 低'
    df['风险等级'] = df['涨停概率'].apply(risk)

    return df


# ============================================================
# 可视化
# ============================================================

def make_charts(df_top):
    figs = []

    # 1. 涨停概率柱状图
    fig1 = go.Figure()
    colors = ['#FF4444' if p >= 85 else '#FF8C00' if p >= 70 else '#FFD700' for p in df_top['涨停概率']]
    fig1.add_trace(go.Bar(
        x=df_top['涨停概率'], y=df_top['名称'],
        orientation='h', marker_color=colors,
        text=[f'{p:.1f}%' for p in df_top['涨停概率']],
        textposition='outside',
        hovertemplate='%{y}<br>涨停概率: %{x:.1f}%<extra></extra>'
    ))
    fig1.update_layout(
        title=dict(text='📊 明日涨停概率 TOP10', font=dict(size=20, color='#FFD700')),
        xaxis_title='涨停概率 (%)', yaxis_autorange='reversed',
        height=520, margin=dict(l=100, r=80, t=70, b=40),
        plot_bgcolor='#0e1117', paper_bgcolor='#0e1117', font_color='white',
        xaxis=dict(gridcolor='#333'), yaxis=dict(gridcolor='#333')
    )
    figs.append(fig1)

    # 2. 多因子雷达图 TOP5
    if len(df_top) >= 5:
        categories = ['连板因子', '封板强度', '换手率', '低价优势', '小市值']
        fig2 = go.Figure()
        palette = ['#FF4444','#FF8C00','#FFD700','#00FF88','#00AAFF']
        for i in range(5):
            row = df_top.iloc[i]
            vals = [row['s_连板']*100, row['s_封板强度']*100,
                    row['s_换手']*100, row['s_低价']*100, row['s_小市值']*100]
            vals += vals[:1]
            fig2.add_trace(go.Scatterpolar(
                r=vals, theta=categories + [categories[0]],
                fill='toself', name=row['名称'],
                line=dict(width=2, color=palette[i])
            ))
        fig2.update_layout(
            title=dict(text='🎯 TOP5 多因子雷达图', font=dict(size=20, color='#00FF88')),
            polar=dict(bgcolor='#0e1117', radialaxis=dict(visible=True, range=[0,100], gridcolor='#333')),
            height=520, margin=dict(l=60, r=60, t=70, b=40),
            plot_bgcolor='#0e1117', paper_bgcolor='#0e1117', font_color='white',
            legend=dict(orientation='h', y=-0.1)
        )
        figs.append(fig2)

    # 3. 价格 vs 涨停概率 散点图
    fig3 = px.scatter(
        df_top, x='最新价', y='涨停概率', size='连板数', color='换手率',
        hover_name='名称', hover_data={'代码': True, '封板资金': ':,.0f'},
        color_continuous_scale='RdYlGn',
        title='💰 价格 vs 涨停概率 (气泡大小=连板数)'
    )
    fig3.update_layout(
        title=dict(font=dict(size=20, color='#FF8C00')),
        height=480, margin=dict(l=60, r=60, t=70, b=40),
        plot_bgcolor='#0e1117', paper_bgcolor='#0e1117', font_color='white',
        xaxis=dict(gridcolor='#333'), yaxis=dict(gridcolor='#333')
    )
    figs.append(fig3)

    # 4. 因子贡献分布饼图
    factor_means = {
        '连板因子': df_top['s_连板'].mean() * 22,
        '封板强度': df_top['s_封板强度'].mean() * 25,
        '换手率': df_top['s_换手'].mean() * 18,
        '低价优势': df_top['s_低价'].mean() * 15,
        '小市值': df_top['s_小市值'].mean() * 20,
    }
    fig4 = go.Figure(data=[go.Pie(
        labels=list(factor_means.keys()), values=list(factor_means.values()),
        hole=0.4, textinfo='label+percent',
        marker=dict(colors=['#FF4444','#FF8C00','#FFD700','#00FF88','#00AAFF'])
    )])
    fig4.update_layout(
        title=dict(text='🧩 TOP10 平均因子贡献', font=dict(size=20, color='#FFD700')),
        height=480, margin=dict(l=60, r=60, t=70, b=40),
        plot_bgcolor='#0e1117', paper_bgcolor='#0e1117', font_color='white'
    )
    figs.append(fig4)

    return figs


# ============================================================
# Streamlit 页面
# ============================================================

st.set_page_config(
    page_title='沪A股涨停预测',
    page_icon='🚀',
    layout='wide',
    initial_sidebar_state='collapsed'
)

# CSS
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;700&display=swap');

.stApp { background-color: #0a0e1a; }

h1 { color: #FFD700; text-align: center; font-size: 2.2rem;
      text-shadow: 0 0 20px rgba(255,215,0,0.3); margin-bottom: 0; }
h2 { color: #00FF88; border-left: 4px solid #00FF88; padding-left: 12px; margin-top: 25px; }
h3 { color: #FF8C00; }

div[data-testid="stMetricValue"] { font-size: 28px !important; color: #FFD700 !important; }
div[data-testid="stMetricLabel"] { font-size: 13px !important; color: #aaa !important; }

.stDataFrame { font-size: 13px; }
.stDataFrame thead th { background-color: #1a1a2e !important; color: #FFD700 !important; }
.stDataFrame tbody td { color: #fff !important; }

div[data-testid="stExpander"] { border: 1px solid #333 !important; border-radius: 8px !important; }

.warning-box {
    background: linear-gradient(135deg, rgba(255,68,68,0.15), rgba(255,136,0,0.1));
    border: 1px solid #ff4444; border-radius: 10px; padding: 15px; margin: 15px 0;
}
.info-box {
    background: linear-gradient(135deg, rgba(0,255,136,0.1), rgba(0,170,255,0.1));
    border: 1px solid #00FF88; border-radius: 10px; padding: 20px; margin: 15px 0;
}
.mode-badge {
    display: inline-block; padding: 4px 12px; border-radius: 12px; font-size: 12px; margin-left: 10px;
}
.real-mode { background: #00FF8822; border: 1px solid #00FF88; color: #00FF88; }
.mock-mode { background: #FFD70022; border: 1px solid #FFD700; color: #FFD700; }

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #FF4444, #FF8C00) !important;
    color: white !important; font-size: 16px !important; font-weight: bold !important;
    border: none !important; border-radius: 10px !important; padding: 12px !important;
    box-shadow: 0 4px 15px rgba(255,68,68,0.4) !important;
    transition: all 0.3s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(255,68,68,0.6) !important;
}

[data-testid="stDownloadButton"] > button {
    background: linear-gradient(135deg, #00AAFF, #0088CC) !important;
    color: white !important; border-radius: 8px !important;
}
</style>
""", unsafe_allow_html=True)

# ── 标题 ──
st.markdown('<h1>🚀 沪A股每日涨停预测系统</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#888;margin-top:5px;">基于多因子量化模型 · 实时A股数据 · 仅供参考学习</p>', unsafe_allow_html=True)

# ── 数据模式选择 ──
col_mode1, col_mode2, col_mode3 = st.columns([2, 2, 3])
with col_mode1:
    data_mode = st.radio('数据模式', ['🟢 真实数据 (akshare)', '🟡 模拟演示数据'], horizontal=True)
with col_mode3:
    st.markdown('<br>', unsafe_allow_html=True)
    run_btn = st.button('🔄 获取数据并预测', type='primary', use_container_width=True)

if run_btn:
    st.session_state['run'] = True
    st.session_state['mode'] = data_mode

if st.session_state.get('run', False):
    mode = st.session_state.get('mode', '🟡 模拟演示数据')

    # 获取数据
    if '真实' in mode:
        with st.spinner('正在从东方财富获取真实涨停数据...'):
            trade_date, raw_df = get_real_data()
        if raw_df.empty:
            st.warning('⚠️ 真实数据获取失败(接口可能受限)，已自动切换为模拟数据。')
            raw_df = get_mock_data()
            trade_date = datetime.now().strftime('%Y%m%d')
            is_real = False
        else:
            is_real = True
    else:
        with st.spinner('正在生成模拟数据...'):
            raw_df = get_mock_data()
            trade_date = datetime.now().strftime('%Y%m%d')
            is_real = False

    # 预测
    result_df = predict_limit_up(raw_df)

    if result_df.empty:
        st.error('未获取到有效数据。')
        st.stop()

    # 数据来源标签
    if is_real:
        st.success(f'✅ 真实数据获取成功！交易日: {trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:8]}')
    else:
        st.info(f'📊 模拟演示数据 (交易日: {trade_date[:4]}-{trade_date[4:6]}-{trade_date[6:8]}) — 修改数据模式可切换真实/模拟')

    # ── 核心指标 ──
    st.markdown('## 📊 今日涨停概览')
    c1, c2, c3, c4, c5 = st.columns(5)
    total = len(result_df)
    avg_prob = result_df['涨停概率'].mean()
    high_risk = len(result_df[result_df['涨停概率'] >= 85])
    avg_price = result_df['最新价'].mean()
    max_prob = result_df['涨停概率'].max()

    c1.metric('涨停总数', f'{total} 只')
    c2.metric('平均涨停概率', f'{avg_prob:.1f}%')
    c3.metric('极高概率(≥85%)', f'{high_risk} 只', delta=f'{high_risk/total*100:.0f}%')
    c4.metric('平均价格', f'¥{avg_price:.2f}')
    c5.metric('最高概率', f'{max_prob:.1f}%')

    # ── 详细数据表 ──
    st.markdown('## 📋 涨停预测明细 (TOP30)')

    display_cols_map = {
        '代码': '代码', '名称': '名称', '最新价': '最新价',
        '涨跌幅': '涨跌幅', '连板数': '连板数', '换手率': '换手率',
        '流通市值': '流通市值(亿)', '封板资金': '封板资金(万)',
        '炸板次数': '炸板次数', '涨停概率': '涨停概率', '风险等级': '风险等级'
    }
    dft_show = result_df[list(display_cols_map.keys())].head(30).copy()
    dft_show.columns = list(display_cols_map.values())

    dft_show['最新价'] = dft_show['最新价'].apply(lambda x: f'¥{x:.2f}')
    dft_show['涨跌幅'] = dft_show['涨跌幅'].apply(lambda x: f'{x:+.2f}%')
    dft_show['换手率'] = dft_show['换手率'].apply(lambda x: f'{x:.2f}%')
    dft_show['流通市值(亿)'] = dft_show['流通市值(亿)'].apply(lambda x: f'{x:.1f}')
    dft_show['封板资金(万)'] = dft_show['封板资金(万)'].apply(lambda x: f'{x:,.0f}')
    dft_show['涨停概率'] = dft_show['涨停概率'].apply(lambda x: f'{x:.1f}%')

    # 高亮行
    def highlight_row(row):
        prob = float(row['涨停概率'].replace('%',''))
        if prob >= 85: return ['background-color: rgba(255,68,68,0.15)'] * len(row)
        if prob >= 70: return ['background-color: rgba(255,140,0,0.1)'] * len(row)
        return [''] * len(row)

    st.dataframe(
        dft_show.style.apply(highlight_row, axis=1),
        use_container_width=True, height=700
    )

    # ── 可视化 ──
    st.markdown('## 📈 可视化分析')
    top10 = result_df.head(10)
    charts = make_charts(top10)

    for chart in charts:
        st.plotly_chart(chart, use_container_width=True)

    # ── 因子说明 ──
    with st.expander('🧠 模型因子说明', expanded=False):
        st.markdown("""
        | 因子 | 权重 | 说明 |
        |------|------|------|
        | **连板因子** | 22% | 今日连板数，反映个股强势延续性 |
        | **封板强度** | 25% | 封板资金量(40%) + 是否炸板(30%) + 封板时间早晚(30%) |
        | **换手率** | 18% | 适度换手代表资金活跃，过高则分歧大 |
        | **低价优势** | 15% | 低价股更易被散户和游资推动形成连板 |
        | **小市值** | 20% | 小流通市值个股更容易被资金拉升封板 |
        """)

    # ── 免责声明 ──
    st.markdown("""
    <div class="warning-box">
    <h3>⚠️ 免责声明</h3>
    <p>本程序仅供<strong>学习研究</strong>使用，不构成任何投资建议。股市有风险，投资需谨慎。
    涨停预测基于历史统计规律，不代表未来实际表现，实际走势受政策、消息、资金博弈等多重不可预测因素影响。</p>
    </div>
    """, unsafe_allow_html=True)

    # 下载
    csv_data = result_df.to_csv(encoding='utf-8-sig').encode('utf-8-sig')
    st.download_button(
        label='📥 下载完整预测数据 (CSV)',
        data=csv_data,
        file_name=f'沪A涨停预测_{trade_date}.csv',
        mime='text/csv'
    )

else:
    # 初始页面
    st.markdown("""
    <div class="info-box">
    <h3>👆 选择数据模式后点击按钮开始</h3>
    <p>系统将获取沪A股涨停数据，并通过多因子量化模型预测明日涨停概率。</p>
    <br>
    <h3>📌 功能特性</h3>
    <ul>
        <li>✅ 支持真实数据 (akshare/东方财富) 和模拟演示两种模式</li>
        <li>✅ 五因子量化评分: 连板·封板强度·换手率·低价·小市值</li>
        <li>✅ 涨停概率排名 + 五级风险等级</li>
        <li>✅ 交互式 Plotly 可视化图表 (柱状图/雷达图/散点图/饼图)</li>
        <li>✅ CSV 数据导出</li>
    </ul>
    <br>
    <h3>🔧 启动方式</h3>
    <p>终端执行: <code style="background:#333;padding:4px 8px;border-radius:4px;">streamlit run limit_up_app.py</code></p>
    </div>
    """, unsafe_allow_html=True)
