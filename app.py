import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from analyzer import get_dashboard_data

# ================= 1. 页面基础配置 =================
st.set_page_config(page_title="Multi-IMU 步态分析系统", layout="wide", menu_items={})
st.title("MULTI-IMU 步态可视化与异常片段提示系统")
st.markdown("支持多通道 IMU 单位检查与时间对齐、受试者分组异常检测、原始信号回看、特殊片段分析与多传感器收益对比")
st.markdown("---")

# ================= 2. 侧边栏 UI 复刻 =================
st.sidebar.header("?? 数据来源设置")
data_mode = st.sidebar.radio("选择数据加载方式", ["本地默认数据", "导入外部数据 (CSV)"])

# 初始化文件变量
file_trial, file_events, file_raw, file_compare = None, None, None, None

if data_mode == "导入外部数据 (CSV)":
    st.sidebar.info("方式A: 按类型直接上传 (推荐，任意文件名均可)")
    file_trial = st.sidebar.file_uploader("1. Trial 步态指标表 (CSV)", type=["csv"])
    file_events = st.sidebar.file_uploader("2. 步态事件表 Events (CSV，可选)", type=["csv"])
    file_raw = st.sidebar.file_uploader("3. 多通道原始 IMU 信号 (CSV，可选)", type=["csv"])
    file_compare = st.sidebar.file_uploader("4. 传感器组合对比表 (CSV，可选)", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.header("?? 异常检测与划分参数")
mad_slider = st.sidebar.slider("异常判断阈值 (MAD 倍数)", 1.0, 4.0, 2.5, 0.1)
split_slider = st.sidebar.slider("按受试者划分测试集比例", 0.1, 0.5, 0.2, 0.05)

# ================= 3. 获取数据 =================
if data_mode == "导入外部数据 (CSV)" and file_trial is None:
    st.warning("?? 请先在左侧上传“1. Trial 步态指标表 (CSV)”以启动分析。")
    st.stop() # 如果没有上传核心文件，直接卡住页面，不往下运行

data = get_dashboard_data(mad_threshold=mad_slider, test_split=split_slider,
                          file_trial=file_trial, file_events=file_events, 
                          file_raw=file_raw, file_compare=file_compare)

# ================= 4. 页面渲染 =================
if data["status"] == "error":
    st.error(f"? 数据加载失败：{data['message']}")
    st.info("请检查上传的文件格式，或切换为左侧的“本地默认数据”。")
else:
    # 顶部核心指标
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总样本数", len(data["trial"]))
    col2.metric("检测出异常数", data["trial"]['是否异常'].sum() if '是否异常' in data["trial"] else 0)
    col3.metric("训练集样本 (人)", len(data["trial"]) - len(data["test_subjects"]))
    col4.metric("测试集样本 (人)", len(data["test_subjects"]), help=f"抽中的受试者ID: {data['test_subjects']}")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "?? 信号回看与异常高亮", 
        "?? 步态参数与对称性", 
        "?? 特殊片段与转身分析",
        "?? 传感器组合收益对比",
        "?? 数据明细与导出"
    ])

    # ---------- Tab 1: 信号回看 ----------
    with tab1:
        st.subheader("原始信号/步时时间序列与异常高亮回看")
        target = data["target_col"]
        if target:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=data["trial"].index, y=data["trial"][target], mode='lines', name='步时序列', line=dict(color='#3b82f6')))
            if '是否异常' in data["trial"]:
                abn_mask = data["trial"]['是否异常'].values
                fig.add_trace(go.Scatter(x=data["trial"].index[abn_mask], y=data["trial"][target][abn_mask], 
                                         mode='markers', marker=dict(color='red', size=10), name='异常标记'))
            fig.update_layout(title="步时变化与异常片段提示 (基于当前MAD阈值)", xaxis_title="采样帧/Trial序号", yaxis_title=target)
            st.plotly_chart(fig, use_container_width=True)

    # ---------- Tab 2: 步态参数与对称性 ----------
    with tab2:
        st.subheader("左右协调性与特征分布")
        if '对称性指数(%)' in data["trial"].columns:
            st.write("**左右脚时间对称性指数 (SI)** (>10% 通常提示异常)")
            st.bar_chart(data["trial"][['对称性指数(%)']].dropna().head(50))
        else:
            st.info("未检测到明确的左右脚分离指标，无法计算对称性。")
        
        if target:
            fig_hist = px.histogram(data["trial"], x=target, color="是否异常", nbins=50, title="步态指标分布直方图")
            st.plotly_chart(fig_hist, use_container_width=True)

    # ---------- Tab 3: 特殊片段分析 ----------
    with tab3:
        st.subheader("转身过程与特殊片段分析")
        turn_cols = [c for c in data["trial"].columns if 'turn' in c.lower()]
        if turn_cols:
            st.write(f"**{turn_cols[0]} 变化趋势**")
            st.line_chart(data["trial"][turn_cols[0]])
        else:
            st.warning("当前数据缺乏转身(Turn)相关特征。")
            st.info("提示：进阶要求中，接入腰部L5传感器后，此处将展示躯干角速度在转身时的突变特征。")

    # ---------- Tab 4: 传感器对比 ----------
    with tab4:
        st.subheader("多传感器组合收益分析 (单脚 vs 双脚 vs 腰背)")
        if not data["compare"].empty:
            st.dataframe(data["compare"], use_container_width=True)
        else:
            st.info("暂无“传感器组合对比表”。如果上传该表，将在此处展示加入更多传感器后对异常检测准确率的提升。")

    # ---------- Tab 5: 数据明细 ----------
    with tab5:
        st.dataframe(data["trial"], use_container_width=True)
        csv = data["trial"].to_csv(index=False).encode('utf-8-sig')
        st.download_button("?? 下载完整分析结果 (CSV)", csv, "gait_analysis_report.csv", "text/csv", type="primary")
