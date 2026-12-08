import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from analyzer import get_dashboard_data

st.set_page_config(page_title="Multi-IMU 步态分析系统", layout="wide", menu_items={})
st.title("MULTI-IMU 步态可视化与异常片段提示系统")
st.markdown("支持多通道 IMU 单位检查与时间对齐、受试者分组异常检测、原始信号回看、特殊片段分析与多传感器收益对比")
st.markdown("---")

# ================= 侧边栏 UI =================
st.sidebar.header("数据来源设置")
data_mode = st.sidebar.radio("选择数据加载方式", ["本地默认数据", "导入外部数据 (CSV)"])

uploaded_files = None
if data_mode == "导入外部数据 (CSV)":
    uploaded_files = st.sidebar.file_uploader("批量拖入自动识别 (不限文件名)", type=["csv"], accept_multiple_files=True)
    st.sidebar.info("提示：系统会自动根据表头识别主表、Events表和Turn表。")

st.sidebar.markdown("---")
st.sidebar.header("异常检测与划分参数")
mad_slider = st.sidebar.slider("异常判断阈值 (MAD 倍数)", 1.0, 4.0, 2.5, 0.1)
split_slider = st.sidebar.slider("按受试者划分测试集比例", 0.1, 0.5, 0.2, 0.05)

# ================= 获取数据 =================
if data_mode == "导入外部数据 (CSV)" and not uploaded_files:
    st.warning("请先在左侧上传包含步态指标的 CSV 文件。")
    st.stop() 

data = get_dashboard_data(mad_threshold=mad_slider, test_split=split_slider, uploaded_files=uploaded_files)

# ================= 页面渲染 =================
if data["status"] == "error":
    st.error(f"数据加载失败：{data['message']}")
else:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("总样本数", len(data["trial"]))
    col2.metric("检测出异常数", data["trial"]['是否异常'].sum() if '是否异常' in data["trial"] else 0)
    col3.metric("训练集样本 (人)", len(data["trial"]) - len(data["test_subjects"]))
    col4.metric("测试集样本 (人)", len(data["test_subjects"]), help=f"抽中的受试者ID: {data['test_subjects']}")

    tab1, tab2, tab3, tab4 = st.tabs(["信号回看与异常高亮", "步态参数与对称性", "特殊片段与转身分析", "数据明细与导出"])

    # Tab 1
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

    # Tab 2
    with tab2:
        st.subheader("左右协调性与特征分布")
        bilateral = data.get("bilateral", None)
        if bilateral is not None and not bilateral.empty and "对称性指数(%)" in bilateral.columns:
            valid_si = bilateral["对称性指数(%)"].dropna()
            m1, m2, m3 = st.columns(3)
            m1.metric("可配对 Trial 数", f"{len(valid_si):,}")
            m2.metric("平均对称性指数", f"{valid_si.mean():.2f}%")
            m3.metric("中位对称性指数", f"{valid_si.median():.2f}%")
            st.caption("SI = 100 × |左脚跨步时间 − 右脚跨步时间| ÷ 两侧跨步时间均值。越接近 0%，两侧跨步时间越接近。该指标为描述性比较，不单独作为异常或诊断标准。")
            fig_si = px.histogram(bilateral, x="对称性指数(%)", nbins=40, title="左右脚跨步时间对称性指数分布")
            st.plotly_chart(fig_si, use_container_width=True)
            st.dataframe(bilateral, use_container_width=True, hide_index=True)
        else:
            st.info("当前没有可配对的 left/right 跨步时间记录。请确认 trial_metrics.csv 包含 subject_id、trial_id、foot、stride_time_mean_s 四列。")
        
        if target:
            fig_hist = px.histogram(data["trial"], x=target, color="是否异常", nbins=50, title="步态指标分布直方图")
            st.plotly_chart(fig_hist, use_container_width=True)

    # Tab 3
    with tab3:
        st.subheader("转身过程与特殊片段分析")
        # 优先检查独立上传的 turn 表
        if not data["turn"].empty:
            st.success("成功加载转身 (Turn) 专项数据！")
            # 找一下数据里带的时间或指标列
            turn_cols = data["turn"].columns.tolist()
            st.write(f"检测到特征列：{turn_cols}")
            
            # 尝试画图
            target_turn_col = next((c for c in turn_cols if 'time' in c.lower() or 'dur' in c.lower()), turn_cols[-1])
            st.line_chart(data["turn"][target_turn_col])
            st.dataframe(data["turn"].head(50))
        # 其次检查主表里有没有 turn 列
        elif any('turn' in c.lower() for c in data["trial"].columns):
            turn_cols = [c for c in data["trial"].columns if 'turn' in c.lower()]
            st.success("在主表中检测到转身特征！")
            st.line_chart(data["trial"][turn_cols[0]])
        else:
            st.warning("当前加载的数据缺乏转身(Turn)相关特征。")
            st.info("提示：请确保上传了包含 'turn' 字样的 CSV 文件，或切换左侧为默认数据查看系统预留接口。")

    # Tab 4
    with tab4:
        st.dataframe(data["trial"], use_container_width=True)
        csv = data["trial"].to_csv(index=False).encode('utf-8-sig')
        st.download_button("下载完整分析结果 (CSV)", csv, "gait_analysis_report.csv", "text/csv", type="primary")
