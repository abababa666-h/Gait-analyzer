import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analyzer import get_dashboard_data, _find_col

# ================= 1. 页面基础配置 =================
st.set_page_config(page_title="Multi-IMU 步态分析系统", layout="wide", menu_items={})
st.title("MULTI-IMU 步态可视化与异常片段提示系统")
st.markdown("支持多通道 IMU 单位检查与时间对齐、受试者分组异常检测、原始信号回看、特殊片段分析与多传感器收益对比")
st.markdown("---")

# ================= 2. 侧边栏：数据来源与参数 =================
st.sidebar.header("📂 数据来源设置")
data_mode = st.sidebar.radio("选择数据加载方式", ["本地默认数据", "导入外部数据 (CSV)"])

file_trial, file_events, file_raw, file_compare = None, None, None, None

if data_mode == "导入外部数据 (CSV)":
    st.sidebar.info("按类型直接上传（任意文件名均可，自动兼容 UTF-8 / GBK 编码）")
    file_trial = st.sidebar.file_uploader("1. Trial 步态指标表 (CSV)", type=["csv"])
    file_events = st.sidebar.file_uploader("2. 步态事件表 Events (CSV, 可选)", type=["csv"])
    file_raw = st.sidebar.file_uploader("3. 多通道原始 IMU 信号 (CSV, 可选)", type=["csv"])
    file_compare = st.sidebar.file_uploader("4. 传感器组合对比表 (CSV, 可选)", type=["csv"])

st.sidebar.markdown("---")
st.sidebar.header("⚙️ 异常检测与划分参数")
mad_slider = st.sidebar.slider("异常判断阈值 (MAD 倍数)", 1.0, 4.0, 2.5, 0.1)
split_slider = st.sidebar.slider("按受试者划分测试集比例", 0.1, 0.5, 0.2, 0.05)

# ================= 3. 获取数据 =================
if data_mode == "导入外部数据 (CSV)" and file_trial is None:
    st.warning("⚠️ 请先在左侧上传“1. Trial 步态指标表 (CSV)”以启动分析。")
    st.stop()

data = get_dashboard_data(
    mad_threshold=mad_slider,
    test_split=split_slider,
    file_trial=file_trial,
    file_events=file_events,
    file_raw=file_raw,
    file_compare=file_compare,
)

# ================= 4. 页面渲染 =================
if data["status"] == "error":
    st.error(f"❌ 数据加载失败：{data['message']}")
    st.info("请检查上传的文件格式，或切换为左侧的“本地默认数据”。")
    st.stop()

df_trial = data["trial"]
df_events = data["events"]
df_raw = data["raw"]
df_compare = data["compare"]
sig_q = data["signal_quality"]
target = data["target_col"]

# 顶部核心指标（已修正：人数与样本行数口径统一）
col1, col2, col3, col4 = st.columns(4)
col1.metric("总 Trial 样本数", len(df_trial))
col2.metric("检测出异常 Trial", int(df_trial["是否异常"].sum()) if "是否异常" in df_trial else 0)
col3.metric(
    "训练集受试者 (人)",
    len(data["train_subjects"]),
    help=f"包含 {data['train_count']} 条 Trial 样本",
)
col4.metric(
    "测试集受试者 (人)",
    len(data["test_subjects"]),
    help=f"包含 {data['test_count']} 条 Trial 样本 | 抽中 ID: {data['test_subjects'] if data['test_subjects'] else '受试者不足2人'}",
)

if not data["has_real_subject"]:
    st.caption("注：当前数据未包含受试者 ID 列，系统已临时归类为 `Subject_01`；加入 `subject_id` 列后即可按受试者独立分组检测与划分测试集。")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📈 信号回看与异常高亮",
    "📊 步态参数与对称性",
    "🏃 特殊片段与转身分析",
    "⚖️ 传感器组合收益对比",
    "📋 数据明细与导出",
])

# ----------- Tab 1: 信号回看与异常高亮 -----------
with tab1:
    st.subheader("1. 步时时间序列与按受试者分组的异常高亮")
    if target:
        sub_options = ["全部受试者"] + sorted(df_trial["subject_id"].astype(str).unique().tolist())
        chosen_sub = st.selectbox("按受试者筛选查看：", sub_options)
        view_df = df_trial if chosen_sub == "全部受试者" else df_trial[df_trial["subject_id"].astype(str) == chosen_sub]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=view_df.index, y=view_df[target], mode="lines+markers", name="步时序列", line=dict(color="#2563eb")))
        if "是否异常" in view_df:
            abn_mask = view_df["是否异常"].fillna(False).astype(bool).values
            fig.add_trace(
                go.Scatter(
                    x=view_df.index[abn_mask],
                    y=view_df[target].values[abn_mask],
                    mode="markers",
                    marker=dict(color="#ef4444", size=11, symbol="x"),
                    name="异常标记",
                )
            )
        fig.update_layout(
            title=f"步时变化与异常片段提示（阈值 = {mad_slider} × 受试者 MAD）",
            xaxis_title="Trial 序号",
            yaxis_title=target,
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("未在 Trial 表中找到包含 `step` 和 `time` 的列。")

    st.subheader("2. 多通道原始 IMU 信号质检与波形回看")
    if sig_q.get("available"):
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("估算采样率", f"{sig_q['sampling_rate']} Hz" if sig_q["sampling_rate"] else "未知")
        m2.metric("加速度通道数", len(sig_q["acc_cols"]))
        m3.metric("角速度通道数", len(sig_q["gyr_cols"]))
        m4.metric("缺失数据行", sig_q["missing_rows"])
        st.info(sig_q["alignment_info"])

        if not sig_q["unit_checks"].empty:
            st.dataframe(sig_q["unit_checks"], use_container_width=True, hide_index=True)

        num_cols = df_raw.select_dtypes(include=[np.number]).columns.tolist()
        t_col = sig_q["time_col"]
        ch_candidates = [c for c in num_cols if c != t_col]
        chosen_ch = st.multiselect("选择多通道 IMU 曲线（如左脚/右脚/腰背）", ch_candidates, default=ch_candidates[: min(4, len(ch_candidates))])
        if chosen_ch:
            x_vals = df_raw[t_col] if t_col else df_raw.index
            step_skip = max(1, len(df_raw) // 5000)
            fig_raw = go.Figure()
            for ch in chosen_ch:
                fig_raw.add_trace(go.Scatter(x=x_vals[::step_skip], y=df_raw[ch].iloc[::step_skip], mode="lines", name=ch))
            fig_raw.update_layout(xaxis_title=t_col or "采样点", yaxis_title="幅值", height=380)
            st.plotly_chart(fig_raw, use_container_width=True)
    else:
        st.info("未上传“多通道原始 IMU 信号 (CSV)”。上传后将在此自动展示单位检查、时间对齐状态与多通道原始波形。")

# ----------- Tab 2: 步态参数与对称性 -----------
with tab2:
    st.subheader("核心步态指标、变异性与左右协调性")
    kpi = data["gait_kpi"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("平均步频 (Cadence)", f"{kpi['cadence_mean']} steps/min" if kpi["cadence_mean"] is not None else "—")
    k2.metric("平均步时 (Step Time)", f"{kpi['step_mean']} s" if kpi["step_mean"] is not None else "—")
    k3.metric("步时变异性 (CV)", f"{kpi['step_cv']} %" if kpi["step_cv"] is not None else "—")
    k4.metric("跨步时间 (Stride Time)", f"{kpi['stride_mean']} s" if kpi["stride_mean"] is not None else "—")

    if "对称性指数(%)" in df_trial.columns:
        st.write("**左右脚时间对称性指数 (SI)**（>10% 通常提示步态不对称）")
        st.bar_chart(df_trial[["对称性指数(%)"]].dropna().head(50))
    else:
        st.info("未检测到明确的左右脚分离时间列（如 `left_step_time` / `right_step_time`），暂无法计算左右对称性。")

    if target:
        fig_hist = px.histogram(
            df_trial,
            x=target,
            color="是否异常",
            color_discrete_map={True: "#ef4444", False: "#2563eb"},
            nbins=40,
            title="步时分布直方图",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ----------- Tab 3: 特殊片段与转身分析 -----------
with tab3:
    st.subheader("1. 缺失、丢包、静止与转身片段自动检测")
    seg_df = sig_q.get("segments") if sig_q.get("available") else None
    if seg_df is not None and not seg_df.empty:
        seg_summary = seg_df.groupby("片段类型").agg(片段数量=("持续时长(s)", "count"), 总时长_秒=("持续时长(s)", "sum")).reset_index()
        seg_summary["总时长_秒"] = seg_summary["总时长_秒"].round(2)
        c_left, c_right = st.columns([1, 2])
        with c_left:
            st.dataframe(seg_summary, use_container_width=True, hide_index=True)
        with c_right:
            st.plotly_chart(px.bar(seg_summary, x="片段类型", y="片段数量", color="片段类型", title="四类特殊片段检出统计"), use_container_width=True)
        st.dataframe(seg_df, use_container_width=True, hide_index=True)
    else:
        st.info("上传原始多通道 IMU 信号后，系统将自动识别并统计**缺失、丢包、静止、转身**四类特殊片段。")

    st.subheader("2. Trial 级转身特征变化趋势")
    turn_cols = [c for c in df_trial.columns if "turn" in c.lower() or "转身" in c]
    if turn_cols:
        st.write(f"**{turn_cols[0]} 变化趋势**")
        st.line_chart(df_trial[turn_cols[0]])
    else:
        st.warning("当前 Trial 数据中未包含转身（Turn）特征列。接入腰背 IMU 或导入含 `turn_duration` / `trunk_amp` 列的数据后可在此展示转身趋势。")

# ----------- Tab 4: 传感器组合收益对比 -----------
with tab4:
    st.subheader("多传感器组合收益分析（单脚 vs 双脚 vs 双脚+腰背）")
    if not df_compare.empty:
        cfg_col = _find_col(df_compare.columns, keywords_any=["sensor", "config", "imu", "传感器", "组合"])
        num_cols = [c for c in df_compare.select_dtypes(include=[np.number]).columns if c != cfg_col]
        if cfg_col and num_cols:
            metric_choice = st.selectbox("选择对比指标：", num_cols)
            fig_cmp = px.box(df_compare, x=cfg_col, y=metric_choice, color=cfg_col, points="all", title=f"不同传感器组合的 {metric_choice} 对比")
            st.plotly_chart(fig_cmp, use_container_width=True)
        st.dataframe(df_compare, use_container_width=True, hide_index=True)
    else:
        st.info("暂无“传感器组合对比表”。在左侧上传包含传感器配置列与误差/指标列的 CSV 后，将自动绘制对比图与明细表。")

# ----------- Tab 5: 数据明细与导出 -----------
with tab5:
    st.subheader("Trial 分析明细")
    st.dataframe(df_trial, use_container_width=True)
    csv_bytes = df_trial.to_csv(index=False).encode("utf-8-sig")
    st.download_button("📥 下载完整分析结果 (CSV)", csv_bytes, "gait_analysis_report.csv", "text/csv", type="primary")

    if not df_events.empty:
        with st.expander(f"查看步态事件表 Events（共 {len(df_events)} 行）"):
            st.dataframe(df_events, use_container_width=True)
    if not data["subject"].empty:
        with st.expander(f"查看本地受试者汇总表 subject_metrics（共 {len(data['subject'])} 行）"):
            st.dataframe(data["subject"], use_container_width=True)
