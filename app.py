import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analyzer import get_dashboard_data, infer_file_role, _read_csv_flexible, _find_col

# ================= 1. 页面基础配置 =================
st.set_page_config(
    page_title="Multi-IMU 步态分析与异常提示系统",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={},
)

st.title("MULTI-IMU 步态可视化与异常片段提示系统")
st.caption("支持多通道 IMU 单位检查与时间对齐、受试者分组异常检测、原始信号回看、特殊片段分析与多传感器收益对比")
st.markdown("---")

# ================= 2. 侧边栏：数据来源与算法参数 =================
st.sidebar.header("📂 数据来源设置")
data_mode = st.sidebar.radio(
    "选择数据加载方式",
    ["本地默认数据", "导入外部数据 (CSV)"],
    help="支持上传任意文件名的 CSV，不再强制要求文件名包含 'event' 或 'trial'。",
)

trial_file = None
events_file = None
signal_file = None
comp_file = None

if data_mode == "导入外部数据 (CSV)":
    st.sidebar.markdown("**方式 A：按类型直接上传（推荐，任意文件名均可）**")
    trial_file = st.sidebar.file_uploader("1. Trial 步态指标表 (CSV)", type=["csv"], key="up_trial")
    events_file = st.sidebar.file_uploader("2. 步态事件表 Events (CSV，可选)", type=["csv"], key="up_events")
    signal_file = st.sidebar.file_uploader("3. 多通道原始 IMU 信号 (CSV，可选)", type=["csv"], key="up_signal")
    comp_file = st.sidebar.file_uploader("4. 传感器组合对比表 (CSV，可选)", type=["csv"], key="up_comp")

    with st.sidebar.expander("方式 B：批量拖入自动识别（不限文件名）"):
        batch_files = st.file_uploader("一次选择多个 CSV 文件", type=["csv"], accept_multiple_files=True, key="up_batch")
        if batch_files:
            for f in batch_files:
                tmp_df = _read_csv_flexible(f)
                role = infer_file_role(f.name, tmp_df)
                if role == "trial" and trial_file is None:
                    trial_file = f
                elif role == "events" and events_file is None:
                    events_file = f
                elif role == "signal" and signal_file is None:
                    signal_file = f
                elif role == "comparison" and comp_file is None:
                    comp_file = f
                elif trial_file is None:
                    # 若无法从文件名/列名区分，默认兜底作为 Trial 指标表，避免直接报错拦截
                    trial_file = f
            st.success(f"已载入 {len(batch_files)} 个外部文件。")

st.sidebar.markdown("---")
st.sidebar.header("⚙️ 异常检测与划分参数")
mad_slider = st.sidebar.slider(
    "异常判断阈值 (MAD 倍数)",
    min_value=1.0,
    max_value=4.0,
    value=2.5,
    step=0.1,
    help="值越小，判定为异常的条件越严格，检出的异常片段越多。",
)
test_ratio = st.sidebar.slider(
    "按受试者划分测试集比例",
    min_value=0.1,
    max_value=0.5,
    value=0.2,
    step=0.05,
    help="按受试者（Subject）整组划分训练/测试集，防止同一受试者数据泄漏。",
)

# ================= 3. 加载与分析数据 =================
data = get_dashboard_data(
    mad_threshold=mad_slider,
    trial_source=trial_file,
    events_source=events_file,
    signal_source=signal_file,
    comparison_source=comp_file,
    use_local_default=(data_mode == "本地默认数据"),
)

if data["status"] == "error":
    st.error(f"❌ 数据加载失败：{data['message']}")
    if data_mode == "本地默认数据":
        st.info("提示：请将 `trial_metrics.csv`（及可选的 `gait_events.csv`、`raw_imu_signals.csv`）放在代码同级目录，或切换左侧为“导入外部数据 (CSV)”。")
    st.stop()

df_trial = data["trial"]
df_events = data["events"]
df_signal = data["signal"]
df_comp = data["comparison"]
subject_col = data["subject_col"]
trial_id_col = data["trial_id_col"]
gait_summary = data["gait_summary"]
signal_quality = data["signal_quality"]

# ================= 4. 受试者筛选（联动全页） =================
filtered_trial = df_trial.copy()
selected_subjects = None
if not df_trial.empty and subject_col:
    all_subjects = sorted(df_trial[subject_col].dropna().unique().tolist(), key=lambda x: str(x))
    selected_subjects = st.sidebar.multiselect(
        "筛选受试者 (Subject)",
        options=all_subjects,
        default=all_subjects,
    )
    if selected_subjects:
        filtered_trial = df_trial[df_trial[subject_col].isin(selected_subjects)].copy()

# ================= 5. 五大功能标签页（紧扣题目基础+进阶要求） =================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📡 信号质检与多通道波形",
    "📈 步态指标与左右对称性",
    "🚨 异常片段提示与信号回看",
    "🧪 受试者划分与特殊片段/评估",
    "🔬 进阶：传感器收益与转身关联",
])

# ----------------- Tab 1: 信号质检与多通道波形 -----------------
with tab1:
    st.subheader("1. 多通道 IMU 单位检查与时间对齐")
    if signal_quality.get("available"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("估算采样率", f"{signal_quality['sampling_rate']} Hz" if signal_quality["sampling_rate"] else "未知")
        c2.metric("加速度通道数", len(signal_quality["acc_cols"]))
        c3.metric("角速度通道数", len(signal_quality["gyr_cols"]))
        c4.metric("缺失数据行", signal_quality["missing_rows"])

        st.info(signal_quality["alignment_info"])
        if not signal_quality["unit_checks"].empty:
            st.dataframe(signal_quality["unit_checks"], use_container_width=True, hide_index=True)

        st.subheader("2. 多通道原始波形浏览")
        numeric_cols = df_signal.select_dtypes(include=[np.number]).columns.tolist()
        t_col = signal_quality["time_col"]
        plot_candidates = [c for c in numeric_cols if c != t_col]
        default_channels = plot_candidates[: min(4, len(plot_candidates))]
        chosen_channels = st.multiselect("选择要显示的 IMU 通道（如左脚/右脚/腰背三轴）", plot_candidates, default=default_channels)

        if chosen_channels:
            plot_df = df_signal.copy()
            x_axis = plot_df[t_col] if t_col else plot_df.index
            # 大数据量降采样以保证流畅
            step_skip = max(1, len(plot_df) // 5000)
            fig_sig = go.Figure()
            for ch in chosen_channels:
                fig_sig.add_trace(go.Scatter(x=x_axis[::step_skip], y=plot_df[ch].iloc[::step_skip], mode="lines", name=ch))
            fig_sig.update_layout(
                xaxis_title=t_col if t_col else "Sample Index",
                yaxis_title="信号幅值",
                height=420,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_sig, use_container_width=True)
    else:
        st.warning("当前未加载原始多通道 IMU 信号文件（`raw_imu_signals.csv`）。如需查看多通道波形、单位检查与时间对齐，请在左侧上传原始信号 CSV。")

    with st.expander("查看已加载的原始表格数据（Trial / Events）"):
        if not filtered_trial.empty:
            st.markdown("**Trial 指标表**")
            st.dataframe(filtered_trial.head(50), use_container_width=True)
        if not df_events.empty:
            st.markdown("**步态事件表 (Events)**")
            st.dataframe(df_events.head(50), use_container_width=True)

# ----------------- Tab 2: 步态指标与左右对称性 -----------------
with tab2:
    st.subheader("核心步态节律、变异性与左右时间对称性")
    if filtered_trial.empty:
        st.warning("当前未加载 Trial 指标数据。")
    else:
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("平均步频 (Cadence)", f"{gait_summary.get('cadence_mean')} steps/min" if gait_summary.get("cadence_mean") is not None else "—")
        k2.metric("平均步时 (Step Time)", f"{gait_summary.get('step_mean')} s" if gait_summary.get("step_mean") is not None else "—")
        k3.metric("步时变异性 (CV)", f"{gait_summary.get('step_cv')} %" if gait_summary.get("step_cv") is not None else "—")
        k4.metric("跨步时间 (Stride Time)", f"{gait_summary.get('stride_mean')} s" if gait_summary.get("stride_mean") is not None else "—")
        k5.metric("左右时间对称性 (SI)", f"{gait_summary.get('symmetry_si')} %" if gait_summary.get("symmetry_si") is not None else "待双脚数据")

        st.caption(f"对称性说明：{gait_summary.get('symmetry_note', '')}")

        step_col = gait_summary.get("step_col")
        cad_col = gait_summary.get("cad_col")
        if step_col:
            x_col = cad_col if cad_col else (subject_col if subject_col else filtered_trial.columns[0])
            st.subheader(f"{x_col} vs {step_col} 节律分布散点图")
            hover_cols = [c for c in [subject_col, trial_id_col, "偏离倍数(MAD)"] if c and c in filtered_trial.columns]
            fig_scatter = px.scatter(
                filtered_trial,
                x=x_col,
                y=step_col,
                color="是否异常",
                color_discrete_map={True: "#ef4444", False: "#2563eb"},
                hover_data=hover_cols,
                title="红色点表示偏离基线的异常节律样本",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.warning("未在 Trial 数据中找到包含 `step` 和 `time` 的列，无法绘制步时分布图。")

        if not data["subject_summary"].empty:
            st.subheader("各受试者步态指标汇总")
            st.dataframe(data["subject_summary"], use_container_width=True, hide_index=True)

# ----------------- Tab 3: 异常片段提示与信号回看 -----------------
with tab3:
    st.subheader("基于受试者分组的 Layer 2 (MAD) 异常节律提示")
    if data["grouped_by_subject"]:
        st.info(f"当前规则：按受试者（`{subject_col}`）分别计算自身步时中位数与 MAD，偏离超过 **{mad_slider} 倍 MAD** 的片段判定为异常。")
    else:
        st.warning(f"未检测到受试者 ID 列，当前退回为全局样本计算中位数与 MAD（阈值 {mad_slider} 倍）。建议在数据中加入 `subject_id` 列。")

    if not filtered_trial.empty and "是否异常" in filtered_trial.columns:
        abnormal_df = filtered_trial[filtered_trial["是否异常"] == True]
        if not abnormal_df.empty:
            st.error(f"⚠️ 当前筛选范围内检测到 **{len(abnormal_df)}** 个异常 Trial（占比 {len(abnormal_df)/len(filtered_trial)*100:.1f}%）。")
            st.dataframe(abnormal_df, use_container_width=True)
        else:
            st.success("✅ 在当前阈值下，未发现偏离基线的异常 Trial。")

        # 异常片段原始信号回看
        st.subheader("🔍 异常片段原始信号 / 事件回看")
        review_source = abnormal_df if not abnormal_df.empty else filtered_trial
        label_options = [
            f"行 #{idx} | {review_source.loc[idx, trial_id_col] if trial_id_col else 'Trial'} "
            f"(受试者: {review_source.loc[idx, subject_col] if subject_col else 'N/A'})"
            for idx in review_source.index
        ]
        chosen_label = st.selectbox("选择要回看的片段：", label_options)
        chosen_idx = review_source.index[label_options.index(chosen_label)]
        chosen_row = review_source.loc[chosen_idx]

        # 若存在原始信号，尝试按 trial_id 或 start/end 时间过滤并高亮
        if not df_signal.empty:
            sig_view = df_signal.copy()
            sig_trial_col = _find_col(sig_view.columns, keywords_any=["trial", "recording", "session"])
            start_col = _find_col(filtered_trial.columns, keywords_any=["start_time", "t_start", "begin"])
            end_col = _find_col(filtered_trial.columns, keywords_any=["end_time", "t_end", "stop"])
            t_col = signal_quality.get("time_col")

            if sig_trial_col and trial_id_col and pd.notna(chosen_row[trial_id_col]):
                matched = sig_view[sig_view[sig_trial_col] == chosen_row[trial_id_col]]
                if not matched.empty:
                    sig_view = matched
            elif start_col and end_col and t_col and pd.notna(chosen_row[start_col]) and pd.notna(chosen_row[end_col]):
                matched = sig_view[(sig_view[t_col] >= chosen_row[start_col]) & (sig_view[t_col] <= chosen_row[end_col])]
                if not matched.empty:
                    sig_view = matched

            show_cols = (signal_quality.get("acc_cols", [])[:2] + signal_quality.get("gyr_cols", [])[:2])
            if show_cols:
                x_vals = sig_view[t_col] if t_col else sig_view.index
                step_skip = max(1, len(sig_view) // 3000)
                fig_rev = go.Figure()
                for c in show_cols:
                    fig_rev.add_trace(go.Scatter(x=x_vals[::step_skip], y=sig_view[c].iloc[::step_skip], mode="lines", name=c))
                fig_rev.update_layout(title=f"片段回看波形：{chosen_label}", xaxis_title=t_col or "Sample", yaxis_title="幅值", height=360)
                st.plotly_chart(fig_rev, use_container_width=True)
        elif not df_events.empty:
            st.caption("未上传原始 IMU 信号，以下展示关联的步态事件记录：")
            ev_trial_col = _find_col(df_events.columns, keywords_any=["trial", "recording", "session"])
            if ev_trial_col and trial_id_col and pd.notna(chosen_row[trial_id_col]):
                st.dataframe(df_events[df_events[ev_trial_col] == chosen_row[trial_id_col]], use_container_width=True)
            else:
                st.dataframe(df_events.head(30), use_container_width=True)
        else:
            st.info("上传原始 IMU 信号 CSV 后，可在此处直接回看选中异常片段的多通道原始波形。")

        st.markdown("---")
        csv_data = filtered_trial.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="📥 下载完整异常分析报表 (CSV)",
            data=csv_data,
            file_name="gait_analysis_report.csv",
            mime="text/csv",
            type="primary",
        )

# ----------------- Tab 4: 受试者划分、特殊片段分析与误差评估 -----------------
with tab4:
    st.subheader("1. 按受试者划分训练/测试数据")
    if not df_trial.empty and subject_col:
        unique_subs = sorted(df_trial[subject_col].dropna().unique().tolist(), key=lambda x: str(x))
        n_test = max(1, int(round(len(unique_subs) * test_ratio))) if len(unique_subs) > 1 else 0
        test_subs = unique_subs[-n_test:] if n_test > 0 else []
        train_subs = [s for s in unique_subs if s not in test_subs]

        c1, c2, c3 = st.columns(3)
        c1.metric("受试者总数", len(unique_subs))
        c2.metric("训练集受试者数", len(train_subs))
        c3.metric("测试集受试者数", len(test_subs))
        st.write(f"**测试集受试者 ID**：`{', '.join(map(str, test_subs)) if test_subs else '受试者不足2人，暂无法划分'}`")
    else:
        st.info("当前 Trial 数据不含受试者 ID 列（如 `subject_id`），加入后可自动按受试者划分测试集。")

    st.subheader("2. 事件检测误差与分类指标评估")
    eval_metrics = data["eval_metrics"]
    if eval_metrics.get("available"):
        st.dataframe(pd.DataFrame(eval_metrics["details"]), use_container_width=True, hide_index=True)
    else:
        st.info("未检测到参考标注列（如 `ref_time` / `gt_time` 或 `gt_abnormal`）。若使用 Clinical Gait Signals 等公开数据集，请将参考标注列一并导入以自动计算 MAE / RMSE / F1。")
    st.caption("参考标注来源说明：若采用 Clinical Gait Signals (Figshare) 或 Gaitmap 生态数据，请注意部分步态事件由参考算法生成，汇报评价指标时应明确区分人工/光学动捕标注与算法生成标注。")

    st.subheader("3. 缺失、丢包、转身与静止片段分类分析")
    seg_df = signal_quality.get("segments", pd.DataFrame()) if signal_quality.get("available") else pd.DataFrame()
    if not seg_df.empty:
        summary_seg = seg_df.groupby("片段类型").agg(片段数量=("持续时长(s)", "count"), 总时长_秒=("持续时长(s)", "sum")).reset_index()
        summary_seg["总时长_秒"] = summary_seg["总时长_秒"].round(2)
        col_a, col_b = st.columns([1, 2])
        with col_a:
            st.dataframe(summary_seg, use_container_width=True, hide_index=True)
        with col_b:
            fig_seg = px.bar(summary_seg, x="片段类型", y="片段数量", color="片段类型", title="四类特殊片段检出数量")
            st.plotly_chart(fig_seg, use_container_width=True)
        st.dataframe(seg_df, use_container_width=True, hide_index=True)
    else:
        st.info("上传原始 IMU 信号（含时间列与角速度/加速度列）后，系统将自动识别并分别统计**缺失、丢包、转身、静止**四类片段。")

# ----------------- Tab 5: 进阶要求（多传感器收益对比 & 转身/躯干关联） -----------------
with tab5:
    st.subheader("1. 单脚 vs 双脚 vs 双脚+腰背 传感器组合收益对比")
    comp_df = df_comp if not df_comp.empty else pd.DataFrame()
    config_col = _find_col(comp_df.columns, keywords_any=["sensor_config", "config", "sensor_set", "传感器"]) if not comp_df.empty else None
    if comp_df.empty and not df_trial.empty:
        maybe_cfg = _find_col(df_trial.columns, keywords_any=["sensor_config", "config", "sensor_set", "传感器"])
        if maybe_cfg:
            comp_df = df_trial
            config_col = maybe_cfg

    if not comp_df.empty and config_col:
        num_metric_cols = [c for c in comp_df.select_dtypes(include=[np.number]).columns if c != config_col]
        chosen_metric = st.selectbox("选择对比指标（如误差 MAE、F1、步时 CV 等）", num_metric_cols)
        fig_comp = px.box(comp_df, x=config_col, y=chosen_metric, color=config_col, points="all", title=f"不同传感器配置下的 {chosen_metric} 对比")
        st.plotly_chart(fig_comp, use_container_width=True)
    else:
        st.info("暂未检测到传感器配置对比数据。可在侧边栏上传包含 `sensor_config`（如 `单脚` / `双脚` / `双脚+腰背`）及评价指标列的 CSV，自动生成收益对比图。")

    st.subheader("2. 转身用时、躯干运动幅度与节律变化关联分析")
    turn_dur_col = _find_col(filtered_trial.columns, keywords_any=["turn_duration", "turn_time", "转身用时"]) if not filtered_trial.empty else None
    trunk_amp_col = _find_col(filtered_trial.columns, keywords_any=["trunk_amp", "trunk_rom", "pelvis_amp", "waist_amp", "躯干幅度"]) if not filtered_trial.empty else None
    rhythm_col = _find_col(filtered_trial.columns, keywords_any=["step_time_cv", "rhythm_change", "偏离倍数(MAD)", "step_time"]) if not filtered_trial.empty else None

    if turn_dur_col and trunk_amp_col and rhythm_col:
        sub_turn = filtered_trial[[turn_dur_col, trunk_amp_col, rhythm_col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub_turn) >= 3:
            r_dur = float(sub_turn[turn_dur_col].corr(sub_turn[rhythm_col]))
            r_amp = float(sub_turn[trunk_amp_col].corr(sub_turn[rhythm_col]))
            m1, m2 = st.columns(2)
            m1.metric("转身用时 vs 节律变化 (Pearson r)", f"{r_dur:.3f}")
            m2.metric("躯干运动幅度 vs 节律变化 (Pearson r)", f"{r_amp:.3f}")

            fig_turn = px.scatter(
                sub_turn,
                x=turn_dur_col,
                y=rhythm_col,
                size=trunk_amp_col.replace("", "") if (sub_turn[trunk_amp_col] > 0).all() else None,
                color=trunk_amp_col,
                title="转身用时、躯干运动幅度与节律变化关联（颜色/大小表示躯干幅度）",
            )
            st.plotly_chart(fig_turn, use_container_width=True)
        else:
            st.warning("有效转身关联样本不足 3 条，无法计算相关性。")
    else:
        st.info(
            "未在 Trial 表中同时找到 `turn_duration`（转身用时）、`trunk_amp`（躯干运动幅度）与节律指标列。"
            "导入包含这些特征的数据后，此处将自动展示相关系数、联合散点图，并可配合 Tab 3 回看对应转身原始曲线。"
        )
