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
turn_file = None

if data_mode == "导入外部数据 (CSV)":
    st.sidebar.markdown("**方式 A：按类型直接上传（推荐，任意文件名均可）**")
    trial_file = st.sidebar.file_uploader("1. Trial 步态指标表 (CSV)", type=["csv"], key="up_trial")
    events_file = st.sidebar.file_uploader("2. 步态事件表 Events (CSV，可选)", type=["csv"], key="up_events")
    signal_file = st.sidebar.file_uploader("3. 多通道原始 IMU 信号 (CSV，可选)", type=["csv"], key="up_signal")
    comp_file = st.sidebar.file_uploader("4. 传感器组合对比表 (CSV，可选)", type=["csv"], key="up_comp")
    turn_file = st.sidebar.file_uploader("5. 转身区间与腰部特征表 (turn_metrics.csv，可选)", type=["csv"], key="up_turn")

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
    turn_source=turn_file,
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
df_turn = data.get("turn_metrics", pd.DataFrame())
bilateral_summary = data.get("bilateral_summary", pd.DataFrame())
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

        st.subheader("左右脚跨步时间对称性（按 trial 配对）")
        if not bilateral_summary.empty:
            left_name = _find_col(bilateral_summary.columns, keywords_all=["stride_time_mean_s", "left"])
            right_name = _find_col(bilateral_summary.columns, keywords_all=["stride_time_mean_s", "right"])
            si_name = "stride_time_symmetry_index_pct"
            if left_name and right_name:
                b1, b2, b3 = st.columns(3)
                b1.metric("左脚平均跨步时间", f"{bilateral_summary[left_name].mean():.3f} s")
                b2.metric("右脚平均跨步时间", f"{bilateral_summary[right_name].mean():.3f} s")
                b3.metric("平均对称性指数", f"{bilateral_summary[si_name].mean():.2f}%" if si_name in bilateral_summary else "—")
                st.caption("SI = 100 × |左脚−右脚| ÷ 两侧均值；越接近 0% 表示两侧跨步时间越接近。基于数据集参考事件生成的分脚跨步时间，属于描述性分析。")
                st.dataframe(bilateral_summary, use_container_width=True, hide_index=True)
                fig_bilat = px.histogram(bilateral_summary, x=si_name, nbins=30, title="各 trial 左右跨步时间对称性指数分布")
                st.plotly_chart(fig_bilat, use_container_width=True)
            else:
                st.info("检测到了左右脚数据，但未识别到左右跨步时间列。")
        else:
            st.info("需要 trial 指标表中包含 foot 与 stride_time 列，才能按左右脚配对计算对称性。")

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
        abnormal_df = filtered_trial[filtered_trial["是否异常"] == True].copy()
        total_trials = filtered_trial[trial_id_col].nunique() if trial_id_col and trial_id_col in filtered_trial.columns else len(filtered_trial)
        abnormal_trials = abnormal_df[trial_id_col].nunique() if trial_id_col and trial_id_col in abnormal_df.columns else len(abnormal_df)
        pct = 100.0 * abnormal_trials / total_trials if total_trials else 0.0
        st.caption(f"MAD 阈值：{mad_slider:.2f}。异常按 trial 统计；左右脚明细行不重复计数。标记表示节律异常候选，不是临床诊断。")
        if abnormal_trials:
            st.warning(f"当前筛选范围内有 **{abnormal_trials} / {total_trials} 个异常候选 trial**（{pct:.1f}%）。")
            if trial_id_col:
                display_cols = [c for c in [subject_col, trial_id_col, "step_time_mean_s", "受试者基线中位数", "偏离倍数(MAD)", "异常阈值(MAD倍数)", "是否异常"] if c and c in abnormal_df.columns]
                st.dataframe(abnormal_df[display_cols].drop_duplicates(subset=[trial_id_col]), use_container_width=True, hide_index=True)
                with st.expander("查看左右脚明细行"):
                    st.dataframe(abnormal_df, use_container_width=True, hide_index=True)
            else:
                st.dataframe(abnormal_df, use_container_width=True, hide_index=True)
        else:
            st.success("当前阈值下未发现偏离受试者基线的异常候选 trial。")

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
    st.subheader("1. 按受试者划分训练/测试集预览")
    if not df_trial.empty and subject_col:
        unique_subs = sorted(df_trial[subject_col].dropna().unique().tolist(), key=lambda x: str(x))
        n_test = max(1, int(round(len(unique_subs) * test_ratio))) if len(unique_subs) > 1 else 0
        test_subs = unique_subs[-n_test:] if n_test > 0 else []
        train_subs = [s for s in unique_subs if s not in test_subs]
        train_rows = df_trial[df_trial[subject_col].isin(train_subs)]
        test_rows = df_trial[df_trial[subject_col].isin(test_subs)]
        c1, c2, c3 = st.columns(3)
        c1.metric("受试者总数", len(unique_subs))
        c2.metric("训练集受试者数", len(train_subs))
        c3.metric("测试集受试者数", len(test_subs))
        st.write(f"训练集明细行数：{len(train_rows)}；测试集明细行数：{len(test_rows)}。左右脚分别一行时，明细行数约为 trial 数的两倍。")
        st.write(f"测试集受试者 ID：{', '.join(map(str, test_subs)) if test_subs else '受试者不足2人，暂无法划分'}")
        st.info("此处仅展示按受试者分组的划分预览；还需用测试受试者计算并报告事件检测误差或分类指标，才算完成测试集评估。")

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

# ----------------- Tab 5: 后续传感器对比与现阶段转身分析 -----------------
with tab5:
    st.subheader("现阶段：数据集标注转身区间与腰部 L5 信号特征")
    if not df_turn.empty:
        dur_col = _find_col(df_turn.columns, keywords_any=["turn_duration_s", "duration_s"])
        feature_cols = [c for c in df_turn.columns if c.startswith("LB_Gyr_") and c.endswith("_turn_rms_rad_s")]
        if dur_col:
            t1, t2 = st.columns(2)
            t1.metric("含转身边界的 trial", f"{df_turn['trial_id'].nunique():,}" if "trial_id" in df_turn else f"{len(df_turn):,}")
            t2.metric("平均转身区间时长", f"{df_turn[dur_col].mean():.2f} s")
            st.caption("转身起止时间来自数据集元数据 uturnBoundaries；腰部 L5 陀螺仪特征在该参考区间内计算。此处是参考区间分析，不是系统独立检测转身。轴向按数据文件原始坐标保留，不预设哪一轴等于人体偏航轴。")
            if feature_cols:
                chosen_axis = st.selectbox("腰部陀螺仪轴向特征（RMS）", feature_cols)
                rhythm_col = _find_col(df_trial.columns, keywords_all=["step_time_cv"])
                if rhythm_col and "trial_id" in df_turn and "trial_id" in df_trial:
                    rhythm = df_trial.groupby("trial_id", as_index=False)[rhythm_col].mean()
                    plot_df = df_turn.merge(rhythm, on="trial_id", how="inner")
                    if len(plot_df) >= 3:
                        fig_turn = px.scatter(plot_df, x=dur_col, y=chosen_axis, color=rhythm_col,
                                              hover_data=[c for c in ["subject_id", "trial_id"] if c in plot_df],
                                              title="參考轉身區間時長与腰部角速度 RMS（颜色表示步时 CV）")
                        st.plotly_chart(fig_turn, use_container_width=True)
                st.dataframe(df_turn, use_container_width=True, hide_index=True)
        else:
            st.warning("已载入转身特征表，但未找到转身持续时间列。")
    else:
        st.warning("尚未载入 turn_metrics.csv。请使用本次代码包附带的 turn_metrics.csv，或在左侧上传该文件。")

    st.markdown("---")
    st.subheader("下一阶段：传感器组合收益比较")
    st.info("当前中期答辩阶段尚未完成单脚、双脚、腰背等配置的对照实验，因此暂不展示收益或准确率结论。下一阶段将在相同受试者划分和统一评价指标下比较不同传感器组合。")
