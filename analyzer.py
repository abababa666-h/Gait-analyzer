import io
import os
import numpy as np
import pandas as pd


# ================= 辅助：列名智能匹配 =================
def _find_col(columns, keywords_all=None, keywords_any=None):
    """按关键词（不区分大小写）查找匹配的第一个列名。"""
    cols = list(columns)
    for col in cols:
        low = str(col).lower().strip()
        if keywords_all and all(k in low for k in keywords_all):
            return col
    if keywords_any:
        for col in cols:
            low = str(col).lower().strip()
            if any(k in low for k in keywords_any):
                return col
    return None


def _read_csv_flexible(source):
    """兼容文件路径、Streamlit UploadedFile 或 BytesIO，自动尝试 UTF-8 / GBK 编码。"""
    if source is None:
        return pd.DataFrame()
    if isinstance(source, (str, os.PathLike)):
        if not os.path.exists(source):
            return pd.DataFrame()
        for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
            try:
                df = pd.read_csv(source, encoding=enc)
                df.columns = df.columns.astype(str).str.strip()
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法解析文件编码：{source}")
    else:
        raw_bytes = source.getvalue() if hasattr(source, "getvalue") else source.read()
        if not raw_bytes:
            return pd.DataFrame()
        for enc in ("utf-8-sig", "utf-8", "gbk", "latin1"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
                df.columns = df.columns.astype(str).str.strip()
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError(f"无法解析上传文件的编码：{getattr(source, 'name', 'uploaded.csv')}")


def infer_file_role(filename, df):
    """
    智能识别上传 CSV 的角色（不强依赖文件名，先看文件名关键词，再结合列名推断）。
    返回: 'trial' | 'events' | 'signal' | 'comparison' | 'unknown'
    """
    name = str(filename).lower()
    cols_lower = [str(c).lower() for c in df.columns]
    cols_joined = " ".join(cols_lower)

    # 1. 优先通过特征列判断原始 IMU 信号
    has_acc = any(k in cols_joined for k in ("acc_x", "ax", "accx", "accel"))
    has_gyr = any(k in cols_joined for k in ("gyr_x", "gx", "gyrx", "gyro"))
    if has_acc or has_gyr or any(k in name for k in ("raw", "signal", "imu", "sensor_data")):
        return "signal"

    # 2. 传感器组合对比表
    if any(k in cols_joined for k in ("sensor_config", "sensor_set", "imu_config")) or "compar" in name:
        return "comparison"

    # 3. 步态事件表
    if any(k in name for k in ("event", "ic_fc", "hs_to")) or any(
        k in cols_joined for k in ("event_type", "heel_strike", "toe_off", "ic_time", "fc_time")
    ):
        return "events"

    # 4. Trial 指标表
    if any(k in name for k in ("trial", "metric", "gait", "summary")) or any(
        k in cols_joined for k in ("step_time", "stride_time", "cadence", "step time", "stride")
    ):
        return "trial"

    return "unknown"


# ================= 1. 信号质量检查：单位检查 & 时间对齐 =================
def check_signal_quality(df_signal):
    """
    对多通道 IMU 原始信号执行：
    - 单位检查（加速度 m/s² vs g，角速度 deg/s vs rad/s）
    - 时间对齐与采样率/丢包检查
    - 缺失、丢包、静止、转身片段自动识别
    """
    if df_signal is None or df_signal.empty:
        return {"available": False}

    cols = list(df_signal.columns)
    time_col = _find_col(cols, keywords_any=["timestamp", "time_s", "time", "t_sec", "sec"])
    acc_cols = [c for c in cols if any(k in c.lower() for k in ("acc", "ax", "ay", "az"))]
    gyr_cols = [c for c in cols if any(k in c.lower() for k in ("gyr", "gyro", "gx", "gy", "gz"))]

    # --- 缺失值统计 ---
    missing_cells = int(df_signal.isna().sum().sum())
    missing_rows = int(df_signal.isna().any(axis=1).sum())

    # --- 单位推断 ---
    unit_checks = []
    if acc_cols:
        acc_vals = df_signal[acc_cols].apply(pd.to_numeric, errors="coerce").abs().dropna(how="all")
        if not acc_vals.empty:
            acc_p95 = float(np.nanpercentile(acc_vals.values, 95))
            if 5.0 <= acc_p95 <= 30.0:
                acc_unit, acc_status = "m/s²（正常，含重力 ~9.8）", "正常"
            elif 0.5 <= acc_p95 < 5.0:
                acc_unit, acc_status = "g（重力倍数，建议统一转换为 m/s²）", "需注意"
            else:
                acc_unit, acc_status = f"量级异常（P95={acc_p95:.2f}），请检查量纲/标定", "异常"
            unit_checks.append({"通道类型": "加速度 (Acc)", "涉及列数": len(acc_cols), "P95幅值": round(acc_p95, 3), "推断单位/结论": acc_unit, "状态": acc_status})

    if gyr_cols:
        gyr_vals = df_signal[gyr_cols].apply(pd.to_numeric, errors="coerce").abs().dropna(how="all")
        if not gyr_vals.empty:
            gyr_p95 = float(np.nanpercentile(gyr_vals.values, 95))
            if gyr_p95 > 20.0:
                gyr_unit, gyr_status = "deg/s（度/秒）", "正常"
            elif 0.1 <= gyr_p95 <= 20.0:
                gyr_unit, gyr_status = "rad/s（弧度/秒，如需与阈值统一请确认单位）", "正常"
            else:
                gyr_unit, gyr_status = f"幅值极小（P95={gyr_p95:.3f}），可能静止或标定异常", "需注意"
            unit_checks.append({"通道类型": "角速度 (Gyro)", "涉及列数": len(gyr_cols), "P95幅值": round(gyr_p95, 3), "推断单位/结论": gyr_unit, "状态": gyr_status})

    # --- 时间对齐与丢包检测 ---
    sampling_rate = None
    packet_loss_segments = []
    alignment_info = "未检测到时间列，默认按采样点序号展示。"

    if time_col:
        t = pd.to_numeric(df_signal[time_col], errors="coerce")
        dt = t.diff().dropna()
        pos_dt = dt[dt > 0]
        if not pos_dt.empty:
            median_dt = float(np.median(pos_dt))
            sampling_rate = round(1.0 / median_dt, 2) if median_dt > 0 else None
            # 检测丢包（时间间隔大于 1.8 倍中位间隔）
            gap_mask = dt > (1.8 * median_dt)
            gap_indices = dt[gap_mask].index.tolist()
            for idx in gap_indices:
                t_start = float(t.iloc[idx - 1]) if idx > 0 else float(t.iloc[idx])
                t_end = float(t.iloc[idx])
                packet_loss_segments.append({
                    "片段类型": "丢包",
                    "开始时间(s)": round(t_start, 3),
                    "结束时间(s)": round(t_end, 3),
                    "持续时长(s)": round(t_end - t_start, 3),
                    "说明": f"采样间隔 {t_end - t_start:.3f}s > 1.8×中位间隔({median_dt:.3f}s)"
                })
            jitter = float(np.std(pos_dt))
            alignment_info = (
                f"时间列 `{time_col}`：估算采样率 **{sampling_rate} Hz**，"
                f"时间间隔标准差 {jitter:.4f}s，检测到 **{len(packet_loss_segments)}** 处丢包间隔。"
            )
    else:
        t = pd.Series(np.arange(len(df_signal), dtype=float))

    # --- 静止与转身片段检测 ---
    segments = list(packet_loss_segments)
    dt_est = (1.0 / sampling_rate) if (sampling_rate and sampling_rate > 0) else 0.01

    # 静止片段：角速度模长低（或加速度滑动方差极小）
    if gyr_cols:
        gyr_df = df_signal[gyr_cols[:3]].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        gyr_norm = np.linalg.norm(gyr_df.values, axis=1)
        is_deg = np.nanpercentile(np.abs(gyr_df.values), 95) > 20.0
        static_thr = 15.0 if is_deg else 0.26  # ~15 deg/s
        turn_thr = 60.0 if is_deg else 1.05    # ~60 deg/s

        segments.extend(_extract_runs(t.values, gyr_norm < static_thr, min_duration=0.8, dt_est=dt_est, seg_type="静止", note="角速度模长低于静止阈值"))

        # 优先使用腰背/偏航角速度识别转身
        waist_gyr = [c for c in gyr_cols if any(k in c.lower() for k in ("waist", "pelvis", "trunk", "lumbar", "back", "yaw", "gz", "gyr_z"))]
        if waist_gyr:
            yaw_signal = pd.to_numeric(df_signal[waist_gyr[0]], errors="coerce").fillna(0.0).abs().values
            segments.extend(_extract_runs(t.values, yaw_signal > turn_thr, min_duration=0.5, dt_est=dt_est, seg_type="转身", note=f"基于 {waist_gyr[0]} 持续高于转身阈值"))

    # 缺失片段
    if missing_rows > 0:
        miss_mask = df_signal.isna().any(axis=1).values
        segments.extend(_extract_runs(t.values, miss_mask, min_duration=0.0, dt_est=dt_est, seg_type="缺失", note="存在空值(NaN)"))

    seg_df = pd.DataFrame(segments)
    return {
        "available": True,
        "time_col": time_col,
        "acc_cols": acc_cols,
        "gyr_cols": gyr_cols,
        "sampling_rate": sampling_rate,
        "missing_cells": missing_cells,
        "missing_rows": missing_rows,
        "unit_checks": pd.DataFrame(unit_checks),
        "alignment_info": alignment_info,
        "segments": seg_df,
    }


def _extract_runs(time_vals, mask, min_duration, dt_est, seg_type, note):
    """将布尔掩码连续段转为片段列表。"""
    results = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            t_start = float(time_vals[i]) if not np.isnan(time_vals[i]) else i * dt_est
            t_end = float(time_vals[j - 1]) if not np.isnan(time_vals[j - 1]) else (j - 1) * dt_est
            dur = max(t_end - t_start, (j - i) * dt_est)
            if dur >= min_duration:
                results.append({
                    "片段类型": seg_type,
                    "开始时间(s)": round(t_start, 3),
                    "结束时间(s)": round(t_end, 3),
                    "持续时长(s)": round(dur, 3),
                    "说明": note,
                })
            i = j
        else:
            i += 1
    return results


# ================= 2. 步态指标计算、受试者分组异常检测、对称性与评估 =================
def _compute_gait_summary(df_trial, df_events):
    """计算步频、步时、跨步时间、变异性(CV%)与左右时间对称性(SI%)。"""
    cols = list(df_trial.columns)
    step_col = _find_col(cols, keywords_all=["step", "time"])
    stride_col = _find_col(cols, keywords_all=["stride", "time"])
    cad_col = _find_col(cols, keywords_any=["cadence", "cad"])

    # 左右脚步时列检测
    left_step_col = _find_col(cols, keywords_all=["left", "step", "time"]) or _find_col(cols, keywords_all=["l_", "step", "time"])
    right_step_col = _find_col(cols, keywords_all=["right", "step", "time"]) or _find_col(cols, keywords_all=["r_", "step", "time"])
    side_col = _find_col(cols, keywords_any=["side", "foot", "leg", "左右"])

    metrics = {
        "step_col": step_col,
        "stride_col": stride_col,
        "cad_col": cad_col,
        "step_mean": None,
        "step_cv": None,
        "stride_mean": None,
        "stride_cv": None,
        "cadence_mean": None,
        "symmetry_si": None,
        "symmetry_note": "未检测到双脚分侧列（如 left_step_time / right_step_time 或 side 列）",
    }

    if step_col:
        s = pd.to_numeric(df_trial[step_col], errors="coerce").dropna()
        if not s.empty and s.mean() != 0:
            metrics["step_mean"] = round(float(s.mean()), 4)
            metrics["step_cv"] = round(float(s.std(ddof=1) / s.mean() * 100), 2) if len(s) > 1 else 0.0

    if stride_col:
        st_s = pd.to_numeric(df_trial[stride_col], errors="coerce").dropna()
        if not st_s.empty and st_s.mean() != 0:
            metrics["stride_mean"] = round(float(st_s.mean()), 4)
            metrics["stride_cv"] = round(float(st_s.std(ddof=1) / st_s.mean() * 100), 2) if len(st_s) > 1 else 0.0
    elif metrics["step_mean"] is not None:
        # 若无显式 stride_time 列，可用 2 × step_time 近似参考
        metrics["stride_mean"] = round(metrics["step_mean"] * 2.0, 4)

    if cad_col:
        c = pd.to_numeric(df_trial[cad_col], errors="coerce").dropna()
        if not c.empty:
            metrics["cadence_mean"] = round(float(c.mean()), 2)
    elif metrics["step_mean"] and metrics["step_mean"] > 0:
        metrics["cadence_mean"] = round(60.0 / metrics["step_mean"], 2)

    # 左右时间对称性计算：SI = |L - R| / (0.5 * (L + R)) * 100%
    if left_step_col and right_step_col:
        l_val = pd.to_numeric(df_trial[left_step_col], errors="coerce")
        r_val = pd.to_numeric(df_trial[right_step_col], errors="coerce")
        valid = pd.concat([l_val, r_val], axis=1).dropna()
        if not valid.empty:
            denom = 0.5 * (valid.iloc[:, 0] + valid.iloc[:, 1])
            si = (np.abs(valid.iloc[:, 0] - valid.iloc[:, 1]) / denom.replace(0, np.nan)) * 100.0
            metrics["symmetry_si"] = round(float(si.mean()), 2)
            metrics["symmetry_note"] = f"基于 `{left_step_col}` 与 `{right_step_col}` 计算（SI 越接近 0% 越对称）"
    elif side_col and step_col:
        tmp = df_trial[[side_col, step_col]].dropna()
        left_vals = pd.to_numeric(tmp[tmp[side_col].astype(str).str.lower().str.contains("l|左")][step_col], errors="coerce").dropna()
        right_vals = pd.to_numeric(tmp[tmp[side_col].astype(str).str.lower().str.contains("r|右")][step_col], errors="coerce").dropna()
        if not left_vals.empty and not right_vals.empty:
            lm, rm = float(left_vals.mean()), float(right_vals.mean())
            if (lm + rm) > 0:
                metrics["symmetry_si"] = round(abs(lm - rm) / (0.5 * (lm + rm)) * 100.0, 2)
                metrics["symmetry_note"] = f"基于 `{side_col}` 左右分组均值计算（SI 越接近 0% 越对称）"
    elif df_events is not None and not df_events.empty:
        ev_side = _find_col(df_events.columns, keywords_any=["side", "foot", "leg", "左右"])
        ev_time = _find_col(df_events.columns, keywords_any=["ic", "hs", "time", "timestamp"])
        if ev_side and ev_time:
            tmp = df_events[[ev_side, ev_time]].dropna()
            l_dt = pd.to_numeric(tmp[tmp[ev_side].astype(str).str.lower().str.contains("l|左")][ev_time], errors="coerce").diff().dropna()
            r_dt = pd.to_numeric(tmp[tmp[ev_side].astype(str).str.lower().str.contains("r|右")][ev_time], errors="coerce").diff().dropna()
            l_dt = l_dt[(l_dt > 0.2) & (l_dt < 3.0)]
            r_dt = r_dt[(r_dt > 0.2) & (r_dt < 3.0)]
            if not l_dt.empty and not r_dt.empty:
                lm, rm = float(l_dt.mean()), float(r_dt.mean())
                metrics["symmetry_si"] = round(abs(lm - rm) / (0.5 * (lm + rm)) * 100.0, 2)
                metrics["symmetry_note"] = f"基于事件表 `{ev_side}` 左右步态周期推算（SI 越接近 0% 越对称）"

    return metrics


def _detect_anomalies_by_subject(df_trial, step_col, subject_col, mad_threshold):
    """按受试者分组执行 Layer 2 (MAD) 异常检测；若无受试者列则退回全局检测。"""
    df = df_trial.copy()
    if not step_col or step_col not in df.columns:
        df["受试者基线中位数"] = np.nan
        df["偏离倍数(MAD)"] = np.nan
        df["是否异常"] = False
        return df, False

    df[step_col] = pd.to_numeric(df[step_col], errors="coerce")

    def _apply_mad(group):
        vals = group[step_col].dropna()
        if vals.empty:
            group["受试者基线中位数"] = np.nan
            group["偏离倍数(MAD)"] = np.nan
            group["是否异常"] = False
            return group
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        denom = mad if mad > 1e-9 else 0.05
        ratio = np.abs(group[step_col] - med) / denom
        group["受试者基线中位数"] = round(med, 4)
        group["偏离倍数(MAD)"] = ratio.round(2)
        group["是否异常"] = ratio > mad_threshold
        return group

    if subject_col and subject_col in df.columns:
        df = df.groupby(subject_col, group_keys=False).apply(_apply_mad)
        return df, True
    else:
        df = _apply_mad(df)
        return df, False


def _compute_evaluation_metrics(df_trial, df_events):
    """若存在参考标注列（如 ref_/gt_/true_/label），计算检测误差或分类指标。"""
    eval_info = {"available": False, "details": []}

    # 1. 事件时间误差（如 pred_time vs ref_time）
    if df_events is not None and not df_events.empty:
        pred_t = _find_col(df_events.columns, keywords_any=["pred_time", "detected_time", "algo_time"])
        ref_t = _find_col(df_events.columns, keywords_any=["ref_time", "gt_time", "true_time", "manual_time"])
        if pred_t and ref_t:
            diff = (pd.to_numeric(df_events[pred_t], errors="coerce") - pd.to_numeric(df_events[ref_t], errors="coerce")).dropna()
            if not diff.empty:
                eval_info["available"] = True
                eval_info["details"].append({
                    "任务类型": "步态事件时间检测",
                    "样本数": len(diff),
                    "MAE (s)": round(float(np.mean(np.abs(diff))), 4),
                    "RMSE (s)": round(float(np.sqrt(np.mean(diff ** 2))), 4),
                    "对比列": f"{pred_t} vs {ref_t}",
                })

    # 2. 异常分类指标（如 true_abnormal / gt_label vs 是否异常）
    if df_trial is not None and not df_trial.empty and "是否异常" in df_trial.columns:
        gt_col = _find_col(df_trial.columns, keywords_any=["gt_abnormal", "true_abnormal", "ground_truth", "ref_label", "is_abnormal_gt"])
        if gt_col:
            y_true = df_trial[gt_col].astype(str).str.lower().isin(["1", "true", "yes", "异常"])
            y_pred = df_trial["是否异常"].astype(bool)
            tp = int((y_true & y_pred).sum())
            fp = int((~y_true & y_pred).sum())
            fn = int((y_true & ~y_pred).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
            eval_info["available"] = True
            eval_info["details"].append({
                "任务类型": "异常片段分类",
                "样本数": len(y_true),
                "Precision": round(prec, 3),
                "Recall": round(rec, 3),
                "F1-Score": round(f1, 3),
                "对比列": f"是否异常 vs {gt_col}",
            })

    return eval_info


# ================= 3. 主入口：兼容本地默认读取与外部文件上传 =================
def get_dashboard_data(
    mad_threshold=2.5,
    trial_source=None,
    events_source=None,
    signal_source=None,
    comparison_source=None,
    use_local_default=True,
):
    """
    加载并分析步态数据。
    - use_local_default=True：当未传入外部文件时，读取本地目录中的默认 CSV。
    - use_local_default=False：仅使用用户上传的外部文件（不限制文件名）。
    """
    try:
        if use_local_default:
            df_trial = _read_csv_flexible(trial_source if trial_source is not None else "trial_metrics.csv")
            df_events = _read_csv_flexible(events_source if events_source is not None else "gait_events.csv")
            df_signal = _read_csv_flexible(signal_source if signal_source is not None else "raw_imu_signals.csv")
            df_comp = _read_csv_flexible(comparison_source if comparison_source is not None else "sensor_comparison.csv")
        else:
            df_trial = _read_csv_flexible(trial_source)
            df_events = _read_csv_flexible(events_source)
            df_signal = _read_csv_flexible(signal_source)
            df_comp = _read_csv_flexible(comparison_source)

        if df_trial.empty and df_events.empty and df_signal.empty:
            return {
                "status": "error",
                "message": "未加载到任何有效数据。请上传至少一个 CSV 文件，或确认本地文件夹内存在 trial_metrics.csv。",
            }

        # 识别关键列
        subject_col = _find_col(df_trial.columns, keywords_any=["subject", "sub_id", "participant", "patient", "受试者"]) if not df_trial.empty else None
        trial_id_col = _find_col(df_trial.columns, keywords_any=["trial", "recording", "session", "片段", "编号"]) if not df_trial.empty else None
        step_col = _find_col(df_trial.columns, keywords_all=["step", "time"]) if not df_trial.empty else None

        # 按受试者分组执行 MAD 异常检测
        grouped_by_subject = False
        if not df_trial.empty:
            df_trial, grouped_by_subject = _detect_anomalies_by_subject(df_trial, step_col, subject_col, mad_threshold)

        # 汇总步态基础指标
        gait_summary = _compute_gait_summary(df_trial, df_events) if not df_trial.empty else {}

        # 按受试者汇总表（替代原先未使用的 subject_metrics.csv）
        subject_summary = pd.DataFrame()
        if not df_trial.empty and subject_col and step_col:
            subject_summary = (
                df_trial.groupby(subject_col)
                .agg(
                    Trial总数=(step_col, "count"),
                    平均步时=(step_col, "mean"),
                    步时标准差=(step_col, "std"),
                    异常Trial数=("是否异常", "sum"),
                )
                .reset_index()
            )
            subject_summary["步时CV(%)"] = (subject_summary["步时标准差"] / subject_summary["平均步时"] * 100).round(2)
            subject_summary["平均步时"] = subject_summary["平均步时"].round(4)
            subject_summary["步时标准差"] = subject_summary["步时标准差"].round(4)

        # 原始信号质量与特殊片段检测
        signal_quality = check_signal_quality(df_signal)

        # 误差与分类评估
        eval_metrics = _compute_evaluation_metrics(df_trial, df_events)

        return {
            "status": "success",
            "trial": df_trial,
            "events": df_events,
            "signal": df_signal,
            "comparison": df_comp,
            "subject_col": subject_col,
            "trial_id_col": trial_id_col,
            "grouped_by_subject": grouped_by_subject,
            "gait_summary": gait_summary,
            "subject_summary": subject_summary,
            "signal_quality": signal_quality,
            "eval_metrics": eval_metrics,
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}
