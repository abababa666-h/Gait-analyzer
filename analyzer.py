import pandas as pd
import numpy as np

def get_dashboard_data(mad_threshold=2.5, test_split=0.2, uploaded_files=None):
    try:
        df_trial = None
        df_turn = pd.DataFrame()
        df_events = pd.DataFrame()

        # 1. 智能识别上传的所有文件
        if uploaded_files:
            for file in uploaded_files:
                df_temp = pd.read_csv(file, nrows=5)
                cols = [str(c).lower().strip() for c in df_temp.columns]
                file.seek(0)
                
                # 识别是否包含 turn 特征
                if any('turn' in c for c in cols):
                    df_turn = pd.read_csv(file)
                # 识别主表：包含 step 或 cadence
                elif any('step' in c for c in cols) or any('cadence' in c for c in cols):
                    df_trial = pd.read_csv(file)
                else:
                    df_events = pd.read_csv(file) # 其他作为 event 数据
            
            if df_trial is None:
                return {"status": "error", "message": "未能识别出包含 'step' 或 'cadence' 的主数据表。"}
        else:
            # 本地默认读取
            df_trial = pd.read_csv("trial_metrics.csv")
            try:
                df_events = pd.read_csv("gait_events.csv")
            except:
                pass
            try:
                df_turn = pd.read_csv("turn_metrics.csv") # 如果你本地有这个文件
            except:
                pass

        # 清理列名空格
        df_trial.columns = df_trial.columns.str.strip()

        # ================= 2. 智能补全 subject_id =================
        sub_cols = [c for c in df_trial.columns if 'subject' in c.lower() or 'id' in c.lower()]
        if sub_cols:
            df_trial = df_trial.rename(columns={sub_cols[0]: 'subject_id'})
        else:
            df_trial['subject_id'] = 'Subject_01'

        # ================= 3. 左右脚对称性（输入为每脚一行的长表） =================
        bilateral = pd.DataFrame()
        required = {"subject_id", "trial_id", "foot", "stride_time_mean_s"}
        if required.issubset(df_trial.columns):
            side_rows = df_trial[["subject_id", "trial_id", "foot", "stride_time_mean_s"]].copy()
            side_rows["foot"] = side_rows["foot"].astype(str).str.strip().str.lower()
            side_rows["stride_time_mean_s"] = pd.to_numeric(side_rows["stride_time_mean_s"], errors="coerce")
            side_rows = side_rows[side_rows["foot"].isin(["left", "right"])]
            bilateral = side_rows.pivot_table(
                index=["subject_id", "trial_id"], columns="foot",
                values="stride_time_mean_s", aggfunc="mean"
            ).reset_index()
            if {"left", "right"}.issubset(bilateral.columns):
                denom = (bilateral["left"] + bilateral["right"]) / 2
                bilateral["对称性指数(%)"] = (
                    100 * (bilateral["left"] - bilateral["right"]).abs() / denom.where(denom != 0)
                )
                bilateral = bilateral.rename(columns={
                    "left": "左脚跨步时间(s)",
                    "right": "右脚跨步时间(s)",
                })
                # Merge the trial-level index back to both foot detail rows for export/filtering.
                df_trial = df_trial.merge(
                    bilateral[["subject_id", "trial_id", "对称性指数(%)"]],
                    on=["subject_id", "trial_id"], how="left"
                )
            else:
                bilateral = pd.DataFrame()

        # ================= 4. 异常检测 =================
        step_time_cols = [col for col in df_trial.columns if 'step' in col.lower() and 'time' in col.lower()]
        target_col = step_time_cols[0] if step_time_cols else None
        
        if target_col:
            valid_steps = df_trial[target_col].copy()
            median_fill = valid_steps.median() if not valid_steps.dropna().empty else 0
            valid_steps = valid_steps.fillna(median_fill)
            
            median_val = np.median(valid_steps)
            mad_val = np.median(np.abs(valid_steps - median_val))
            threshold = mad_threshold * mad_val if mad_val > 0 else 0.1
            
            df_trial['是否异常'] = np.abs(valid_steps - median_val) > threshold
            
        else:
            df_trial['是否异常'] = False

        # ================= 4. 划分数据集 =================
        unique_subjects = df_trial['subject_id'].unique()
        num_test = max(1, int(len(unique_subjects) * test_split)) if len(unique_subjects) > 1 else 1
        np.random.seed(42) 
        test_subjects = np.random.choice(unique_subjects, size=num_test, replace=False)
        
        return {
            "status": "success",
            "trial": df_trial,
            "bilateral": bilateral,
            "turn": df_turn, # 把独立找到的 turn 表传回去
            "target_col": target_col,
            "test_subjects": list(test_subjects)
        }

    except Exception as e:
        return {"status": "error", "message": f"解析出错: {str(e)}"}
