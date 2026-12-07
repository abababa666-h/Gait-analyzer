import pandas as pd
import numpy as np

def get_dashboard_data(mad_threshold=2.5, test_split=0.2, 
                       file_trial=None, file_events=None, file_raw=None, file_compare=None):
    try:
        # ================= 1. 数据加载模块 =================
        if file_trial is not None:
            df_trial = pd.read_csv(file_trial)
            df_events = pd.read_csv(file_events) if file_events else pd.DataFrame()
            df_raw = pd.read_csv(file_raw) if file_raw else pd.DataFrame()
            df_compare = pd.read_csv(file_compare) if file_compare else pd.DataFrame()
        else:
            df_trial = pd.read_csv("trial_metrics.csv")
            try:
                df_events = pd.read_csv("gait_events.csv")
            except:
                df_events = pd.DataFrame()
            try:
                df_raw = pd.read_csv("subject_metrics.csv")
            except:
                df_raw = pd.DataFrame()
            df_compare = pd.DataFrame() 

        # 清理列名空格
        df_trial.columns = df_trial.columns.str.strip()

        # ================= 2. 智能补全 subject_id =================
        sub_cols = [c for c in df_trial.columns if 'subject' in c.lower() or 'id' in c.lower()]
        if sub_cols:
            df_trial = df_trial.rename(columns={sub_cols[0]: 'subject_id'})
        else:
            df_trial['subject_id'] = 'Subject_01'

        # ================= 3. 步态参数与异常检测 =================
        step_time_cols = [col for col in df_trial.columns if 'step' in col.lower() and 'time' in col.lower()]
        target_col = step_time_cols[0] if step_time_cols else None
        
        if target_col:
            # 彻底更改变量名，避免任何作用域冲突
            valid_steps = df_trial[target_col].copy()
            median_fill = valid_steps.median() if not valid_steps.dropna().empty else 0
            valid_steps = valid_steps.fillna(median_fill)
            
            median_val = np.median(valid_steps)
            mad_val = np.median(np.abs(valid_steps - median_val))
            threshold = mad_threshold * mad_val if mad_val > 0 else 0.1
            
            df_trial['是否异常'] = np.abs(valid_steps - median_val) > threshold
            
            # 进阶：左右对称性计算
            left_cols = [c for c in df_trial.columns if 'left' in c.lower() and 'time' in c.lower()]
            right_cols = [c for c in df_trial.columns if 'right' in c.lower() and 'time' in c.lower()]
            if left_cols and right_cols:
                df_trial['对称性指数(%)'] = (np.abs(df_trial[left_cols[0]] - df_trial[right_cols[0]]) / 
                                           (0.5 * (df_trial[left_cols[0]] + df_trial[right_cols[0]]))) * 100
        else:
            df_trial['是否异常'] = False

        # ================= 4. 按受试者划分测试集 =================
        unique_subjects = df_trial['subject_id'].unique()
        num_test = max(1, int(len(unique_subjects) * test_split)) if len(unique_subjects) > 1 else 1
        np.random.seed(42) 
        test_subjects = np.random.choice(unique_subjects, size=num_test, replace=False)
        
        return {
            "status": "success",
            "events": df_events,
            "trial": df_trial,
            "raw": df_raw,
            "compare": df_compare,
            "target_col": target_col,
            "test_subjects": list(test_subjects)
        }

    except Exception as e:
        return {"status": "error", "message": f"解析出错: {str(e)}"}
