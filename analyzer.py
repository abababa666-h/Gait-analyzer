import pandas as pd
import numpy as np

def get_dashboard_data(mad_threshold=2.5, test_split=0.2, uploaded_files=None):
    try:
        # 1. 智能识别上传的文件
        if uploaded_files:
            df_trial = None
            for file in uploaded_files:
                df_temp = pd.read_csv(file, nrows=5)
                cols = [str(c).lower() for c in df_temp.columns]
                file.seek(0)
                # 只要列名里有 step 或 cadence，就认定为 trial 数据
                if any('step' in c for c in cols) or any('cadence' in c for c in cols):
                    df_trial = pd.read_csv(file)
                    break
            
            if df_trial is None:
                return {"status": "error", "message": "上传的文件中未找到包含 'step' 或 'cadence' 的指标表。"}
        else:
            # 默认读取本地仓库文件
            df_trial = pd.read_csv("trial_metrics.csv")
            df_events = pd.read_csv("gait_events.csv") if 'gait_events.csv' else pd.DataFrame()

        # 2. 清理列名空格
        df_trial.columns = df_trial.columns.str.strip()

        # 3. 智能补全 subject_id
        sub_cols = [c for c in df_trial.columns if 'subject' in c.lower() or 'id' in c.lower()]
        if sub_cols:
            df_trial = df_trial.rename(columns={sub_cols[0]: 'subject_id'})
        else:
            df_trial['subject_id'] = 'Subject_01'

        # 4. 寻找步时列并计算异常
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
            
            # 寻找左右脚计算对称性 (针对长表数据)
            if 'foot' in df_trial.columns:
                # 如果数据是长表（有 foot 列区分 left/right），这里暂不直接横向计算，防止崩坏
                pass
            else:
                left_cols = [c for c in df_trial.columns if 'left' in c.lower() and 'time' in c.lower()]
                right_cols = [c for c in df_trial.columns if 'right' in c.lower() and 'time' in c.lower()]
                if left_cols and right_cols:
                    df_trial['对称性指数(%)'] = (np.abs(df_trial[left_cols[0]] - df_trial[right_cols[0]]) / 
                                               (0.5 * (df_trial[left_cols[0]] + df_trial[right_cols[0]]))) * 100
        else:
            df_trial['是否异常'] = False

        # 5. 划分训练/测试集
        unique_subjects = df_trial['subject_id'].unique()
        num_test = max(1, int(len(unique_subjects) * test_split)) if len(unique_subjects) > 1 else 1
        np.random.seed(42) 
        test_subjects = np.random.choice(unique_subjects, size=num_test, replace=False)
        
        return {
            "status": "success",
            "trial": df_trial,
            "target_col": target_col,
            "test_subjects": list(test_subjects)
        }

    except Exception as e:
        return {"status": "error", "message": f"解析出错: {str(e)}"}
