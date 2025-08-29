# =========================================================
# 0) Imports & Config
# =========================================================
import os, re, copy, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from datetime import timedelta
from tqdm import tqdm
import holidays

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.metrics import mean_squared_error

SEED = 42
np.random.seed(SEED)

# Paths
TRAIN_PATH = "./train/train.csv"
TEST_DIR   = "./test"
SAMPLE_SUB = "./sample_submission.csv"
ANALYSIS_DIR = "./analysis_outputs"  # menu_summary.csv, pattern_summary.csv

# Task setup
LOOKBACK = 28
PREDICT  = 7

# Ensemble weights  🔁 'hgb' -> 'cat'
WEEKLY_BLEND = {"cat": 0.5, "lgbm": 0.5}
RESID_BLEND  = {"cat": 0.5, "lgbm": 0.5}

# Final daily mix (현재는 분배+잔차 경로만 사용)
LAMBDA_DAILY_FROM_RESID = 1.0

# Seasonality softening
SEASON_SOFT = 0.8

# =========================================================
# 1) Utilities
# =========================================================
FEATURE_COLS = [
    '매출수량','요일','is_weekend','is_holiday','day_of_month','is_month_start','is_month_end'
]

def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['영업일자'] = pd.to_datetime(df['영업일자'])
    df['요일'] = df['영업일자'].dt.weekday
    df['is_weekend'] = (df['요일'] >= 5).astype(int)
    yrs = sorted(df['영업일자'].dt.year.unique().tolist() + [2025])
    KR = holidays.KR(years=yrs)
    df['is_holiday'] = df['영업일자'].isin(KR).astype(int)
    df['day_of_month'] = df['영업일자'].dt.day
    df['is_month_start'] = df['영업일자'].dt.is_month_start.astype(int)
    df['is_month_end']   = df['영업일자'].dt.is_month_end.astype(int)
    return df

def smape_excl_zero(y_true, y_pred):
    yt = np.asarray(y_true, float)
    yp = np.asarray(y_pred, float)
    mask = (yt != 0) & np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask): return np.nan
    yt, yp = yt[mask], yp[mask]
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    val = np.where(denom == 0, 0.0, np.abs(yt-yp)/denom)
    return float(np.mean(val) * 100.0)

def parse_list_str(s):
    if isinstance(s, str):
        s = s.strip()
        if s and s[0] in '[(' and s[-1] in '])':
            try:
                return np.array([float(x) for x in s[1:-1].split(',')], dtype=float)
            except:
                pass
    return None

def first_nonzero_date(series: pd.Series, dates: pd.Series):
    nz = series > 0
    if nz.any():
        return dates.loc[nz.idxmax()]
    return dates.min()

# =========================================================
# 2) Train & time holdout (마지막 35일 블록)
# =========================================================
train_df = pd.read_csv(TRAIN_PATH)
train_df = add_time_features(train_df)

global_max_date = train_df['영업일자'].max()
VAL_BLOCK_START = global_max_date - timedelta(days=34)
VAL_INPUT_END   = global_max_date - timedelta(days=7)
VAL_TARGET_START= VAL_INPUT_END + timedelta(days=1)
VAL_TARGET_END  = global_max_date

launch_map = {}
for menu, g in train_df.groupby('영업장명_메뉴명'):
    g = g.sort_values('영업일자')
    launch_map[menu] = first_nonzero_date(g['매출수량'], g['영업일자'])

# =========================================================
# 3) Feature builders (28일 창만 사용)
# =========================================================
def _weekly_sums_from_28(win28: pd.DataFrame):
    s = win28['매출수량'].astype(float).values
    w1 = s[-7:].sum()
    w2 = s[-14:-7].sum() if len(s)>=14 else 0.0
    w3 = s[-21:-14].sum() if len(s)>=21 else 0.0
    w4 = s[-28:-21].sum() if len(s)>=28 else 0.0
    return np.array([w1,w2,w3,w4], float)

def _weekday_specific_stats(win28: pd.DataFrame, tgt_wd: int):
    g = win28[win28['요일']==tgt_wd]['매출수량'].astype(float).values
    return {
        'wd_count': len(g),
        'wd_mean':  np.mean(g) if len(g)>0 else 0.0,
        'wd_std':   np.std(g)  if len(g)>1 else 0.0,
        'wd_last1': g[-1] if len(g)>=1 else 0.0,
        'wd_last2': g[-2] if len(g)>=2 else 0.0,
        'wd_last3': g[-3] if len(g)>=3 else 0.0,
        'wd_last4': g[-4] if len(g)>=4 else 0.0,
    }

def build_weekly_feature_from_28(win28: pd.DataFrame) -> dict:
    s = win28['매출수량'].astype(float)
    base = win28.iloc[-1]
    weeks = _weekly_sums_from_28(win28)
    feats = {
        'last7_mean':  s.tail(7).mean(),
        'last7_std':   float(s.tail(7).std(ddof=0)) if s.tail(7).size>1 else 0.0,
        'last14_mean': s.tail(14).mean(),
        'last14_std':  float(s.tail(14).std(ddof=0)) if s.tail(14).size>1 else 0.0,
        'last28_mean': s.tail(28).mean(),
        'last28_std':  float(s.tail(28).std(ddof=0)) if s.tail(28).size>1 else 0.0,
        'zrate_28':    (s.tail(28)==0).mean(),
        'w_lag_1': weeks[0], 'w_lag_2': weeks[1], 'w_lag_3': weeks[2], 'w_lag_4': weeks[3],
        'w_mean_4': weeks.mean(),
        'w_std_4':  weeks.std(ddof=0) if weeks.size>1 else 0.0,
        'w_holiday_4': int(win28['is_holiday'].tail(28).sum()),
        'quarter': (int(base['영업일자'].month)-1)//3 + 1,
        'dow':        int(base['요일']),
        'is_weekend': int(base['is_weekend']),
        'is_holiday': int(base['is_holiday']),
        'dom':        int(base['day_of_month']),
        'is_mstart':  int(base['is_month_start']),
        'is_mend':    int(base['is_month_end']),
    }
    return feats

def build_residual_feature_from_28(win28: pd.DataFrame, k: int) -> dict:
    last_date = pd.to_datetime(win28['영업일자'].iloc[-1])
    tgt_date  = last_date + timedelta(days=k+1)
    tgt_wd    = tgt_date.weekday()
    feats = build_weekly_feature_from_28(win28)
    feats.update(_weekday_specific_stats(win28, tgt_wd))
    feats.update({
        'tgt_wd': tgt_wd,
        'tgt_dom': tgt_date.day,
        'tgt_month': tgt_date.month,
        'tgt_is_weekend': int(tgt_wd>=5),
        'tgt_is_holiday': int((tgt_date in set(holidays.KR(years=[tgt_date.year])))),
    })
    return feats

# =========================================================
# 4) Windows + time holdout + launch masking
# =========================================================
def make_windows(df: pd.DataFrame):
    rows_weekX, rows_ySum, rows_y7, rows_meta = [], [], [], []
    for menu, g in tqdm(df.groupby('영업장명_메뉴명')):
        g = g.sort_values('영업일자').reset_index(drop=True)
        launch = launch_map.get(menu, g['영업일자'].min())
        for i_end in range(LOOKBACK, len(g)-PREDICT+1):
            xw = g.iloc[i_end-LOOKBACK:i_end].copy()
            if xw['영업일자'].min() < launch:
                continue
            yw = g.iloc[i_end:i_end+PREDICT]
            rows_weekX.append(build_weekly_feature_from_28(xw))
            rows_ySum.append(yw['매출수량'].sum())
            rows_y7.append(yw['매출수량'].values.astype(float))
            rows_meta.append({
                '영업장명_메뉴명': menu,
                '기준일자': xw['영업일자'].iloc[-1],
                'next_start': yw['영업일자'].iloc[0],
                'next_end':   yw['영업일자'].iloc[-1],
            })
    Xw = pd.DataFrame(rows_weekX)
    ySum = np.array(rows_ySum, float)
    y7   = np.vstack(rows_y7) if rows_y7 else np.zeros((0,7))
    meta = pd.DataFrame(rows_meta)
    return Xw, ySum, y7, meta

Xw_all, ySum_all, y7_all, meta_all = make_windows(train_df)

is_val = (meta_all['기준일자'] == VAL_INPUT_END)
Xw_tr, Xw_va = Xw_all[~is_val], Xw_all[ is_val]
yS_tr, yS_va = ySum_all[~is_val], ySum_all[ is_val]
y7_tr, y7_va = y7_all[~is_val], y7_all[ is_val]
meta_tr, meta_va = meta_all[~is_val].reset_index(drop=True), meta_all[is_val].reset_index(drop=True)

print("train windows:", Xw_tr.shape, "val windows:", Xw_va.shape)

# =========================================================
# 5) Weekday share (학습셋만)
# =========================================================
ALPHA_SMOOTH = 1.0
def compute_menu_weekday_share(meta_df, y7_array):
    share_sum, cnt = {}, {}
    for i in range(len(meta_df)):
        menu = meta_df.loc[i,'영업장명_메뉴명']
        y7   = y7_array[i]
        S    = y7.sum()
        w    = (y7 + ALPHA_SMOOTH) / (S + 7*ALPHA_SMOOTH) if S>0 else np.ones(7)/7
        share_sum[menu] = share_sum.get(menu, np.zeros(7))+w
        cnt[menu]       = cnt.get(menu,0)+1
    menu_share = {m: share_sum[m]/cnt[m] for m in share_sum}
    global_share = np.mean(np.stack(list(menu_share.values())), axis=0) if menu_share else np.ones(7)/7
    return menu_share, global_share

menu_share, global_share = compute_menu_weekday_share(meta_tr, y7_tr)

# =========================================================
# 6) Weekly sum models (CatBoost + LightGBM)
# =========================================================
weekly_cat = CatBoostRegressor(
    depth=8, learning_rate=0.05, iterations=4000,
    loss_function='RMSE', eval_metric='RMSE',
    random_seed=SEED, od_type='Iter', od_wait=200,
    verbose=False
)
weekly_lgbm = LGBMRegressor(
    n_estimators=1200, learning_rate=0.05, num_leaves=63,
    subsample=0.9, colsample_bytree=0.9, random_state=SEED
)

weekly_cat.fit(Xw_tr, yS_tr, eval_set=(Xw_va, yS_va), verbose=False)
weekly_lgbm.fit(Xw_tr, yS_tr)

predS_va_c = weekly_cat.predict(Xw_va)
predS_va_l = weekly_lgbm.predict(Xw_va)
predS_va   = WEEKLY_BLEND['cat']*predS_va_c + WEEKLY_BLEND['lgbm']*predS_va_l

print(f"[Weekly] RMSE(CAT)={mean_squared_error(yS_va, predS_va_c, squared=False):.3f}  "
      f"RMSE(LGBM)={mean_squared_error(yS_va, predS_va_l, squared=False):.3f}  "
      f"RMSE(ENS)={mean_squared_error(yS_va, predS_va, squared=False):.3f}")

# =========================================================
# 7) Residual models by day-index (CatBoost + LightGBM)
#    target r_k = y_k - (S_true * w(menu)[wd_k]), 실제 0 제외
# =========================================================
def build_residual_train_table(df_all: pd.DataFrame, meta_df, y7_array):
    rows_feat, rows_tgt, rows_day = [], [], []
    for i in range(len(meta_df)):
        menu   = meta_df.loc[i,'영업장명_메뉴명']
        end    = meta_df.loc[i,'기준일자']
        g = df_all[df_all['영업장명_메뉴명']==menu].sort_values('영업일자')
        win28 = g[g['영업일자']<=end].tail(LOOKBACK).copy()
        if len(win28)<LOOKBACK: 
            continue
        S_true = y7_array[i].sum()
        for k in range(7):
            wd_k = (pd.to_datetime(end) + timedelta(days=k+1)).weekday()
            base = S_true * menu_share.get(menu, global_share)[wd_k]
            yk   = y7_array[i, k]
            if yk <= 0:      # 실제 0 제외
                continue
            feats = build_residual_feature_from_28(win28, k)
            rows_feat.append(feats)
            rows_tgt.append(yk - base)
            rows_day.append(k)
    Xr = pd.DataFrame(rows_feat)
    yr = np.array(rows_tgt, float)
    day_idx = np.array(rows_day, int)
    return Xr, yr, day_idx

Xr_tr, yr_tr, d_tr = build_residual_train_table(train_df, meta_tr, y7_tr)
print("Residual train shape:", Xr_tr.shape, yr_tr.shape)

resid_models_cat, resid_models_l = [], []
for k in range(7):
    mask = (d_tr==k)
    Xk, yk = Xr_tr[mask], yr_tr[mask]
    if len(Xk)==0:
        resid_models_cat.append(None); resid_models_l.append(None); continue
    mc = CatBoostRegressor(
        depth=8, learning_rate=0.05, iterations=3000,
        loss_function='RMSE', eval_metric='RMSE',
        random_seed=SEED+k, od_type='Iter', od_wait=200,
        verbose=False
    )
    ml = LGBMRegressor(
        n_estimators=900, learning_rate=0.05, num_leaves=63,
        subsample=0.9, colsample_bytree=0.9, random_state=SEED+k
    )
    mc.fit(Xk, yk, verbose=False)
    ml.fit(Xk, yk)
    resid_models_cat.append(mc); resid_models_l.append(ml)

def eval_residual_on_val():
    preds, targs = [], []
    for i in range(len(meta_va)):
        menu = meta_va.loc[i,'영업장명_메뉴명']
        end  = meta_va.loc[i,'기준일자']
        xw = Xw_va.iloc[[i]]
        S_hat = (WEEKLY_BLEND['cat']*weekly_cat.predict(xw) +
                 WEEKLY_BLEND['lgbm']*weekly_lgbm.predict(xw))[0]
        g = train_df[train_df['영업장명_메뉴명']==menu].sort_values('영업일자')
        win28 = g[g['영업일자']<=end].tail(LOOKBACK).copy()
        if len(win28)<LOOKBACK: 
            continue
        w = menu_share.get(menu, global_share)
        y_rec = []
        for k in range(7):
            wd_k = (pd.to_datetime(end)+timedelta(days=k+1)).weekday()
            base = S_hat * w[wd_k]
            feats = pd.DataFrame([build_residual_feature_from_28(win28, k)])
            rc = resid_models_cat[k].predict(feats)[0] if resid_models_cat[k] else 0.0
            rl = resid_models_l[k].predict(feats)[0]   if resid_models_l[k]   else 0.0
            r_hat = RESID_BLEND['cat']*rc + RESID_BLEND['lgbm']*rl
            y_rec.append(base + r_hat)
        y_rec = np.array(y_rec, float)
        s = y_rec.sum()
        if s>0: y_rec *= (S_hat/s)
        preds.append(y_rec); targs.append(y7_va[i])
    if len(preds)==0: return
    preds = np.vstack(preds); targs = np.vstack(targs)
    print(f"[VAL] SMAPE(excl 0): {smape_excl_zero(targs.reshape(-1), preds.reshape(-1)):.3f}")
eval_residual_on_val()

# =========================================================
# 8) 분석 산출물 (클리핑/패턴)
# =========================================================
def load_analysis_outputs(analysis_dir=ANALYSIS_DIR):
    rules_map = {}
    rules_path = os.path.join(analysis_dir, "menu_summary.csv")
    if os.path.exists(rules_path):
        rules = pd.read_csv(rules_path)
        if 'min_clip' not in rules.columns:
            rules['min_clip'] = rules.get('min_clip_p10_nonzero', pd.Series(0, index=rules.index)).fillna(0)
        if 'max_clip' not in rules.columns:
            rules['max_clip'] = rules.get('p99', pd.Series(np.inf, index=rules.index)).fillna(np.inf)
        for _, r in rules.iterrows():
            rules_map[r['영업장명_메뉴명']] = (float(r['min_clip']), float(r['max_clip']))
    weekday_mult_map, month_mult_map = {}, {}
    pat_path = os.path.join(analysis_dir, "pattern_summary.csv")
    if os.path.exists(pat_path):
        pat = pd.read_csv(pat_path)
        for _, r in pat.iterrows():
            m = r['영업장명_메뉴명']
            wd = parse_list_str(r.get('weekday_multipliers', None))
            mo = parse_list_str(r.get('month_multipliers', None))
            if isinstance(wd, np.ndarray) and wd.size==7: weekday_mult_map[m] = wd
            if isinstance(mo, np.ndarray) and mo.size>=12: month_mult_map[m] = mo[:12]
    return rules_map, weekday_mult_map, month_mult_map

rules_map, weekday_mult_map, month_mult_map = load_analysis_outputs()

def apply_seasonality(menu, dates7, y):
    y = y.astype(float).copy()
    wd_mult = weekday_mult_map.get(menu)
    mo_mult = month_mult_map.get(menu)
    if wd_mult is None and mo_mult is None:
        return y
    for i, d in enumerate(dates7):
        mul = 1.0
        if wd_mult is not None: mul *= wd_mult[d.weekday()]
        if mo_mult is not None: mul *= mo_mult[d.month-1]
        y[i] *= (1.0 + SEASON_SOFT*(mul-1.0))
    return y

# =========================================================
# 9) 테스트 예측
# =========================================================
def predict_menu_next7(last28: pd.DataFrame, menu: str, end_date: pd.Timestamp):
    xw = pd.DataFrame([build_weekly_feature_from_28(last28)])
    S_hat = (WEEKLY_BLEND['cat']*weekly_cat.predict(xw) +
             WEEKLY_BLEND['lgbm']*weekly_lgbm.predict(xw))[0]
    w = menu_share.get(menu, global_share)
    y = []
    dates7 = [end_date + timedelta(days=i+1) for i in range(7)]
    for k in range(7):
        wd_k = dates7[k].weekday()
        base = S_hat * w[wd_k]
        feats = pd.DataFrame([build_residual_feature_from_28(last28, k)])
        rc = resid_models_cat[k].predict(feats)[0] if resid_models_cat[k] else 0.0
        rl = resid_models_l[k].predict(feats)[0]   if resid_models_l[k]   else 0.0
        r_hat = RESID_BLEND['cat']*rc + RESID_BLEND['lgbm']*rl
        y.append(base + r_hat)
    y = np.array(y, float)
    y = apply_seasonality(menu, dates7, y)
    s = y.sum()
    if s>0: y *= (S_hat/s)
    mn, mx = rules_map.get(menu, (0.0, np.inf))
    y = np.clip(y, mn, mx)
    return dates7, y

def convert_to_submission_format(pred_df: pd.DataFrame, sample_submission: pd.DataFrame):
    pred_df = pred_df.copy()
    pred_df['영업일자'] = pred_df['영업일자'].astype(str)
    pred_df['영업장명_메뉴명'] = pred_df['영업장명_메뉴명'].astype(str)
    out = sample_submission.copy()
    out['영업일자'] = out['영업일자'].astype(str)
    key2val = dict(zip(zip(pred_df['영업일자'], pred_df['영업장명_메뉴명']), pred_df['매출수량']))
    hit=0; tot=0
    for i in out.index:
        d = out.at[i,'영업일자']
        for col in out.columns[1:]:
            tot += 1
            v = key2val.get((d, col), 0.0)
            out.at[i, col] = v
            if v!=0: hit += 1
    print(f"🔗 매칭된 (날짜,메뉴): {hit}/{tot} = {hit/tot:.2%}")
    return out

sample_submission = pd.read_csv(SAMPLE_SUB)
submission_rows = []
for fname in sorted(os.listdir(TEST_DIR)):
    if not fname.endswith(".csv"): continue
    df_t = pd.read_csv(os.path.join(TEST_DIR, fname))
    df_t = add_time_features(df_t)
    prefix = re.search(r'(TEST_\d+)', fname).group(1)

    for menu, g in df_t.groupby('영업장명_메뉴명'):
        g = g.sort_values('영업일자').reset_index(drop=True)
        if len(g) < LOOKBACK:
            end_date = pd.to_datetime(g['영업일자'].iloc[-1])
            dates7 = [end_date + timedelta(days=i+1) for i in range(7)]
            y = np.zeros(7, float)
        else:
            last28 = g.tail(LOOKBACK).copy()
            end_date = pd.to_datetime(last28['영업일자'].iloc[-1])
            dates7, y = predict_menu_next7(last28, menu, end_date)

        for k in range(7):
            label_date = f"{prefix}+{k+1}일"
            submission_rows.append({
                "영업일자": label_date,
                "영업장명_메뉴명": menu,
                "매출수량": float(max(0.0, y[k]))
            })

full_pred_df = pd.DataFrame(submission_rows)
submission_df = convert_to_submission_format(full_pred_df, sample_submission)
submission_df.to_csv("baseline_submission.csv", index=False, encoding="utf-8-sig")
print("✅ Saved baseline_submission.csv")