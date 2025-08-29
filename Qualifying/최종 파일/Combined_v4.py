
# ===================== TRAIN: LGBM Daily Direct (No-Leak) + EB + Momentum + Alpha-Schedule Sweep =====================
import os, json
import numpy as np
import pandas as pd
from pathlib import Path
import lightgbm as lgb
import holidays

# ------------ 설정 ------------
CSV_PATH    = "train.csv"  # 데이터 경로
RANDOM_SEED = 42
SAVE_FILES  = True
RUN_TUNER   = False   # (미사용 플래그; 자리만 유지)

DATE_COL   = '영업일자'
TARGET_COL = '매출수량'
KEY_COLS   = ['영업장명','메뉴명']

# 저장 디렉토리(제출 스크립트와 호환)
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 전역 LGBM 하이퍼(기본값)
GLOBAL_PARAMS_OVERRIDES = {'num_leaves': 127, 'min_data_in_leaf': 120, 'learning_rate': 0.035}

# 긴 호라이즌(h>=5) 규제 강화
USE_HORIZON_REG = True
HORIZON_REG_PARAMS = {'num_leaves': 96, 'min_data_in_leaf': 160, 'learning_rate': 0.03,
                      'subsample': 0.85, 'colsample_bytree': 0.75}

# SMAPE-유사 가중(작은 y에 더 큰 가중)
USE_SMAPE_LIKE_WEIGHT = True
SMAPE_GAMMA = 0.7  # 0.5~1.0

# (롤백) 퀀타일/커널 OFF
USE_QUANTILE_ENSEMBLE = False

os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
os.environ['PYTHONWARNINGS'] = 'ignore'


# ───────────── 메트릭 ─────────────
def smape_excl_zero_clip1(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yp = np.clip(yp, 1, None)  # 예측 최소 1
    mask = np.isfinite(yt) & np.isfinite(yp) & (yt != 0)
    if not np.any(mask):
        return np.nan
    yt, yp = yt[mask], yp[mask]
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    val = np.where(denom == 0, 0.0, np.abs(yt - yp) / denom)
    return float(np.mean(val) * 100.0)

def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


# ───────────── 데이터 로드 & 패널 ─────────────
def load_train(path):
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    # 키 컬럼 복구
    if not all(k in df.columns for k in KEY_COLS):
        pair = df['영업장명_메뉴명'].astype(str).str.split('_', n=1, expand=True)
        df[KEY_COLS] = pair
    return df[[DATE_COL] + KEY_COLS + [TARGET_COL]].copy()

def complete_daily_panel(df_in):
    out = []
    for keys, g in df_in.groupby(KEY_COLS, sort=False):
        dr = pd.date_range(g[DATE_COL].min(), g[DATE_COL].max(), freq='D')
        re = g.set_index(DATE_COL).reindex(dr)
        re.index.name = DATE_COL
        re[list(KEY_COLS)] = keys
        re[TARGET_COL] = re[TARGET_COL].fillna(0)
        out.append(re.reset_index())
    return pd.concat(out, ignore_index=True)

train_data = load_train(CSV_PATH)
df_daily   = complete_daily_panel(train_data).sort_values(KEY_COLS + [DATE_COL]).reset_index(drop=True)

# ───────────── 공휴일 ─────────────
years = df_daily[DATE_COL].dt.year.unique().tolist()
holiday_set = set(holidays.KR(years=years).keys())


# ───────────── 피처 ─────────────
def _season(m):
    return '봄' if m in [3,4,5] else ('여름' if m in [6,7,8] else ('가을' if m in [9,10,11] else '겨울'))

def add_daily_feats(df_in: pd.DataFrame) -> pd.DataFrame:
    d = df_in.copy()
    d['년'] = d[DATE_COL].dt.year
    d['월'] = d[DATE_COL].dt.month
    d['일'] = d[DATE_COL].dt.day
    d['요일'] = d[DATE_COL].dt.dayofweek
    d['주'] = d[DATE_COL].dt.isocalendar().week.astype(int)
    d['공휴일여부'] = d[DATE_COL].dt.date.astype(object).isin(holiday_set).astype(int)
    d['휴가철'] = d['월'].isin([7,8,12,1,2]).astype(int)
    d['계절'] = d['월'].apply(_season)
    d['is_weekend'] = (d['요일'] >= 5).astype(int)
    d['is_month_end'] = d[DATE_COL].dt.is_month_end.astype(int)
    d['is_month_start'] = d[DATE_COL].dt.is_month_start.astype(int)
    d['week_of_month'] = ((d['일']-1)//7 + 1).astype(int)
    # cyclic
    d['dow_sin'] = np.sin(2*np.pi*(d['요일']/7))
    d['dow_cos'] = np.cos(2*np.pi*(d['요일']/7))
    d['mon_sin'] = np.sin(2*np.pi*((d['월']-1)/12))
    d['mon_cos'] = np.cos(2*np.pi*((d['월']-1)/12))
    # pair id
    d['영업장명_메뉴명'] = d['영업장명'] + '_' + d['메뉴명']

    # lags
    for i in range(1, 15):
        d[f'd_lag_{i}'] = d.groupby(KEY_COLS, sort=False)[TARGET_COL].shift(i)
    for k in range(1, 5):
        d[f'd_lag_same_day_{k}'] = d.groupby(KEY_COLS, sort=False)[TARGET_COL].shift(7*k)

    d['week_end'] = d[DATE_COL].dt.to_period('W-SUN').dt.end_time.dt.floor('D')

    # rolling stats (shifted by 1 with temporary 'shift')
    d['shift'] = d.groupby(KEY_COLS, sort=False)[TARGET_COL].shift(1)
    grp = d.groupby(KEY_COLS, sort=False)['shift']
    d['rolling_mean_7']  = grp.transform(lambda x: x.rolling(7, 1).mean())
    d['rolling_std_7']   = grp.transform(lambda x: x.rolling(7, 1).std())
    d['rolling_mean_14'] = grp.transform(lambda x: x.rolling(14, 1).mean())
    d['rolling_std_14']  = grp.transform(lambda x: x.rolling(14, 1).std())
    d['rolling_mean_28'] = grp.transform(lambda x: x.rolling(28, 1).mean())
    d['rolling_std_28']  = grp.transform(lambda x: x.rolling(28, 1).std())
    # momentum/ratio
    eps = 1e-6
    d['ratio_7_28']  = (d['rolling_mean_7']  / (d['rolling_mean_28'] + eps)).fillna(0)
    d['ratio_14_28'] = (d['rolling_mean_14'] / (d['rolling_mean_28'] + eps)).fillna(0)
    d['delta_7_28']  = (d['rolling_mean_7'] - d['rolling_mean_28']).fillna(0)
    # overall min/max 28
    d['overall_min_28'] = grp.transform(lambda x: x.rolling(28, 1).min()).fillna(0)
    d['overall_max_28'] = grp.transform(lambda x: x.rolling(28, 1).max()).fillna(0)
    # 동일 요일 min/max proxy
    same = [f'd_lag_same_day_{i}' for i in range(1, 5)]
    d['dow_min'] = d[same].min(axis=1).fillna(0)
    d['dow_max'] = d[same].max(axis=1).fillna(0)

    d = d.drop(columns=['shift'])
    return d


# ───────────── 검증블록(외부 평가; 건드리면 안 됨) ─────────────
max_date = df_daily[DATE_COL].max()
val_block_start = max_date - pd.Timedelta(days=34)          # 28 + 7 - 1
val_input_start = val_block_start
val_input_end   = max_date - pd.Timedelta(days=7)
val_target_start = val_input_end + pd.Timedelta(days=1)
val_target_end   = max_date

train_df = df_daily[df_daily[DATE_COL] < val_block_start].copy()
hist_28  = df_daily[(df_daily[DATE_COL] >= val_input_start) & (df_daily[DATE_COL] <= val_input_end)].copy()

print(f"[Split] train_max={train_df[DATE_COL].max().date()}  val_in=({val_input_start.date()}~{val_input_end.date()})  val_tar=({val_target_start.date()}~{val_target_end.date()})")


# ───────────── Direct horizon frame ─────────────
def build_direct_horizon_frame_lgbm(df_base, max_h=7):
    base = df_base.sort_values(KEY_COLS + [DATE_COL]).copy()
    out = {}
    for h in range(1, max_h+1):
        tmp = base.copy()
        tmp[f'y_h{h}'] = tmp.groupby(KEY_COLS, sort=False)[TARGET_COL].shift(-h)
        td = tmp[DATE_COL] + pd.Timedelta(days=h)
        tmp[f'dow_h{h}']    = td.dt.dayofweek.astype(int)
        tmp[f'month_h{h}']  = td.dt.month.astype(int)
        tmp[f'holiday_h{h}'] = td.dt.date.astype(object).isin(holiday_set).astype(int)
        tmp[f'season_h{h}']  = tmp[f'month_h{h}'].apply(_season)
        tmp = tmp.dropna(subset=[f'y_h{h}']).copy()
        out[h] = tmp
    return out


# ───────────── LGBM Direct (No-Leak Early Stopping) ─────────────
def train_daily_lgbm_direct(df_daily_all,
                            train_df_only,
                            val_input_end_for_infer,
                            val_target_start_for_eval,
                            val_target_end_for_eval,
                            max_h=7,
                            random_seed=42,
                            save_models=True,
                            params_overrides=None,
                            objective='l1',
                            use_log1p=True,
                            use_recency_weights=True,
                            half_life_days=84,
                            weight_floor=0.30,
                            internal_eval_days=14):
    """
    - Early stopping은 'train_df_only' 내부에서만 수행 (누수 차단).
    - 검증 7일 예측은 별도로 'val_input_end_for_infer' 기준으로 생성.
    """
    base_full = add_daily_feats(df_daily_all)       # 전체로 만들어도, 마스킹으로 경계 보장
    frames    = build_direct_horizon_frame_lgbm(base_full, max_h=max_h)

    base_params = dict(objective=objective, learning_rate=0.05, n_estimators=20000,
                       num_leaves=255, min_data_in_leaf=50,
                       subsample=0.8, colsample_bytree=0.8,
                       reg_alpha=0.0, reg_lambda=0.0)
    if params_overrides:
        base_params.update(params_overrides)

    models = {}
    preds_long = []
    smape_by_h = {}
    feat_map = {}

    # 내부 평가 앵커(훈련 내부 마지막 날)
    train_eval_end = train_df_only[DATE_COL].max()
    eval_start = train_eval_end - pd.Timedelta(days=internal_eval_days - 1)

    for h in range(1, max_h+1):
        dfh = frames[h]

        # ---- 마스크 정의 (모두 훈련 내부 기준)
        tr_mask = (dfh[DATE_COL] <= (train_eval_end - pd.Timedelta(days=h))) & (dfh[DATE_COL] < val_input_start)
        ev_mask = (dfh[DATE_COL] >= eval_start) & (dfh[DATE_COL] <= (train_eval_end - pd.Timedelta(days=h)))

        train_h = dfh[tr_mask].copy()
        eval_h  = dfh[ev_mask].copy()

        # ---- 피처 선택
        drop = [DATE_COL, TARGET_COL] + KEY_COLS
        feat = [c for c in dfh.columns
                if c not in drop and not c.startswith('y_h') and not c.startswith('date_h') and not c.endswith('_target')]
        feat = [c for c in feat if not np.issubdtype(dfh[c].dtype, np.datetime64)]
        future = [f'dow_h{h}', f'month_h{h}', f'holiday_h{h}', f'season_h{h}']
        feat = [c for c in feat if not any(c.endswith(f'_h{k}') for k in range(1, max_h+1))] + future
        for idc in KEY_COLS + ['영업장명_메뉴명']:
            if idc in dfh.columns and idc not in feat:
                feat.append(idc)

        X_tr = train_h[feat].copy()
        X_ev = eval_h[feat].copy()
        y_tr = train_h[f'y_h{h}'].astype(float).values
        y_ev = eval_h[f'y_h{h}'].astype(float).values

        # ---- 타깃 변환
        if objective.lower() == 'poisson':
            y_tr_t = np.clip(y_tr, 0, None)
            y_ev_t = np.clip(y_ev, 0, None)
            inv = lambda x: x
        else:
            if use_log1p:
                y_tr_t = np.log1p(np.clip(y_tr, 0, None))
                y_ev_t = np.log1p(np.clip(y_ev, 0, None))
                inv = lambda x: np.maximum(0.0, np.expm1(x))
            else:
                y_tr_t = y_tr
                y_ev_t = y_ev
                inv = lambda x: x

        # ---- 범주형
        cat = [c for c in feat if (X_tr[c].dtype == 'object') or ('season' in c)]
        for cc in set(cat + KEY_COLS + ['영업장명_메뉴명']):
            if cc in X_tr.columns: X_tr[cc] = X_tr[cc].astype('category')
            if cc in X_ev.columns: X_ev[cc] = X_ev[cc].astype('category')
        cat = [c for c in (set(cat) | set(KEY_COLS) | {'영업장명_메뉴명'}) if c in X_tr.columns]

        # ---- 가중치 (훈련 내부 기준)
        if use_recency_weights:
            age = (train_eval_end - train_h[DATE_COL]).dt.days.clip(lower=0).astype(float).values
            decay = 0.5 ** (age / float(half_life_days))
            w_tr = weight_floor + (1.0 - weight_floor) * decay
        else:
            w_tr = np.ones_like(y_tr, dtype=float)
        if USE_SMAPE_LIKE_WEIGHT:
            y_pos = np.maximum(2.0, y_tr)  # 너무 작은 y에 과도한 가중 방지
            size_w = 1.0 / (y_pos ** float(SMAPE_GAMMA))
            w_tr *= size_w
        w_tr = w_tr / np.mean(w_tr)

        # ---- 파라미터/학습
        params = dict(base_params)
        params['random_state'] = random_seed + h
        if USE_HORIZON_REG and h >= 5:
            params.update(HORIZON_REG_PARAMS)
        eval_metric = 'l1'  # 내부 ES 용도

        m = lgb.LGBMRegressor(**params)
        m.fit(
            X_tr, y_tr_t,
            sample_weight=w_tr,
            categorical_feature=cat,
            eval_set=[(X_ev, y_ev_t)],
            eval_metric=eval_metric,
            callbacks=[lgb.early_stopping(400), lgb.log_evaluation(200)]
        )
        models[h] = (m, feat, cat)
        feat_map[h] = feat

        # ---- 내부 eval 성능(참고)
        p_ev = inv(m.predict(X_ev, num_iteration=m.best_iteration_))
        p_ev = np.clip(p_ev, 0, None)
        sm_h_internal = smape_excl_zero_clip1(y_ev, p_ev)
        smape_by_h[h] = sm_h_internal
        print(f"[LGBM H{h}] best_iter={m.best_iteration_:>4} | INTERNAL val_SMAPE={sm_h_internal:6.2f} (n_tr={len(X_tr):,}, n_ev={len(X_ev):,})")

        if save_models:
            m.booster_.save_model(str(MODEL_DIR / f"daily_lgbm_direct_h{h}.txt"))

        # ---- (별도) 검증 7일용 추론: base_date == val_input_end
        inf_mask = (dfh[DATE_COL] == val_input_end_for_infer)
        infer_h = dfh[inf_mask].copy()
        if not infer_h.empty:
            X_inf = infer_h[feat].copy()
            for cc in cat:
                if cc in X_inf.columns:
                    X_inf[cc] = X_inf[cc].astype('category')
            p = inv(m.predict(X_inf, num_iteration=m.best_iteration_))
            p = np.clip(p, 0, None)
            preds_long.append(pd.DataFrame({
                '영업장명_메뉴명': (infer_h['영업장명'] + '_' + infer_h['메뉴명']).values,
                DATE_COL: val_target_start_for_eval + pd.Timedelta(days=h-1),
                'pred': p
            }))

    # 피처 맵 저장
    with open(MODEL_DIR / "daily_features_by_h.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in feat_map.items()}, f, ensure_ascii=False, indent=2)

    # 검증 7일(pred_7) & 통합 SMAPE
    pred_df = pd.concat(preds_long, ignore_index=True) if preds_long else pd.DataFrame(columns=['영업장명_메뉴명', DATE_COL, 'pred'])
    val_true = (
        df_daily_all[(df_daily_all[DATE_COL] >= val_target_start_for_eval) & (df_daily_all[DATE_COL] <= val_target_end_for_eval)]
        .assign(영업장명_메뉴명=lambda x: x['영업장명'] + '_' + x['메뉴명'])
        [[DATE_COL, '영업장명_메뉴명', TARGET_COL]]
    )
    eval_join = val_true.merge(pred_df, on=[DATE_COL, '영업장명_메뉴명'], how='left').fillna({'pred': 0})
    sm_total = smape_excl_zero_clip1(eval_join[TARGET_COL].values, eval_join['pred'].values)

    print("\n[INTERNAL H-wise SMAPE]", {h: round(v, 2) for h, v in smape_by_h.items()})
    print(f"[LGBM DAILY DIRECT] (validation inference) 7일 통합 SMAPE: {sm_total:.3f}")

    # 메타 저장(제출용)
    meta = {
        "use_log1p": True if objective.lower()!='poisson' else False,
        "objective": objective,
        "random_seed": random_seed,
        "global_params_overrides": GLOBAL_PARAMS_OVERRIDES,
        "horizon_reg": HORIZON_REG_PARAMS if USE_HORIZON_REG else None,
    }
    with open(MODEL_DIR / "direct_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    return models, pred_df, eval_join


# ───────────── Direct 실행 ─────────────
lgbm_daily_models, lgbm_daily_pred_7, lgbm_daily_eval = train_daily_lgbm_direct(
    df_daily_all=df_daily,
    train_df_only=train_df,
    val_input_end_for_infer=val_input_end,
    val_target_start_for_eval=val_target_start,
    val_target_end_for_eval=val_target_end,
    max_h=7,
    random_seed=RANDOM_SEED,
    save_models=SAVE_FILES,
    params_overrides=GLOBAL_PARAMS_OVERRIDES,
    objective='l1',
    use_log1p=True,
    use_recency_weights=True,
    half_life_days=84,
    weight_floor=0.30,
    internal_eval_days=14
)
if SAVE_FILES:
    lgbm_daily_pred_7.to_csv("val_last7_daily_lgbm_direct_predictions.csv", index=False)
    lgbm_daily_eval.to_csv("val_last7_daily_lgbm_direct_eval_join.csv", index=False)
    print("Saved: val_last7_daily_lgbm_direct_predictions.csv / val_last7_daily_lgbm_direct_eval_join.csv")


# ===================== 주간합 + 주간최대 LGBM 학습/저장 =====================
def build_weekly(df_in):
    wk = (df_in.set_index(DATE_COL)
              .groupby(KEY_COLS + [pd.Grouper(freq='W-SUN')])[TARGET_COL]
              .agg(['sum','max'])
              .reset_index().rename(columns={DATE_COL:'주차_끝일','sum':'주간합','max':'주간max'}))
    wk['주차_시작일'] = wk['주차_끝일'] - pd.to_timedelta(6, unit='D')
    wk['년'] = wk['주차_끝일'].dt.year
    wk['월'] = wk['주차_끝일'].dt.month
    wk['주'] = wk['주차_끝일'].dt.isocalendar().week.astype(int)
    wk['분기'] = ((wk['월'] - 1) // 3) + 1

    def week_hc(r):
        days = pd.date_range(r['주차_시작일'], r['주차_끝일'], freq='D')
        return sum(d.date() in holiday_set for d in days)
    wk['주_공휴일수'] = wk.apply(week_hc, axis=1)

    wk = wk.sort_values(KEY_COLS + ['주차_끝일']).copy()
    for i in range(1, 5):
        wk[f'w_lag_{i}'] = wk.groupby(KEY_COLS)['주간합'].shift(i)
        wk[f'w_max_lag_{i}'] = wk.groupby(KEY_COLS)['주간max'].shift(i)
    for w in [4, 8, 12, 26]:
        g = wk.groupby(KEY_COLS)['주간합']
        gm = wk.groupby(KEY_COLS)['주간max']
        wk[f'w_mean_{w}'] = g.transform(lambda x: x.rolling(w, 1).mean())
        wk[f'w_std_{w}']  = g.transform(lambda x: x.rolling(w, 1).std())
        wk[f'w_max_mean_{w}'] = gm.transform(lambda x: x.rolling(w, 1).mean())
    return wk

def week_feat_cols(wk):
    drop = set(KEY_COLS + ['주차_끝일', '주차_시작일', '주간합','주간max', 'next_week','next_week_max'])
    return [c for c in wk.columns if c not in drop]

def train_weekly_models_and_save(train_df, random_seed=42):
    wk_tr = build_weekly(train_df).copy()
    wk_tr['next_week']     = wk_tr.groupby(KEY_COLS)['주간합'].shift(-1)
    wk_tr['next_week_max'] = wk_tr.groupby(KEY_COLS)['주간max'].shift(-1)
    wk_tr = wk_tr.dropna(subset=['next_week','next_week_max']).copy()

    Xw = wk_tr[week_feat_cols(wk_tr)]
    y_sum = wk_tr['next_week'].astype(float).values
    y_max = wk_tr['next_week_max'].astype(float).values

    params = dict(objective='l1', n_estimators=4000, learning_rate=0.05,
                  num_leaves=255, min_data_in_leaf=50,
                  subsample=0.8, colsample_bytree=0.8)
    m_sum = lgb.LGBMRegressor(**params, random_state=random_seed+99)
    m_max = lgb.LGBMRegressor(**params, random_state=random_seed+199)
    m_sum.fit(Xw, y_sum)
    m_max.fit(Xw, y_max)

    # 저장
    m_sum.booster_.save_model(str(MODEL_DIR / "week_model.txt"))
    m_max.booster_.save_model(str(MODEL_DIR / "week_max_model.txt"))
    with open(MODEL_DIR / "week_features.json", "w", encoding="utf-8") as f:
        json.dump(week_feat_cols(wk_tr), f, ensure_ascii=False, indent=2)

train_weekly_models_and_save(train_df, random_seed=RANDOM_SEED)
print("[Saved] week_model.txt / week_max_model.txt / week_features.json")


# ================== EB 분배용 Prior 저장(메뉴명·요일 p0) ==================
def save_dow_prior_by_menu(long_df, path: Path):
    lf = long_df.copy()
    lf['dow'] = lf[DATE_COL].dt.dayofweek
    prior = lf.groupby(['메뉴명','dow'])[TARGET_COL].sum().reset_index()
    pt = prior.groupby('메뉴명')[TARGET_COL].transform('sum')
    prior['p0'] = np.where(pt>0, prior[TARGET_COL]/pt, 1/7.0)
    pmap = {(str(r['메뉴명']), int(r['dow'])): float(r['p0']) for _, r in prior.iterrows()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"menu_dow_p0": pmap}, f, ensure_ascii=False, indent=2)

save_dow_prior_by_menu(train_df, MODEL_DIR / "dow_prior_by_menu.json")
print("[Saved] dow_prior_by_menu.json")


# ================== α-스케줄 + Adaptive-EB 미니 스윕 (누수 無) ==================
def compute_momentum_map(hist_28_df, low=0.8, high=1.25, beta=0.5):
    mx = hist_28_df[DATE_COL].max()
    last7 = (hist_28_df[DATE_COL] > mx - pd.Timedelta(days=7))
    prev21 = (hist_28_df[DATE_COL] <= mx - pd.Timedelta(days=7)) & (hist_28_df[DATE_COL] > mx - pd.Timedelta(days=28))
    g_last = hist_28_df[last7].groupby(KEY_COLS)[TARGET_COL].mean()
    g_prev = hist_28_df[prev21].groupby(KEY_COLS)[TARGET_COL].mean()
    idx = g_last.index.union(g_prev.index)
    m = {}
    for k in idx:
        a = float(g_last.get(k, np.nan))
        b = float(g_prev.get(k, np.nan))
        if not np.isfinite(a): a = 0.0
        if not np.isfinite(b) or b <= 0: b = max(1e-6, a)
        r = np.clip(a/b, low, high)
        m[k] = float(r**beta)
    return {f"{k[0]}_{k[1]}": v for k,v in m.items()}

def make_dow_share_eb(hist_28_df, long_df, prior_level='메뉴명', m=30):
    lf = long_df.copy()
    lf['dow'] = lf[DATE_COL].dt.dayofweek
    prior = lf.groupby([prior_level,'dow'])[TARGET_COL].sum().reset_index()
    pt = prior.groupby([prior_level])[TARGET_COL].transform('sum')
    prior['p0'] = np.where(pt>0, prior[TARGET_COL]/pt, 1/7.0)
    p0 = {(r[prior_level], int(r['dow'])): float(r['p0']) for _, r in prior.iterrows()}

    h = hist_28_df.copy()
    h['dow'] = h[DATE_COL].dt.dayofweek
    c = h.groupby(KEY_COLS + ['dow'])[TARGET_COL].sum().reset_index()
    n = c.groupby(KEY_COLS)[TARGET_COL].transform('sum'); c['n']=n
    c['p0'] = c.apply(lambda r: p0.get((r['메뉴명'], int(r['dow'])), 1/7.0), axis=1)
    c['share'] = (c[TARGET_COL] + m*c['p0'])/(c['n']+m)
    c['영업장명_메뉴명']=c['영업장명']+'_'+c['메뉴명']
    return c[['영업장명_메뉴명','dow','share']]

def make_dow_share_eb_adaptive(hist_28_df, long_df, prior_level='메뉴명', m_base=50, adapt_lambda=0.5):
    lf = long_df.copy()
    lf['dow'] = lf[DATE_COL].dt.dayofweek
    prior = lf.groupby([prior_level,'dow'])[TARGET_COL].sum().reset_index()
    pt = prior.groupby([prior_level])[TARGET_COL].transform('sum')
    prior['p0'] = np.where(pt>0, prior[TARGET_COL]/pt, 1/7.0)
    p0 = {(r[prior_level], int(r['dow'])): float(r['p0']) for _, r in prior.iterrows()}

    h = hist_28_df.copy()
    h['dow'] = h[DATE_COL].dt.dayofweek
    cnt = (h.assign(pos=(h[TARGET_COL] > 0).astype(int))
             .groupby(KEY_COLS+['dow'])['pos'].sum().reset_index()
             .rename(columns={'pos':'cnt_pos'}))
    c = h.groupby(KEY_COLS+['dow'])[TARGET_COL].sum().reset_index().rename(columns={TARGET_COL:'sum_y'})
    c = c.merge(cnt, on=KEY_COLS+['dow'], how='left').fillna({'cnt_pos':0})
    c['m_eff'] = m_base * (1.0 + adapt_lambda * ((4 - c['cnt_pos']) / 4.0))
    n_key = h.groupby(KEY_COLS)[TARGET_COL].sum().rename('n_sum')
    c = c.merge(n_key, on=KEY_COLS, how='left')
    c['p0'] = c.apply(lambda r: p0.get((r['메뉴명'], int(r['dow'])), 1/7.0), axis=1)
    c['share'] = (c['sum_y'] + c['m_eff'] * c['p0']) / (c['n_sum'] + c['m_eff'])
    c['영업장명_메뉴명'] = c['영업장명'] + '_' + c['메뉴명']
    return c[['영업장명_메뉴명','dow','share']]

def align_and_smooth_daily_v2(pred_7_df, week_pred_df, hist_28_df, long_df,
                              alpha=0.6, alpha_seq=None,
                              clip_upper_scale=1.5,
                              eb_m=50, eb_adapt_lambda=0.0,
                              use_momentum=True, mom_beta=0.40, mom_clip=(0.8,1.25)):
    p = pred_7_df.copy()
    p['dow'] = p[DATE_COL].dt.dayofweek
    week_map = dict(zip(week_pred_df['영업장명_메뉴명'], week_pred_df['pred_week_sum']))

    if eb_adapt_lambda and eb_adapt_lambda > 0:
        share = make_dow_share_eb_adaptive(hist_28_df, long_df, prior_level='메뉴명', m_base=eb_m, adapt_lambda=eb_adapt_lambda)
    else:
        share = make_dow_share_eb(hist_28_df, long_df, prior_level='메뉴명', m=eb_m)
    share_map = {(r['영업장명_메뉴명'], int(r['dow'])): float(r['share']) for _, r in share.iterrows()}

    mom_map = compute_momentum_map(hist_28_df, low=mom_clip[0], high=mom_clip[1], beta=mom_beta) if use_momentum else {}

    h = hist_28_df.copy()
    h['dow'] = h[DATE_COL].dt.dayofweek
    dmin = h.groupby(['영업장명','메뉴명','dow'])[TARGET_COL].min().reset_index()
    dmax = h.groupby(['영업장명','메뉴명','dow'])[TARGET_COL].max().reset_index()
    dmin['영업장명_메뉴명'] = dmin['영업장명'] + '_' + dmin['메뉴명']
    dmax['영업장명_메뉴명'] = dmax['영업장명'] + '_' + dmax['메뉴명']
    min_map = {(r['영업장명_메뉴명'], int(r['dow'])): float(r[TARGET_COL]) for _, r in dmin.iterrows()}
    max_map = {(r['영업장명_메뉴명'], int(r['dow'])): float(r[TARGET_COL]) for _, r in dmax.iterrows()}
    omin = h.groupby(['영업장명','메뉴명'])[TARGET_COL].min().reset_index()
    omax = h.groupby(['영업장명','메뉴명'])[TARGET_COL].max().reset_index()
    omin['영업장명_메뉴명'] = omin['영업장명'] + '_' + omin['메뉴명']
    omax['영업장명_메뉴명'] = omax['영업장명'] + '_' + omax['메뉴명']
    omin_map = dict(zip(omin['영업장명_메뉴명'], omin[TARGET_COL]))
    omax_map = dict(zip(omax['영업장명_메뉴명'], omax[TARGET_COL]))

    out = []
    for key, g in p.groupby('영업장명_메뉴명'):
        g = g.sort_values(DATE_COL).copy().reset_index(drop=True)
        target_sum = float(week_map.get(key, g['pred'].sum()))
        if use_momentum:
            target_sum *= float(mom_map.get(key, 1.0))

        cur_sum = g['pred'].sum()
        g['pred_scaled'] = g['pred'] * (target_sum / cur_sum) if cur_sum > 0 else target_sum / 7.0

        blended = []
        for i in range(len(g)):
            a = (alpha_seq[i] if (alpha_seq is not None and len(alpha_seq) == 7) else alpha)
            dow_i = int(g.loc[i, 'dow'])
            sh = float(share_map.get((key, dow_i), 1/7.0))
            blended.append(a * float(g.loc[i, 'pred_scaled']) + (1 - a) * target_sum * sh)
        g['pred_blend'] = blended

        omin_v = max(1.0, float(omin_map.get(key, 0.0)))
        omax_v = float(omax_map.get(key, np.inf))
        safe = []
        for i in range(len(g)):
            dow = int(g.loc[i, 'dow'])
            dmin_v = max(1.0, float(min_map.get((key, dow), omin_v)))
            dmax_v = float(max_map.get((key, dow), omax_v))
            upper  = max(1.0, min(dmax_v * clip_upper_scale, omax_v * clip_upper_scale))
            safe.append(float(np.clip(g.loc[i, 'pred_blend'], dmin_v, upper)))
        g['pred_adj'] = safe

        diff = target_sum - g['pred_adj'].sum()
        g['pred_adj'] += diff / len(g)

        out.append(g)

    adj = pd.concat(out, ignore_index=True)
    return adj[['영업장명_메뉴명', DATE_COL, 'pred_adj']]

def make_alpha_seq(alpha0=0.55, slope=0.03):
    return [float(np.clip(alpha0 - slope*(h-1), 0.35, 0.70)) for h in range(1, 8)]

grid_alpha0 = [0.55, 0.52, 0.50]
grid_slope  = [0.00, 0.02, 0.04, 0.06]
grid_eb_adapt = [0.0, 0.5]

def train_weekly_lgbm_and_predict_next(train_df, hist_28_df, random_seed=42):
    wk_tr = build_weekly(train_df).copy()
    wk_tr['next_week'] = wk_tr.groupby(KEY_COLS)['주간합'].shift(-1)
    wk_tr = wk_tr.dropna(subset=['next_week']).copy()
    Xw, yw = wk_tr[week_feat_cols(wk_tr)], wk_tr['next_week'].astype(float).values
    m = lgb.LGBMRegressor(objective='l1', n_estimators=4000, learning_rate=0.05,
                          num_leaves=255, min_data_in_leaf=50,
                          subsample=0.8, colsample_bytree=0.8, random_state=random_seed+99)
    m.fit(Xw, yw)
    wk_cur = build_weekly(hist_28_df); last_we=(hist_28_df[DATE_COL].max().to_period('W-SUN').end_time).floor('D')
    cur=wk_cur[wk_cur['주차_끝일']==last_we].copy()
    if cur.empty: return pd.DataFrame(columns=['영업장명_메뉴명','pred_week_sum'])
    pred=np.clip(m.predict(cur[week_feat_cols(cur)]),0,None)
    cur['영업장명_메뉴명']=cur['영업장명']+'_'+cur['메뉴명']
    return cur[['영업장명_메뉴명']].assign(pred_week_sum=pred)

def sweep_alpha_schedule_and_adaptive_eb():
    val_true = (
        df_daily[(df_daily[DATE_COL] >= val_target_start) & (df_daily[DATE_COL] <= val_target_end)]
          .assign(영업장명_메뉴명=lambda x: x['영업장명'] + '_' + x['메뉴명'])
          [[DATE_COL, '영업장명_메뉴명', TARGET_COL]]
    )
    # 주간합 예측(검증 주)
    week_pred = train_weekly_lgbm_and_predict_next(train_df, hist_28, random_seed=RANDOM_SEED)

    best, logs = None, []
    for a0 in grid_alpha0:
        for sl in grid_slope:
            aseq = make_alpha_seq(a0, sl)
            for lam in grid_eb_adapt:
                adj = align_and_smooth_daily_v2(
                    lgbm_daily_pred_7, week_pred, hist_28, long_df=train_df,
                    alpha=0.5, alpha_seq=aseq,
                    clip_upper_scale=1.5,
                    eb_m=50, eb_adapt_lambda=lam,
                    use_momentum=True, mom_beta=0.40, mom_clip=(0.8,1.25)
                )
                ev = val_true.merge(adj.rename(columns={'pred_adj': 'pred'}),
                                    on=[DATE_COL, '영업장명_메뉴명'], how='left').fillna({'pred': 0})
                sm = smape_excl_zero_clip1(ev[TARGET_COL].values, ev['pred'].values)
                logs.append((a0, sl, lam, float(sm)))
                print(f"[SCHEDULE] alpha0={a0:.2f}, slope={sl:.2f}, eb_adapt={lam:.2f} → SMAPE={sm:.3f}")
                if (best is None) or (float(sm) < best[3]):
                    best = (a0, sl, lam, float(sm), adj)
    a0, sl, lam, sm, adj_best = best
    print(f"[BEST-SCHEDULE] alpha0={a0:.2f}, slope={sl:.2f}, eb_adapt={lam:.2f} → SMAPE={sm:.3f}")
    # 저장
    alpha_seq = [float(np.clip(a0 - sl*(h-1), 0.35, 0.70)) for h in range(1,8)]
    best_cfg = {
        "alpha0": a0, "slope": sl, "alpha_seq": alpha_seq,
        "eb_m": 50, "eb_adapt_lambda": lam,
        "clip_upper_scale": 1.5,
        "use_momentum": True, "mom_beta": 0.40, "mom_clip": [0.8, 1.25]
    }
    with open(MODEL_DIR / "alpha_schedule_adaptiveEB_best.json", "w", encoding="utf-8") as f:
        json.dump(best_cfg, f, ensure_ascii=False, indent=2)
    # 로그도 저장
    sched_df = pd.DataFrame(logs, columns=['alpha0','slope','eb_adapt','SMAPE'])
    sched_df.to_csv("alpha_schedule_adaptiveEB_sweep.csv", index=False)
    return a0, sl, lam, sm, adj_best, sched_df

# 실행 (스윕 + 저장)
a0, sl, lam, sm, adj_best, sched_df = sweep_alpha_schedule_and_adaptive_eb()

# 최종 평가/저장
eval_join_adj2 = (
    df_daily[(df_daily[DATE_COL] >= val_target_start) & (df_daily[DATE_COL] <= val_target_end)]
      .assign(영업장명_메뉴명=lambda x: x['영업장명'] + '_' + x['메뉴명'])
      [[DATE_COL, '영업장명_메뉴명', TARGET_COL]]
      .merge(adj_best.rename(columns={'pred_adj': 'pred'}), on=[DATE_COL, '영업장명_메뉴명'], how='left')
      .fillna({'pred': 0})
)
print(f"[FINAL-SCHEDULE] α0={a0:.2f}, slope={sl:.2f}, eb_adapt={lam:.2f} → 최종 SMAPE: {sm:.3f}")

if SAVE_FILES:
    adj_best.rename(columns={'pred_adj': 'pred'}).to_csv("val_last7_daily_lgbm_aligned_schedule_best.csv", index=False)
    eval_join_adj2.to_csv("val_last7_daily_lgbm_eval_join_schedule_best.csv", index=False)
    print("Saved: aligned_schedule_best / eval_join_schedule_best / schedule_sweep.csv")
    print("Saved models & artifacts to:", MODEL_DIR.resolve())
# ===================== END TRAIN =====================
