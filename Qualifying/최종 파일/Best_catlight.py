# =========================================================
# 0) Imports & Config
# =========================================================
import os, re, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from datetime import timedelta
from tqdm import tqdm
import holidays

import matplotlib.pyplot as plt

from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

SEED = 42
np.random.seed(SEED)

# Paths
TRAIN_PATH = "./train/train.csv"
TEST_DIR   = "./test"
SAMPLE_SUB = "./sample_submission.csv"

# Task setup
LOOKBACK = 28
PREDICT  = 7

# Seasonality softening
SEASON_SOFT = 0.8

# 스위치
USE_MENU_CATEGORY_IN_RESID = True      # 잔차/비율 모델에 카테고리 피처 사용
EXCLUDE_CATEGORIES = set()             # {"group","rent"} 등 제외시 "__UNK__"로 처리
RESID_LGBM_DROP_CATEGORICAL = True     # LGBM/Sklearn에 범주형 미사용(숫자만)
RATIO_ENABLE_MODEL = True              # True면 비율 Cat/LGBM 모델도 학습
WEEKLY_LOG_TARGET = False              # 주간합 타깃을 log1p로 학습할지 여부(기본 False)

# =========================================================
# 1) Utilities & Category map
# =========================================================
CATEGORY_DEFAULT = "__UNK__"
MENU_CATEGORY_MAP = {
  "group": ["(단체) 공깃밥","(단체) 생목살 김치전골 2.0","(단체) 은이버섯 갈비탕","(단체) 한우 우거지 국밥","(단체) 황태해장국 3/27까지","(단체)브런치주중 36,000","BBQ55(단체)","Conference L1","Conference L2","Conference L3","Conference M1","Conference M8","Conference M9","Convention Hall","Grand Ballroom","단체식 13000(신)","단체식 18000(신)","잔디그늘집 대여료 (12인석)","잔디그늘집 대여료 (6인석)","참이슬 (단체)","버드와이저(무제한)","스텔라(무제한)","카스 병(단체)","1인 수저세트","생수"],
  "bbq": ["(단체) 생목살 김치전골 2.0","(단체) 은이버섯 갈비탕","(화덕) 불고기 페퍼로니 반반피자","BBQ Platter","BBQ 고기추가","담하 한우 불고기","담하 한우 불고기 정식","돈목살 김치찌개 (밥포함)","본삼겹 (단품,실내)","삼겹살추가 (200g)","생목살 김치찌개","양갈비 (4ps)","오븐구이 윙과 킬바사소세지","왕갈비치킨","은이버섯 갈비탕","한상 삼겹구이 정식(2인) 소요시간 약 15~20분","한우 떡갈비 정식","더덕 한우 지짐","모둠 돈육구이(3인)","페스츄리 소시지","한우 (200g)","허브솔트","쌈야채세트","쌈장"],
  "stew_soup": ["(단체) 은이버섯 갈비탕","(단체) 황태해장국 3/27까지","(정식) 된장찌개","(후식) 된장찌개","돈목살 김치찌개 (밥포함)","돼지고기 김치찌개","들깨 양지탕","생목살 김치찌개","은이버섯 갈비탕","진사골 설렁탕","한우 미역국 정식","한우 차돌박이 된장찌개","황태해장국"],
  "rice": ["(단체) 한우 우거지 국밥","갑오징어 비빔밥","꼬막 비빔밥","새우 볶음밥","약 고추장 돌솥비빔밥","주먹밥 (2ea)","짜장밥","한우 우거지 국밥","햇반","(후식) 된장찌개","갱시기","짬뽕밥","공깃밥"],
  "brunch": ["(단체)브런치주중 36,000","미라시아 브런치 (패키지)","브런치 2인 패키지","브런치 4인 패키지","브런치(대인) 주말","브런치(대인) 주중","브런치(어린이)"],
  "pizza": ["(오븐) 하와이안 쉬림프 피자","(화덕) 불고기 페퍼로니 반반피자"],
  "noodle": ["(정식) 물냉면","(정식) 비빔냉면","(후식) 물냉면","(후식) 비빔냉면","라면사리","명태회 비빔냉면","봉평메밀 물냉면","새우튀김 우동","신라면","짜장면","짬뽕","까르보나라"],
  "snack food": ["떡볶이","로제 치즈떡볶이","마라샹궈","매콤 무뼈닭발&계란찜","병천순대","수제 등심 돈까스","꼬치어묵","어린이 돈까스","육개장 사발면","치즈 핫도그","치즈돈까스","칠리 치즈 프라이"],
  "salad": ["그릴드 비프 샐러드","시저 샐러드","콥 샐러드"],
  "platter": ["BBQ Platter","Cookie Platter","모둠 해산물 플래터","보일링 랍스타 플래터","보일링 랍스타 플래터(덜매운맛)"],
  "addons": ["BBQ 고기추가","공깃밥(추가)","라면사리","메밀면 사리","빵 추가 (1인)","삼겹살추가 (200g)","샷 추가","야채추가","잔디그늘집 의자 추가","파스타면 추가(150g)","AUS (200g)"],
  "beer": ["Cass Beer","버드와이저(무제한)","스텔라(무제한)","카스","카스 병(단체)","테라","하이네켄(생)"],
  "dessert": ["Cookie Platter","구슬아이스크림","단호박 식혜","메밀미숫가루","찹쌀식혜","현미뻥스크림"],
  "rent": ["G-Charge(3)","Open Food","대여료 30,000원","대여료 60,000원","대여료 90,000원","룸 이용료","오픈푸드","잔디그늘집 대여료 (12인석)","잔디그늘집 대여료 (6인석)","잔디그늘집 의자 추가"],
  "wine": ["Gls.Sileni","Gls.미션 서드","글라스와인 (레드)","미션 서드 카베르네 쉬라"],
  "coffee": ["Regular Coffee","아메리카노","아메리카노 HOT","아메리카노 ICE","아메리카노(HOT)","아메리카노(ICE)","카페라떼 ICE","카페라떼(HOT)","카페라떼(ICE)"],
  "seafood": ["갑오징어 비빔밥","꼬막 비빔밥","모둠 해산물 플래터","보일링 랍스타 플래터","보일링 랍스타 플래터(덜매운맛)","새우 볶음밥","새우튀김 우동","해산물 토마토 리조또","해산물 토마토 스튜 파스타","해산물 토마토 스파게티","해물파전","골뱅이무침"],
  "makgeolli": ["느린마을 막걸리","참살이 막걸리"],
  "cocktail": ["레인보우칵테일(알코올)","문막 복분자 칵테일","하동 매실 칵테일"],
  "soju": ["명인안동소주","참이슬","참이슬 (단체)","처음처럼"],
  "pasta": ["버섯 크림 리조또","쉬림프 투움바 파스타","알리오 에 올리오","파스타면 추가(150г)","해산물 토마토 리조또","해산물 토마토 스튜 파스타","해산물 토마토 스파게티"],
  "ade_tea": ["복숭아 아이스티","애플망고 에이드","얼그레이 하이볼","자몽리치에이드","핑크레몬에이드"],
  "sprite": ["스프라이트","스프라이트 (단체)"],
  "highball": ["얼그레이 하이볼","유자 하이볼","잭 애플 토닉"],
  "disposable": ["일회용 소주컵","일회용 종이컵","친환경 접시 14cm","친환경 접시 23cm"],
  "cola": ["제로콜라","코카콜라","코카콜라(제로)","콜라","콜라 (단체)"],
  "uncategorized": ["OPUS 2"]
}
_NAME2CAT = {}
for cat, items in MENU_CATEGORY_MAP.items():
    for it in items:
        _NAME2CAT[it] = cat

def _get_menu_category(menu_name: str) -> str:
    cat = _NAME2CAT.get(menu_name, CATEGORY_DEFAULT)
    if (cat in EXCLUDE_CATEGORIES):
        return CATEGORY_DEFAULT
    return cat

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

def first_nonzero_date(series: pd.Series, dates: pd.Series):
    nz = series > 0
    if nz.any():
        return dates.loc[nz.idxmax()]
    return dates.min()

# ---------- 공통 sanitize 유틸 ----------
def sanitize_Xy(X: pd.DataFrame, y: np.ndarray):
    X = X.copy()
    y = np.asarray(y, float)

    # 숫자형과 비숫자형 분리
    num_cols = X.select_dtypes(include=[np.number]).columns
    non_num_cols = X.select_dtypes(exclude=[np.number]).columns

    # 숫자형 NaN/Inf -> 0
    X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # 범주형 NaN -> "__UNK__"
    for c in non_num_cols:
        X[c] = X[c].fillna(CATEGORY_DEFAULT).astype(str)

    # 마스크는 숫자형만 체크
    mask = np.isfinite(y)
    mask &= np.isfinite(X[num_cols].values).all(axis=1)

    return X.loc[mask].reset_index(drop=True), y[mask]

def sanitize_X(X: pd.DataFrame):
    X = X.copy()
    num_cols = X.select_dtypes(include=[np.number]).columns
    non_num_cols = X.select_dtypes(exclude=[np.number]).columns

    X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for c in non_num_cols:
        X[c] = X[c].fillna(CATEGORY_DEFAULT).astype(str)

    return X

# === 학습데이터에서 분석치 산출 ===
def compute_analysis_from_train(train_df: pd.DataFrame):
    rules_map = {}
    weekday_mult_map, month_mult_map = {}, {}

    # (1) 메뉴별 min/max clip
    def p10_nonzero(s):
        nz = s[s > 0]
        return float(np.percentile(nz, 10)) if len(nz) else 0.0
    def p99_all(s):
        return float(np.percentile(s, 99)) if len(s) else np.inf

    for menu, g in train_df.groupby('영업장명_메뉴명'):
        s = g['매출수량'].astype(float)
        mn = p10_nonzero(s)
        mx = p99_all(s)
        if not np.isfinite(mx): mx = np.inf
        rules_map[menu] = (mn, mx)

    # (2) 요일 가중치
    alpha = 1.0
    for menu, g in train_df.groupby('영업장명_메뉴명'):
        wd_mean = g.groupby('요일')['매출수량'].mean()
        vec = np.zeros(7, float)
        for d in range(7):
            vec[d] = wd_mean.get(d, 0.0)
        vec = (vec + alpha)
        vec = vec / vec.sum() if vec.sum() > 0 else np.ones(7)/7
        weekday_mult_map[menu] = vec

    # (3) 월 가중치
    df_m = train_df.copy()
    df_m['_월'] = df_m['영업일자'].dt.month
    for menu, g in df_m.groupby('영업장명_메뉴명'):
        mo_mean = g.groupby('_월')['매출수량'].mean()
        vec = np.zeros(12, float)
        for m in range(1, 13):
            vec[m-1] = mo_mean.get(m, 0.0)
        vec = vec / vec.sum() if vec.sum() > 0 else np.ones(12)/12
        month_mult_map[menu] = vec

    return rules_map, weekday_mult_map, month_mult_map

# =========================================================
# 2) Load Train & Holdout split (with cleaning)
# =========================================================
train_df = pd.read_csv(TRAIN_PATH)
# 숫자형 강제 + 결측/음수 정리
train_df['매출수량'] = pd.to_numeric(train_df['매출수량'], errors='coerce').fillna(0.0)
train_df['매출수량'] = train_df['매출수량'].clip(lower=0.0)

train_df = add_time_features(train_df)

rules_map, weekday_mult_map, month_mult_map = compute_analysis_from_train(train_df)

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
# 3) Feature builders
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

def build_residual_feature_from_28(win28: pd.DataFrame, k: int, menu_name: str) -> dict:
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
    if USE_MENU_CATEGORY_IN_RESID:
        feats['menu_category'] = _get_menu_category(menu_name)
    return feats

# =========================================================
# 4) Windows & holdout
# =========================================================
def make_windows(df: pd.DataFrame):
    rows_weekX, rows_ySum, rows_y7, rows_meta = [], [], [], []
    for menu, g in tqdm(df.groupby('영업장명_메뉴명')):
        g = g.sort_values('영업일자').reset_index(drop=True)
        launch = launch_map.get(menu, g['영업일자'].min())
        for i_end in range(LOOKBACK, len(g)-PREDICT+1):
            xw = g.iloc[i_end-LOOKBACK:i_end].copy()
            if xw['영업일자'].min() < launch:  # 출시 이전 창 제외
                continue
            yw = g.iloc[i_end:i_end+PREDICT]
            rows_weekX.append(build_weekly_feature_from_28(xw))
            # --- NaN 안전 합계 ---
            rows_ySum.append(float(np.nansum(yw['매출수량'].values.astype(float))))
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
# 5) Weekday share (from train) + category fallback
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

def compute_category_weekday_share(meta_df, y7_array):
    cat_share_sum, cat_cnt = {}, {}
    for i in range(len(meta_df)):
        menu = meta_df.loc[i,'영업장명_메뉴명']
        cat  = _get_menu_category(menu)
        y7   = y7_array[i]
        S    = y7.sum()
        w    = (y7 + ALPHA_SMOOTH) / (S + 7*ALPHA_SMOOTH) if S>0 else np.ones(7)/7
        cat_share_sum[cat] = cat_share_sum.get(cat, np.zeros(7)) + w
        cat_cnt[cat]       = cat_cnt.get(cat, 0) + 1
    cat_share = {c: cat_share_sum[c]/max(1,cat_cnt[c]) for c in cat_share_sum}
    return cat_share

menu_share, global_share = compute_menu_weekday_share(meta_tr, y7_tr)
category_share = compute_category_weekday_share(meta_tr, y7_tr)

def get_weekday_share_vector(menu_name: str):
    if menu_name in menu_share:
        return menu_share[menu_name]
    cat = _get_menu_category(menu_name)
    if cat in category_share:
        return category_share[cat]
    return global_share

# =========================================================
# 6) Weekly sum models (Cat/LGBM/RF/Ridge) with sanitize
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

BASE_NUM_FEATS = Xw_tr.columns.tolist()

weekly_rf = RandomForestRegressor(
    n_estimators=600, min_samples_leaf=2, random_state=SEED, n_jobs=-1
)
weekly_rg = Ridge(alpha=1.0, random_state=SEED)

# ---- 타깃 로그 옵션 & sanitize ----
yS_tr_tgt = np.log1p(yS_tr) if WEEKLY_LOG_TARGET else yS_tr
yS_va_tgt = np.log1p(yS_va) if WEEKLY_LOG_TARGET else yS_va

Xw_tr_s, yS_tr_s = sanitize_Xy(Xw_tr, yS_tr_tgt)
Xw_va_s, yS_va_s = sanitize_Xy(Xw_va, yS_va_tgt)

# CatBoost 학습 (eval_set은 유효할 때만)
if len(Xw_va_s) > 0:
    weekly_cat.fit(Xw_tr_s, yS_tr_s, eval_set=(Xw_va_s, yS_va_s), verbose=False)
else:
    weekly_cat.fit(Xw_tr_s, yS_tr_s, verbose=False)

weekly_lgbm.fit(Xw_tr_s, yS_tr_s)
weekly_rf.fit(Xw_tr_s[BASE_NUM_FEATS], yS_tr_s)
weekly_rg.fit(Xw_tr_s[BASE_NUM_FEATS], yS_tr_s)

def inv_target(x):
    return np.expm1(x) if WEEKLY_LOG_TARGET else x

# =========================================================
# 7) Residual & Ratio train tables
# =========================================================
def build_residual_feature_from_28_for_table(df_all: pd.DataFrame, end_date, menu, k):
    g = df_all[df_all['영업장명_메뉴명']==menu].sort_values('영업일자')
    win28 = g[g['영업일자']<=end_date].tail(LOOKBACK).copy()
    if len(win28) < LOOKBACK:
        return None
    return build_residual_feature_from_28(win28, k, menu)

def build_residual_train_table(df_all: pd.DataFrame, meta_df, y7_array):
    rows_feat, rows_tgt, rows_day = [], [], []
    for i in range(len(meta_df)):
        menu   = meta_df.loc[i,'영업장명_메뉴명']
        end    = pd.to_datetime(meta_df.loc[i,'기준일자'])
        S_true = y7_array[i].sum()
        for k in range(7):
            wd_k = (end + timedelta(days=k+1)).weekday()
            base = S_true * get_weekday_share_vector(menu)[wd_k]
            yk   = y7_array[i, k]
            if yk <= 0:
                continue
            feats = build_residual_feature_from_28_for_table(df_all, end, menu, k)
            if feats is None:
                continue
            rows_feat.append(feats)
            rows_tgt.append(yk - base)
            rows_day.append(k)
    Xr = pd.DataFrame(rows_feat)
    yr = np.array(rows_tgt, float)
    day_idx = np.array(rows_day, int)
    return Xr, yr, day_idx

def build_ratio_train_table(df_all: pd.DataFrame, meta_df, y7_array):
    rows_feat, rows_tgt, rows_day = [], [], []
    for i in range(len(meta_df)):
        menu   = meta_df.loc[i,'영업장명_메뉴명']
        end    = pd.to_datetime(meta_df.loc[i,'기준일자'])
        y7     = y7_array[i].astype(float)
        S_true = y7.sum()
        if S_true <= 0:
            continue
        for k in range(7):
            feats = build_residual_feature_from_28_for_table(df_all, end, menu, k)
            if feats is None:
                continue
            rows_feat.append(feats)
            rows_tgt.append(float(y7[k]/S_true))
            rows_day.append(k)
    Xq = pd.DataFrame(rows_feat)
    rq = np.array(rows_tgt, float)
    day_idx = np.array(rows_day, int)
    return Xq, rq, day_idx

Xr_tr, yr_tr, d_tr = build_residual_train_table(train_df, meta_tr, y7_tr)
print("Residual train shape:", Xr_tr.shape, yr_tr.shape)
Xq_tr, rq_tr, dq_tr = build_ratio_train_table(train_df, meta_tr, y7_tr)
print("Ratio    train shape:", Xq_tr.shape, rq_tr.shape)

# 고정 컬럼 목록
Xr_tr = Xr_tr.reset_index(drop=True)
RESID_FEAT_COLS = Xr_tr.columns.tolist()
RESID_CAT_COLS  = [c for c in ['menu_category'] if c in RESID_FEAT_COLS]
RESID_CAT_IDX   = [RESID_FEAT_COLS.index(c) for c in RESID_CAT_COLS]
RESID_NUM_COLS  = [c for c in RESID_FEAT_COLS if c not in RESID_CAT_COLS]

if RATIO_ENABLE_MODEL and Xq_tr.shape[0] > 0:
    Xq_tr = Xq_tr.reset_index(drop=True)
    RATIO_FEAT_COLS = Xq_tr.columns.tolist()
    RATIO_CAT_COLS  = [c for c in ['menu_category'] if c in RATIO_FEAT_COLS]
    RATIO_CAT_IDX   = [RATIO_FEAT_COLS.index(c) for c in RATIO_CAT_COLS]
    RATIO_NUM_COLS  = [c for c in RATIO_FEAT_COLS if c not in RATIO_CAT_COLS]
else:
    RATIO_FEAT_COLS = []
    RATIO_CAT_COLS  = []
    RATIO_CAT_IDX   = []
    RATIO_NUM_COLS  = []

# ---- sanitize 테이블 ----
Xr_tr_s, yr_tr_s = sanitize_Xy(Xr_tr, yr_tr)
if RATIO_ENABLE_MODEL and len(RATIO_FEAT_COLS)>0:
    Xq_tr_s, rq_tr_s = sanitize_Xy(Xq_tr, rq_tr)

# =========================================================
# 8) Train residual models (Cat/LGBM/Ridge/RF) & Ratio models
# =========================================================
resid_models_cat, resid_models_lgbm, resid_models_rg, resid_models_rf = [], [], [], []
for k in range(7):
    mask = (d_tr==k)
    Xk, yk = Xr_tr_s[mask].copy(), yr_tr_s[mask]
    if len(Xk)==0:
        resid_models_cat.append(None); resid_models_lgbm.append(None)
        resid_models_rg.append(None);  resid_models_rf.append(None)
        continue

    mc = CatBoostRegressor(
        depth=8, learning_rate=0.05, iterations=3000,
        loss_function='RMSE', eval_metric='RMSE',
        random_seed=SEED+k, od_type='Iter', od_wait=200,
        verbose=False
    )
    pool = Pool(Xk[RESID_FEAT_COLS], yk, cat_features=RESID_CAT_IDX)
    mc.fit(pool, verbose=False)

    ml = LGBMRegressor(
        n_estimators=900, learning_rate=0.05, num_leaves=63,
        subsample=0.9, colsample_bytree=0.9, random_state=SEED+k
    )
    ml.fit(Xk[RESID_NUM_COLS], yk)

    rg = Ridge(alpha=0.5, random_state=SEED+300+k)
    rg.fit(Xk[RESID_NUM_COLS], yk)

    rf = RandomForestRegressor(
        n_estimators=500, min_samples_leaf=2, random_state=SEED+300+k, n_jobs=-1
    )
    rf.fit(Xk[RESID_NUM_COLS], yk)

    resid_models_cat.append(mc); resid_models_lgbm.append(ml)
    resid_models_rg.append(rg);  resid_models_rf.append(rf)

# Ratio models (옵션)
ratio_models_cat, ratio_models_lgbm = [], []
if RATIO_ENABLE_MODEL and len(RATIO_FEAT_COLS)>0:
    for k in range(7):
        mask = (dq_tr==k)
        Xk, rk = Xq_tr_s[mask].copy(), rq_tr_s[mask]
        if len(Xk)==0:
            ratio_models_cat.append(None); ratio_models_lgbm.append(None); continue
        mc = CatBoostRegressor(
            depth=6, learning_rate=0.05, iterations=2000,
            loss_function='RMSE', eval_metric='RMSE',
            random_seed=SEED+700+k, od_type='Iter', od_wait=200,
            verbose=False
        )
        pool = Pool(Xk[RATIO_FEAT_COLS], rk, cat_features=RATIO_CAT_IDX)
        mc.fit(pool, verbose=False)

        ml = LGBMRegressor(
            n_estimators=700, learning_rate=0.05, num_leaves=63,
            subsample=0.9, colsample_bytree=0.9, random_state=SEED+700+k
        )
        ml.fit(Xk[RATIO_NUM_COLS], rk)

        ratio_models_cat.append(mc); ratio_models_lgbm.append(ml)
else:
    ratio_models_cat = [None]*7
    ratio_models_lgbm= [None]*7

# =========================================================
# 9) Seasonal-Naive ratio & Blending utilities
# =========================================================
def seasonal_naive_ratio_from_window(win28: pd.DataFrame, alpha=1.0):
    last_date = pd.to_datetime(win28['영업일자'].iloc[-1])
    vals = []
    for k in range(7):
        wd = (last_date + timedelta(days=k+1)).weekday()
        s = win28[win28['요일']==wd]['매출수량'].astype(float).tail(4)  # 최근 4회
        v = s.sum()
        vals.append(v)
    r = np.array(vals, float)
    r = r + alpha
    r = r / r.sum() if r.sum() > 0 else np.ones(7)/7
    return r

def normalize_w(v):
    v = np.array(v, float)
    v = np.clip(v, 0, None)
    s = v.sum()
    return (v/s) if s>0 else np.ones_like(v)/len(v)

def grid_search_simplex(n_comp, step=0.25):
    if n_comp==2:
        return [[a, 1-a] for a in np.arange(0,1+1e-9,step)]
    if n_comp==3:
        res=[]
        for a in np.arange(0,1+1e-9,step):
            for b in np.arange(0,1-a+1e-9,step):
                res.append([a,b,1-a-b])
        return res
    if n_comp==4:
        res=[]
        for a in np.arange(0,1+1e-9,step):
            for b in np.arange(0,1-a+1e-9,step):
                for c in np.arange(0,1-a-b+1e-9,step):
                    res.append([a,b,c,1-a-b-c])
        return res
    return [normalize_w(np.ones(n_comp))]

# =========================================================
# 10) Tune ensemble weights on validation
# =========================================================
def tune_weekly_weights():
    # 예측은 학습 타깃 공간에 맞춰서 → 최종 비교 시 역변환
    preds_t = {
        'cat' : weekly_cat.predict(Xw_va_s),
        'lgbm': weekly_lgbm.predict(Xw_va_s),
        'rf'  : weekly_rf.predict(Xw_va_s[BASE_NUM_FEATS]),
        'rg'  : weekly_rg.predict(Xw_va_s[BASE_NUM_FEATS]),
    }
    best = None
    for w in grid_search_simplex(4, step=0.25):
        p_t = w[0]*preds_t['cat'] + w[1]*preds_t['lgbm'] + w[2]*preds_t['rf'] + w[3]*preds_t['rg']
        p = inv_target(p_t)
        rmse = mean_squared_error(yS_va, p, squared=False)
        if (best is None) or (rmse < best[0]):
            best = (rmse, w)
    return best

def tune_ratio_weights():
    rows = []
    for i in range(len(meta_va)):
        menu = meta_va.loc[i,'영업장명_메뉴명']
        end  = pd.to_datetime(meta_va.loc[i,'기준일자'])
        g = train_df[train_df['영업장명_메뉴명']==menu].sort_values('영업일자')
        win28 = g[g['영업일자']<=end].tail(LOOKBACK).copy()
        if len(win28)<LOOKBACK: continue

        # 모델 비율
        model_r = []
        if RATIO_ENABLE_MODEL and len(RATIO_FEAT_COLS)>0:
            for k in range(7):
                feats = pd.DataFrame([build_residual_feature_from_28(win28, k, menu)]).reindex(columns=RATIO_FEAT_COLS, fill_value=np.nan)
                feats = sanitize_X(feats)
                rc = ratio_models_cat[k].predict(Pool(feats[RATIO_FEAT_COLS], cat_features=RATIO_CAT_IDX))[0] if ratio_models_cat[k] else np.nan
                rl = ratio_models_lgbm[k].predict(feats[RATIO_NUM_COLS])[0] if ratio_models_lgbm[k] else np.nan
                model_r.append(0.5*np.nan_to_num(rc, nan=0.0) + 0.5*np.nan_to_num(rl, nan=0.0))
        else:
            model_r = np.zeros(7)

        model_r = np.array(model_r, float)
        if model_r.sum() > 0:
            model_r = model_r / model_r.sum()
        else:
            model_r = get_weekday_share_vector(menu)

        sn_r = seasonal_naive_ratio_from_window(win28, alpha=1.0)
        rows.append((menu, model_r, sn_r, y7_va[i]))
    if not rows:
        return (np.nan, [0.0, 1.0])  # fallback

    best = None
    for w in grid_search_simplex(2, step=0.25):  # [w_model, w_sn]
        smapes=[]
        for menu, r1, r2, ytrue in rows:
            r = normalize_w(w[0]*r1 + w[1]*r2)
            pred = r * ytrue.sum()
            smapes.append(smape_excl_zero(ytrue, pred))
        m = np.nanmean(smapes)
        if (best is None) or (m < best[0]):
            best = (m, w)
    return best

def tune_resid_weights(weekly_w):
    rows=[]
    wc, wl, wrf, wrg = weekly_w
    for i in range(len(meta_va)):
        menu = meta_va.loc[i,'영업장명_메뉴명']
        end  = pd.to_datetime(meta_va.loc[i,'기준일자'])
        g = train_df[train_df['영업장명_메뉴명']==menu].sort_values('영업일자')
        win28 = g[g['영업일자']<=end].tail(LOOKBACK).copy()
        if len(win28)<LOOKBACK: continue

        xw = sanitize_X(Xw_va_s.iloc[[i]])
        S_hat = (wc*weekly_cat.predict(xw) +
                 wl*weekly_lgbm.predict(xw) +
                 wrf*weekly_rf.predict(xw[BASE_NUM_FEATS]) +
                 wrg*weekly_rg.predict(xw[BASE_NUM_FEATS]))[0]
        S_hat = float(S_hat)

        wshare = get_weekday_share_vector(menu)
        base_vec = []
        rc_vec, rl_vec, rr_vec, rf_vec = [], [], [], []
        for k in range(7):
            wd_k = (end+timedelta(days=k+1)).weekday()
            base = S_hat * wshare[wd_k]
            feats = pd.DataFrame([build_residual_feature_from_28(win28, k, menu)]).reindex(columns=RESID_FEAT_COLS, fill_value=np.nan)
            feats = sanitize_X(feats)
            pool = Pool(feats[RESID_FEAT_COLS], cat_features=RESID_CAT_IDX)

            rc = resid_models_cat[k].predict(pool)[0] if resid_models_cat[k] else 0.0
            rl = resid_models_lgbm[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_lgbm[k] else 0.0
            rr = resid_models_rg[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_rg[k] else 0.0
            rf = resid_models_rf[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_rf[k] else 0.0
            base_vec.append(base); rc_vec.append(rc); rl_vec.append(rl); rr_vec.append(rr); rf_vec.append(rf)
        rows.append((np.array(base_vec), np.array(rc_vec), np.array(rl_vec), np.array(rr_vec), np.array(rf_vec), y7_va[i]))

    best=None
    for w in grid_search_simplex(4, step=0.25):
        smapes=[]
        for base, rc, rl, rr, rf, ytrue in rows:
            pred = base + (w[0]*rc + w[1]*rl + w[2]*rr + w[3]*rf)
            if pred.sum()>0: pred = pred * (ytrue.sum()/pred.sum())
            smapes.append(smape_excl_zero(ytrue, pred))
        m = np.nanmean(smapes)
        if (best is None) or (m < best[0]):
            best = (m, w)
    return best

def tune_final_path_blend(weekly_w, resid_w, ratio_w):
    wc, wl, wrf, wrg = weekly_w
    wr_cat, wr_lgbm, wr_rg, wr_rf = resid_w
    w_ratio_model, w_ratio_sn = ratio_w

    rows=[]
    for i in range(len(meta_va)):
        menu = meta_va.loc[i,'영업장명_메뉴명']
        end  = pd.to_datetime(meta_va.loc[i,'기준일자'])
        g = train_df[train_df['영업장명_메뉴명']==menu].sort_values('영업일자')
        win28 = g[g['영업일자']<=end].tail(LOOKBACK).copy()
        if len(win28)<LOOKBACK: 
            continue

        xw = sanitize_X(Xw_va_s.iloc[[i]])
        S_hat = (wc*weekly_cat.predict(xw) +
                 wl*weekly_lgbm.predict(xw) +
                 wrf*weekly_rf.predict(xw[BASE_NUM_FEATS]) +
                 wrg*weekly_rg.predict(xw[BASE_NUM_FEATS]))[0]
        S_hat = float(S_hat)

        # Residual path
        wshare = get_weekday_share_vector(menu)
        y_resid=[]
        for k in range(7):
            wd_k = (end+timedelta(days=k+1)).weekday()
            base = S_hat * wshare[wd_k]
            feats = pd.DataFrame([build_residual_feature_from_28(win28, k, menu)]).reindex(columns=RESID_FEAT_COLS, fill_value=np.nan)
            feats = sanitize_X(feats)
            pool = Pool(feats[RESID_FEAT_COLS], cat_features=RESID_CAT_IDX)
            rc = resid_models_cat[k].predict(pool)[0] if resid_models_cat[k] else 0.0
            rl = resid_models_lgbm[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_lgbm[k] else 0.0
            rr = resid_models_rg[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_rg[k] else 0.0
            rf = resid_models_rf[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_rf[k] else 0.0
            resid = (wr_cat*rc + wr_lgbm*rl + wr_rg*rr + wr_rf*rf)
            y_resid.append(base + resid)
        y_resid = np.array(y_resid, float)
        if y_resid.sum()>0: y_resid *= (S_hat/y_resid.sum())

        # Ratio path
        model_r = []
        if RATIO_ENABLE_MODEL and len(RATIO_FEAT_COLS)>0:
            for k in range(7):
                feats = pd.DataFrame([build_residual_feature_from_28(win28, k, menu)]).reindex(columns=RATIO_FEAT_COLS, fill_value=np.nan)
                feats = sanitize_X(feats)
                rc = ratio_models_cat[k].predict(Pool(feats[RATIO_FEAT_COLS], cat_features=RATIO_CAT_IDX))[0] if ratio_models_cat[k] else np.nan
                rl = ratio_models_lgbm[k].predict(feats[RATIO_NUM_COLS])[0] if ratio_models_lgbm[k] else np.nan
                model_r.append(0.5*np.nan_to_num(rc, nan=0.0) + 0.5*np.nan_to_num(rl, nan=0.0))
        else:
            model_r = np.zeros(7)
        model_r = np.array(model_r, float)
        if model_r.sum()>0: model_r = model_r/model_r.sum()
        else: model_r = get_weekday_share_vector(menu)
        sn_r = seasonal_naive_ratio_from_window(win28, alpha=1.0)
        ratio_blend = normalize_w(w_ratio_model*model_r + w_ratio_sn*sn_r)
        y_ratio = ratio_blend * S_hat

        rows.append((y_resid, y_ratio, y7_va[i]))

    best=None
    for w in grid_search_simplex(2, step=0.25):
        smapes=[]
        for y_resid, y_ratio, ytrue in rows:
            y = w[0]*y_resid + w[1]*y_ratio
            if y.sum()>0: y *= (ytrue.sum()/y.sum())
            smapes.append(smape_excl_zero(ytrue, y))
        m = np.nanmean(smapes)
        if (best is None) or (m < best[0]):
            best = (m, w)
    return best

# --- 튜닝 실행 ---
wk_best = tune_weekly_weights()
WEEKLY_W = wk_best[1]
print("[WEEKLY] best RMSE:", wk_best[0], "weights [cat,lgbm,rf,rg]:", WEEKLY_W)

ratio_best = tune_ratio_weights()
RATIO_W = ratio_best[1]  # [model, seasonal-naive]
print("[RATIO ] best SMAPE:", ratio_best[0], "weights [model,sn]:", RATIO_W)

resid_best = tune_resid_weights(WEEKLY_W)
RESID_W = resid_best[1]  # [cat,lgbm,ridge,rf]
print("[RESID ] best SMAPE:", resid_best[0], "weights [cat,lgbm,rg,rf]:", RESID_W)

final_best = tune_final_path_blend(WEEKLY_W, RESID_W, RATIO_W)
FINAL_PATH_W = final_best[1]  # [resid_path, ratio_path]
print("[FINAL ] best SMAPE:", final_best[0], "weights [resid,ratio]:", FINAL_PATH_W)

# =========================================================
# 11) Seasonality & Inference helpers
# =========================================================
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

def predict_weekly_sum(xw_df):
    xw_df = sanitize_X(xw_df)
    wc, wl, wrf, wrg = WEEKLY_W
    S_hat_t = (wc*weekly_cat.predict(xw_df) +
               wl*weekly_lgbm.predict(xw_df) +
               wrf*weekly_rf.predict(xw_df[BASE_NUM_FEATS]) +
               wrg*weekly_rg.predict(xw_df[BASE_NUM_FEATS]))[0]
    return float(inv_target(S_hat_t))

def predict_ratio_blend(win28, menu):
    # model ratio
    model_r = []
    if RATIO_ENABLE_MODEL and len(RATIO_FEAT_COLS)>0:
        for k in range(7):
            feats = pd.DataFrame([build_residual_feature_from_28(win28, k, menu)]).reindex(columns=RATIO_FEAT_COLS, fill_value=np.nan)
            feats = sanitize_X(feats)
            rc = ratio_models_cat[k].predict(Pool(feats[RATIO_FEAT_COLS], cat_features=RATIO_CAT_IDX))[0] if ratio_models_cat[k] else np.nan
            rl = ratio_models_lgbm[k].predict(feats[RATIO_NUM_COLS])[0] if ratio_models_lgbm[k] else np.nan
            model_r.append(0.5*np.nan_to_num(rc, nan=0.0) + 0.5*np.nan_to_num(rl, nan=0.0))
    else:
        model_r = np.zeros(7)
    model_r = np.array(model_r, float)
    if model_r.sum()>0: model_r = model_r/model_r.sum()
    else: model_r = get_weekday_share_vector(menu)

    sn_r = seasonal_naive_ratio_from_window(win28, alpha=1.0)
    r = normalize_w(RATIO_W[0]*model_r + RATIO_W[1]*sn_r)
    return r

def predict_resid_path(win28, menu, end_date, S_hat):
    wshare = get_weekday_share_vector(menu)
    y=[]
    for k in range(7):
        wd_k = (end_date+timedelta(days=k+1)).weekday()
        base = S_hat * wshare[wd_k]
        feats = pd.DataFrame([build_residual_feature_from_28(win28, k, menu)]).reindex(columns=RESID_FEAT_COLS, fill_value=np.nan)
        feats = sanitize_X(feats)
        pool = Pool(feats[RESID_FEAT_COLS], cat_features=RESID_CAT_IDX)

        rc = resid_models_cat[k].predict(pool)[0] if resid_models_cat[k] else 0.0
        rl = resid_models_lgbm[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_lgbm[k] else 0.0
        rr = resid_models_rg[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_rg[k] else 0.0
        rf = resid_models_rf[k].predict(feats[RESID_NUM_COLS])[0] if resid_models_rf[k] else 0.0
        resid = (RESID_W[0]*rc + RESID_W[1]*rl + RESID_W[2]*rr + RESID_W[3]*rf)
        y.append(base + resid)
    y = np.array(y, float)
    if y.sum()>0: y *= (S_hat/y.sum())
    return y

def predict_menu_next7(last28: pd.DataFrame, menu: str, end_date: pd.Timestamp):
    # 주간합
    xw = pd.DataFrame([build_weekly_feature_from_28(last28)])
    S_hat = predict_weekly_sum(xw)

    # 경로1: Residual path (menu_share base + 잔차)
    y_resid = predict_resid_path(last28, menu, end_date, S_hat)

    # 경로2: Ratio path (ratio blend)
    ratio = predict_ratio_blend(last28, menu)
    y_ratio = ratio * S_hat

    # 최종 블렌드
    y = FINAL_PATH_W[0]*y_resid + FINAL_PATH_W[1]*y_ratio

    # Seasonality(부드럽게) + 합 강제 보정 + clip
    dates7 = [end_date + timedelta(days=i+1) for i in range(7)]
    y = apply_seasonality(menu, dates7, y)
    if y.sum()>0: y *= (S_hat/y.sum())
    mn, mx = rules_map.get(menu, (0.0, np.inf))
    y = np.clip(y, mn, mx)
    return dates7, y

# =========================================================
# 12) Validation quick check
# =========================================================
def eval_on_val():
    preds, targs = [], []
    for i in range(len(meta_va)):
        menu = meta_va.loc[i,'영업장명_메뉴명']
        end  = pd.to_datetime(meta_va.loc[i,'기준일자'])
        g = train_df[train_df['영업장명_메뉴명']==menu].sort_values('영업일자')
        win28 = g[g['영업일자']<=end].tail(LOOKBACK).copy()
        if len(win28)<LOOKBACK: 
            continue
        _, y = predict_menu_next7(win28, menu, end)
        preds.append(y); targs.append(y7_va[i])
    if not preds:
        print("[VAL] no preds"); return
    preds = np.vstack(preds); targs = np.vstack(targs)
    print(f"[VAL] SMAPE(excl 0): {smape_excl_zero(targs.reshape(-1), preds.reshape(-1)):.3f}")

eval_on_val()

# =========================================================
# 13) Test-like evaluation (3w -> 1w split)
# =========================================================
EVAL_PLOT_DIR = "./eval_plots_test_like"
EVAL_CSV_DIR  = "./eval_outputs_test_like"
os.makedirs(EVAL_PLOT_DIR, exist_ok=True)
os.makedirs(EVAL_CSV_DIR, exist_ok=True)

def evaluate_on_test_like_split(test_dir=TEST_DIR, top_k_worst=12, save_plots=True, save_csv=True):
    rows_metrics, plot_jobs = [], []
    for fname in sorted(os.listdir(test_dir)):
        if not fname.endswith(".csv"): 
            continue
        df_t = pd.read_csv(os.path.join(test_dir, fname))
        # --- 테스트 파일도 숫자/결측 정리 ---
        df_t['매출수량'] = pd.to_numeric(df_t['매출수량'], errors='coerce').fillna(0.0).clip(lower=0.0)
        df_t = add_time_features(df_t)

        for menu, g in df_t.groupby('영업장명_메뉴명'):
            g = g.sort_values('영업일자').reset_index(drop=True)
            if len(g) < 28:
                continue
            last28 = g.tail(28).copy()
            target7 = last28.tail(7)['매출수량'].values.astype(float)

            dates7, pred7 = predict_menu_next7(last28, menu, pd.to_datetime(last28['영업일자'].iloc[-1]))
            sm = smape_excl_zero(target7, pred7)

            rows_metrics.append({'파일': fname,'영업장명_메뉴명': menu,'SMAPE_excl0': sm})
            plot_jobs.append((menu, dates7, target7, pred7, fname))

    if not rows_metrics:
        print("⚠️ 평가할 샘플이 없습니다. test 디렉토리를 확인하세요.")
        return None, None, None

    perf_df = pd.DataFrame(rows_metrics).sort_values('SMAPE_excl0')
    overall = float(np.nanmean(perf_df['SMAPE_excl0']))

    per_menu = (perf_df.groupby('영업장명_메뉴명')['SMAPE_excl0']
                      .mean()
                      .reset_index()
                      .sort_values('SMAPE_excl0'))

    print(f"\n✅ [TEST-like 3w→1w] 전체 평균 SMAPE(excl0): {overall:.3f}")
    print("\n🔎 메뉴별 SMAPE 상위 10개(낮을수록 좋음):")
    print(per_menu.head(10).to_string(index=False))
    print("\n⚠️ 성능 낮은 메뉴 상위 예시:")
    print(per_menu.tail(10).to_string(index=False))

    worst = per_menu.sort_values('SMAPE_excl0', ascending=False).head(top_k_worst)['영업장명_메뉴명'].tolist()
    for (menu, dates7, tgt7, pred7, src) in plot_jobs:
        if menu not in worst: continue
        plt.figure(figsize=(8,4))
        x = np.arange(7)
        plt.plot(x, tgt7, marker='o', label='Actual (target 7d)')
        plt.plot(x, pred7, marker='s', label='Predicted (3w input)')
        plt.title(f"[{menu}] {src} — SMAPE={smape_excl_zero(tgt7, pred7):.2f}")
        plt.xlabel("Day index (1..7)"); plt.ylabel("Sales")
        plt.legend(); plt.grid(True, alpha=0.3)
        if save_plots:
            safe = re.sub(r'[^0-9A-Za-z가-힣_]+','_', menu)
            plt.savefig(os.path.join(EVAL_PLOT_DIR, f"{safe}.png"), bbox_inches='tight')
            plt.close()
        else:
            plt.show()

    if save_csv:
        with open(os.path.join(EVAL_CSV_DIR, "overall_smape.txt"), "w", encoding="utf-8") as f:
            f.write(f"{overall:.6f}\n")
        per_menu.to_csv(os.path.join(EVAL_CSV_DIR, "per_menu_smape.csv"), index=False, encoding="utf-8-sig")
        perf_df.to_csv(os.path.join(EVAL_CSV_DIR, "per_file_menu_smape.csv"), index=False, encoding="utf-8-sig")
        print(f"💾 Saved CSVs in {EVAL_CSV_DIR}/")

    return overall, per_menu, perf_df

overall_smape, per_menu_smape, per_file_menu_smape = evaluate_on_test_like_split(
    test_dir=TEST_DIR,
    top_k_worst=12,
    save_plots=True,
    save_csv=True
)

# =========================================================
# 14) Build submission
# =========================================================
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
    # --- 테스트 파일도 숫자/결측 정리 ---
    df_t['매출수량'] = pd.to_numeric(df_t['매출수량'], errors='coerce').fillna(0.0).clip(lower=0.0)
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
submission_df.to_csv("catlight_submission.csv", index=False, encoding="utf-8-sig")
print("✅ Saved catlight_submission.csv")