import pandas as pd
import numpy as np
from datetime import timedelta
from catboost import CatBoostRegressor, Pool
import holidays
import os

# ------------ 설정 ------------
CSV_PATH = "/content/drive/MyDrive/LG_Aimers/train/train.csv"  # 데이터 파일 경로
RANDOM_SEED = 42  # 랜덤 시드 (재현성 위해)
SAVE_FILES = True  # 결과 파일 저장 여부
# -----------------------------

DATE_COL = '영업일자'  # 날짜 컬럼명
TARGET_COL = '매출수량'  # 타겟 컬럼명 (예측할 매출 수량)
KEY_COLS = ['영업장명', '메뉴명']  # 그룹 키 (매장 + 메뉴)

# Colab 환경 안정화 (경고 무시 등)
os.environ['PYDEVD_DISABLE_FILE_VALIDATION'] = '1'
os.environ['PYTHONWARNINGS'] = 'ignore'

# 계절 분류 함수 (전역 스코프에 정의)
def season(m):
    if m in [3, 4, 5]: return '봄'
    if m in [6, 7, 8]: return '여름'
    if m in [9, 10, 11]: return '가을'
    return '겨울'

# 커스텀 SMAPE 함수 (예측값 1 이상 클리핑, 실제값 0 제외)
def smape_excl_zero_clip1(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yp = np.clip(yp, 1, None)  # 예측값 최소 1로 클리핑
    mask = np.isfinite(yt) & np.isfinite(yp) & (yt != 0)  # 실제값 0 제외
    if not np.any(mask):
        return np.nan
    yt, yp = yt[mask], yp[mask]
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    vals = np.where(denom == 0, 0.0, np.abs(yt - yp) / denom)
    return float(np.mean(vals) * 100.0)

# MAE 계산 함수
def mae(y_true, y_pred):
    return np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)))

# 메뉴 카테고리 딕셔너리 정의
menu_categories = {
    "group": [
        "(단체) 공깃밥", "(단체) 생목살 김치전골 2.0", "(단체) 은이버섯 갈비탕", "(단체) 한우 우거지 국밥",
        "(단체) 황태해장국 3/27까지", "(단체)브런치주중 36,000", "BBQ55(단체)", "Conference L1", "Conference L2",
        "Conference L3", "Conference M1", "Conference M8", "Conference M9", "Convention Hall", "Grand Ballroom",
        "단체식 13000(신)", "단체식 18000(신)", "잔디그늘집 대여료 (12인석)", "잔디그늘집 대여료 (6인석)", "참이슬 (단체)",
        "버드와이저(무제한)", "스텔라(무제한)", "카스 병(단체)", "1인 수저세트", "생수"
    ],
    "bbq": [
        "(단체) 생목살 김치전골 2.0", "(단체) 은이버섯 갈비탕", "(화덕) 불고기 페퍼로니 반반피자", "BBQ Platter",
        "BBQ 고기추가", "담하 한우 불고기", "담하 한우 불고기 정식", "돈목살 김치찌개 (밥포함)", "본삼겹 (단품,실내)",
        "삼겹살추가 (200g)", "생목살 김치찌개", "양갈비 (4ps)", "오븐구이 윙과 킬바사소세지", "왕갈비치킨", "은이버섯 갈비탕",
        "한상 삼겹구이 정식(2인) 소요시간 약 15~20분", "한우 떡갈비 정식", "더덕 한우 지짐", "모둠 돈육구이(3인)",
        "페스츄리 소시지", "한우 (200g)", "허브솔트", "쌈야채세트", "쌈장"
    ],
    "stew_soup": [
        "(단체) 은이버섯 갈비탕", "(단체) 황태해장국 3/27까지", "(정식) 된장찌개", "(후식) 된장찌개",
        "돈목살 김치찌개 (밥포함)", "돼지고기 김치찌개", "들깨 양지탕", "생목살 김치찌개", "은이버섯 갈비탕",
        "진사골 설렁탕", "한우 미역국 정식", "한우 차돌박이 된장찌개", "황태해장국"
    ],
    "rice": [
        "(단체) 한우 우거지 국밥", "갑오징어 비빔밥", "꼬막 비빔밥", "새우 볶음밥", "약 고추장 돌솥비빔밥",
        "주먹밥 (2ea)", "짜장밥", "한우 우거지 국밥", "햇반", "(후식) 된장찌개", "갱시기", "짬뽕밥", "공깃밥"
    ],
    "brunch": [
        "(단체)브런치주중 36,000", "미라시아 브런치 (패키지)", "브런치 2인 패키지", "브런치 4인 패키지",
        "브런치(대인) 주말", "브런치(대인) 주중", "브런치(어린이)"
    ],
    "pizza": [
        "(오븐) 하와이안 쉬림프 피자", "(화덕) 불고기 페퍼로니 반반피자"
    ],
    "noodle": [
        "(정식) 물냉면", "(정식) 비빔냉면", "(후식) 물냉면", "(후식) 비빔냉면", "라면사리", "명태회 비빔냉면",
        "봉평메밀 물냉면", "새우튀김 우동", "신라면", "짜장면", "짬뽕", "까르보나라"
    ],
    "snack_food": [
        "떡볶이", "로제 치즈떡볶이", "마라샹궈", "매콤 무뼈닭발&계란찜", "병천순대", "수제 등심 돈까스", "꼬치어묵",
        "어린이 돈까스", "육개장 사발면", "치즈 핫도그", "치즈돈까스", "칠리 치즈 프라이"
    ],
    "salad": [
        "그릴드 비프 샐러드", "시저 샐러드", "콥 샐러드"
    ],
    "platter": [
        "BBQ Platter", "Cookie Platter", "모둠 해산물 플래터", "보일링 랍스타 플래터", "보일링 랍스타 플래터(덜매운맛)"
    ],
    "addons": [
        "BBQ 고기추가", "공깃밥(추가)", "라면사리", "메밀면 사리", "빵 추가 (1인)", "삼겹살추가 (200g)", "샷 추가",
        "야채추가", "잔디그늘집 의자 추가", "파스타면 추가(150g)", "AUS (200g)", "라면사리"
    ],
    "beer": [
        "Cass Beer", "버드와이저(무제한)", "스텔라(무제한)", "카스", "카스 병(단체)", "테라", "하이네켄(생)"
    ],
    "dessert": [
        "Cookie Platter", "구슬아이스크림", "단호박 식혜", "메밀미숫가루", "찹쌀식혜", "현미뻥스크림"
    ],
    "rent": [
        "G-Charge(3)", "Open Food", "대여료 30,000원", "대여료 60,000원", "대여료 90,000원", "룸 이용료",
        "오픈푸드", "잔디그늘집 대여료 (12인석)", "잔디그늘집 대여료 (6인석)", "잔디그늘집 의자 추가"
    ],
    "wine": [
        "Gls.Sileni", "Gls.미션 서드", "글라스와인 (레드)", "미션 서드 카베르네 쉬라"
    ],
    "coffee": [
        "Regular Coffee", "아메리카노", "아메리카노 HOT", "아메리카노 ICE", "아메리카노(HOT)", "아메리카노(ICE)",
        "카페라떼 ICE", "카페라떼(HOT)", "카페라떼(ICE)"
    ],
    "seafood": [
        "갑오징어 비빔밥", "꼬막 비빔밥", "모둠 해산물 플래터", "보일링 랍스타 플래터", "보일링 랍스타 플래터(덜매운맛)",
        "새우 볶음밥", "새우튀김 우동", "해산물 토마토 리조또", "해산물 토마토 스튜 파스타", "해산물 토마토 스파게티",
        "해물파전", "골뱅이무침"
    ],
    "makgeolli": [
        "느린마을 막걸리", "참살이 막걸리"
    ],
    "cocktail": [
        "레인보우칵테일(알코올)", "문막 복분자 칵테일", "하동 매실 칵테일"
    ],
    "soju": [
        "명인안동소주", "참이슬", "참이슬 (단체)", "처음처럼"
    ],
    "pasta": [
        "버섯 크림 리조또", "쉬림프 투움바 파스타", "알리오 에 올리오", "파스타면 추가(150g)", "해산물 토마토 리조또",
        "해산물 토마토 스튜 파스타", "해산물 토마토 스파게티"
    ],
    "ade_tea": [
        "복숭아 아이스티", "애플망고 에이드", "얼그레이 하이볼", "자몽리치에이드", "핑크레몬에이드"
    ],
    "sprite": [
        "스프라이트", "스프라이트 (단체)"
    ],
    "highball": [
        "얼그레이 하이볼", "유자 하이볼", "잭 애플 토닉"
    ],
    "disposable": [
        "일회용 소주컵", "일회용 종이컵", "친환경 접시 14cm", "친환경 접시 23cm"
    ],
    "cola": [
        "제로콜라", "코카콜라", "코카콜라(제로)", "콜라", "콜라 (단체)"
    ],
    "uncategorized": [
        "OPUS 2"
    ]
}

# 메뉴 특성 추가 함수
def add_menu_features(df):
    for cat, menus in menu_categories.items():
        menu_set = set(menus)  # 중복 제거 및 빠른 검색
        df[cat] = df['메뉴명'].apply(lambda x: 1 if x in menu_set else 0).astype(int)
    return df

# =========================================
# 1) 데이터 로드 & 기본 전처리
# =========================================
# 데이터 읽기 및 전처리: 날짜 변환, 키 컬럼 분리
train_data = pd.read_csv(CSV_PATH)
train_data[DATE_COL] = pd.to_datetime(train_data[DATE_COL])
train_data[KEY_COLS] = train_data['영업장명_메뉴명'].str.split('_', n=1, expand=True)

# 일별 패널 데이터 완성: 매일 데이터가 빠지지 않도록 채움 (결측 매출 = 0)
def complete_daily_panel(df_in):
    out = []
    for keys, group in df_in.groupby(KEY_COLS):
        date_range = pd.date_range(group[DATE_COL].min(), group[DATE_COL].max(), freq='D')
        reindexed = group.set_index(DATE_COL).reindex(date_range)
        reindexed.index.name = DATE_COL
        reindexed[KEY_COLS] = keys
        reindexed[TARGET_COL] = reindexed[TARGET_COL].fillna(0)  # 결측 매출 0으로 채움
        out.append(reindexed.reset_index())
    return pd.concat(out, ignore_index=True)

df_daily = complete_daily_panel(train_data[[DATE_COL] + KEY_COLS + [TARGET_COL]])
df_daily = df_daily.sort_values(KEY_COLS + [DATE_COL]).reset_index(drop=True)

# 공휴일 데이터 준비 (한국 공휴일)
years = df_daily[DATE_COL].dt.year.unique().tolist()
KR_holidays = holidays.KR(years=years)
holiday_set = set(KR_holidays.keys())

# =========================================
# 2) 특성 생성 함수
# =========================================
# 주간 데이터 생성: 주간 총/최대 매출 계산
def build_weekly(df_in):
    wk = (df_in.set_index(DATE_COL)
          .groupby(KEY_COLS + [pd.Grouper(freq='W-SUN')])[TARGET_COL]
          .agg(['sum', 'max'])
          .reset_index()
          .rename(columns={DATE_COL: '주차_끝일', 'sum': '주간_매출수량', 'max': '주간_max'}))
    wk['년'] = wk['주차_끝일'].dt.year
    wk['주'] = wk['주차_끝일'].dt.isocalendar().week.astype(int)
    wk['월'] = wk['주차_끝일'].dt.month
    wk['주차_시작일'] = wk['주차_끝일'] - pd.to_timedelta(6, unit='D')
    return wk

# 주간 특성 추가: 지연값, 롤링 통계, 공휴일 수 등
def add_weekly_feats(wk):
    # wk = add_menu_features(wk)  # Remove this line
    wk = wk.sort_values(KEY_COLS + ['주차_끝일']).copy()
    for i in range(1, 5):  # 과거 1~4주 지연값
        wk[f'w_lag_{i}'] = wk.groupby(KEY_COLS)['주간_매출수량'].shift(i)
        wk[f'w_max_lag_{i}'] = wk.groupby(KEY_COLS)['주간_max'].shift(i)
    for w in [4, 8, 12, 26]:  # 롤링 창 크기
        wk[f'w_mean_{w}'] = wk.groupby(KEY_COLS)['주간_매출수량'].transform(lambda x: x.rolling(w, min_periods=1).mean())
        wk[f'w_std_{w}'] = wk.groupby(KEY_COLS)['주간_매출수량'].transform(lambda x: x.rolling(w, min_periods=1).std())
        wk[f'w_max_mean_{w}'] = wk.groupby(KEY_COLS)['주간_max'].transform(lambda x: x.rolling(w, min_periods=1).mean())

    # 주간 공휴일 수 계산
    def week_holiday_cnt(start, end):
        days = pd.date_range(start, end, freq='D')
        return sum(d.date() in holiday_set for d in days)
    wk['주_공휴일수'] = wk.apply(lambda r: week_holiday_cnt(r['주차_시작일'], r['주차_끝일']), axis=1)

    wk['분기'] = ((wk['월'] - 1) // 3) + 1  # 분기 계산
    # 추가: 4주 전과 1주 전 주간 총 매출의 기울기
    wk['w_slope_4to1'] = (wk['w_lag_1'] - wk['w_lag_4']) / 3.0
    wk['w_slope_4to1'] = wk['w_slope_4to1'].fillna(0)
    return wk

# 일별 특성 추가: 요일, 계절, 지연값 등
def add_daily_feats(df_in):
    d = df_in.copy()
    d['년'] = d[DATE_COL].dt.year
    d['월'] = d[DATE_COL].dt.month
    d['일'] = d[DATE_COL].dt.day
    d['요일'] = d[DATE_COL].dt.dayofweek
    d['주'] = d[DATE_COL].dt.isocalendar().week.astype(int)
    d['공휴일여부'] = d[DATE_COL].dt.date.astype(object).isin(holiday_set).astype(int)
    d['휴가철'] = d['월'].isin([7, 8, 12, 1, 2]).astype(int)
    d['계절'] = d['월'].apply(season)
    for i in range(1, 15):  # 과거 1~14일 지연값
        d[f'd_lag_{i}'] = d.groupby(KEY_COLS)[TARGET_COL].shift(i)
    for i in range(1, 5):  # 과거 동일 요일 지연값 (7일 간격)
        d[f'd_lag_same_day_{i}'] = d.groupby(KEY_COLS)[TARGET_COL].shift(7 * i)
    d['week_end'] = d[DATE_COL].dt.to_period('W-SUN').dt.end_time.dt.floor('D')
    same_day_lags = [f'd_lag_same_day_{i}' for i in range(1, 5)]
    d['dow_min'] = d[same_day_lags].min(axis=1).fillna(0)  # 요일별 최소값
    d['dow_max'] = d[same_day_lags].max(axis=1).fillna(0)  # 요일별 최대값
    # 롤링 최소/최대 (과거 28일)
    d['shifted_sales'] = d.groupby(KEY_COLS)[TARGET_COL].shift(1)
    def calc_rolling_min_max(g):
        return pd.DataFrame({
            'overall_min_28': g['shifted_sales'].rolling(28, min_periods=1).min().fillna(0),
            'overall_max_28': g['shifted_sales'].rolling(28, min_periods=1).max().fillna(0)
        })
    rolling_df = d.groupby(KEY_COLS, group_keys=False).apply(calc_rolling_min_max, include_groups=False)
    d = d.join(rolling_df)
    # daily_std_7 추가
    d['daily_std_7'] = d.groupby(KEY_COLS)[TARGET_COL].shift(1).rolling(7, min_periods=1).std().fillna(0)
    # dow_avg_ratio 추가
    d['dow_avg_ratio'] = d.groupby(KEY_COLS + ['요일'])[TARGET_COL].transform(lambda x: x.shift(1).mean()) / d.groupby(KEY_COLS)[TARGET_COL].transform(lambda x: x.shift(1).mean())
    d['dow_avg_ratio'] = d['dow_avg_ratio'].fillna(1)
    # 추가: 해당 요일에서 4주 전과 1주 전 해당 요일의 기울기
    d['dow_slope_4to1'] = (d['d_lag_same_day_1'] - d['d_lag_same_day_4']) / 3.0
    d['dow_slope_4to1'] = d['dow_slope_4to1'].fillna(0)
    d = d.drop('shifted_sales', axis=1)
    return d

# 주간 특성을 일별 데이터에 병합
def add_weekly_feats_to_daily(daily_df, weekly_df):
    weekly_df = weekly_df.rename(columns={'주차_끝일': 'week_end'})
    # Exclude menu category columns from merge_cols as they are added later
    merge_cols = [c for c in weekly_df.columns if c not in KEY_COLS + ['week_end', '년', '월', '주', '분기', '주간_매출수량', '주간_max'] + list(menu_categories.keys())]
    merged = daily_df.merge(weekly_df[KEY_COLS + ['week_end'] + merge_cols], on=KEY_COLS + ['week_end'], how='left')
    return merged

# =========================================
# 3) 검증 블록 정의
# =========================================
# 데이터 분할: 마지막 35일 검증 (28일 입력 + 7일 타겟)
max_date = df_daily[DATE_COL].max()
val_block_start = max_date - pd.Timedelta(days=34)
val_input_start = val_block_start
val_input_end = max_date - pd.Timedelta(days=7)
val_target_start = val_input_end + pd.Timedelta(days=1)
val_target_end = max_date

train_df = df_daily[df_daily[DATE_COL] < val_block_start].copy()  # 학습 데이터
hist_28 = df_daily[(df_daily[DATE_COL] >= val_input_start) & (df_daily[DATE_COL] <= val_input_end)].copy()  # 검증 입력 (28일)

# =========================================
# 4) 모델 학습
# =========================================
# 주간 모델 학습 데이터 준비
wk_train = add_weekly_feats(build_weekly(train_df))
wk_train['next_week_max'] = wk_train.groupby(KEY_COLS)['주간_max'].shift(-1)  # 다음 주 최대 매출
train_w = wk_train.dropna(subset=['next_week_max']).copy()
wk_val = add_weekly_feats(build_weekly(hist_28))
wk_val['next_week_max'] = wk_val.groupby(KEY_COLS)['주간_max'].shift(-1)
wk_val = wk_val.dropna(subset=['next_week_max']).copy()

# 주간 특성 컬럼 정의
week_feat_cols = [c for c in train_w.columns
                  if c not in (KEY_COLS + ['주차_끝일', '주차_시작일', '주간_매출수량', '주간_max', 'next_week_max'])]

# 주간 최대 매출 모델 학습 (CatBoost, MAE 손실)
Xw_tr_max, yw_tr_max = train_w[week_feat_cols], train_w['next_week_max']
Xw_ev_max, yw_ev_max = wk_val[week_feat_cols], wk_val['next_week_max']

m_week_max = CatBoostRegressor(
    task_type='CPU',
    depth=8,
    learning_rate=0.05,
    iterations=10000,
    loss_function='MAE',
    eval_metric='MAE',
    random_seed=RANDOM_SEED + 3,
    bootstrap_type='No',
    od_type='Iter',
    od_wait=300
)
m_week_max.fit(
    Pool(Xw_tr_max, yw_tr_max),
    eval_set=Pool(Xw_ev_max, yw_ev_max),
    use_best_model=True,
    verbose=200
)
print(f"[WEEK MAX] best_iteration={m_week_max.get_best_iteration()}, best_val_MAE={m_week_max.get_best_score()['validation']['MAE']:.4f}")
if SAVE_FILES:
    m_week_max.save_model("week_max_model.cbm")

# 주간 최대 예측 성능 평가
wk_val['pred_next_week_max'] = np.clip(m_week_max.predict(wk_val[week_feat_cols]), 1, None)
mae_max = mae(wk_val['next_week_max'], wk_val['pred_next_week_max'])
mean_weekly_max = wk_val['next_week_max'].mean()
relative_error_max = (mae_max / mean_weekly_max) * 100 if mean_weekly_max > 0 else np.nan
print(f"[WEEK MAX PREDICTION] MAE: {mae_max:.4f}, Mean weekly_max: {mean_weekly_max:.2f}, Relative Error: {relative_error_max:.2f}%")

# 메뉴별 성능 (상위 5개 출력)
menu_metrics = wk_val.groupby(KEY_COLS).apply(lambda g: pd.Series({
    'MAE_max': mae(g['next_week_max'], g['pred_next_week_max']),
    'Mean_max': g['next_week_max'].mean(),
    'Relative_Error_max': (mae(g['next_week_max'], g['pred_next_week_max']) / g['next_week_max'].mean() * 100) if g['next_week_max'].mean() > 0 else np.nan
})).reset_index()
print("\n[Menu-level Max Prediction Performance (Top 5)]")
print(menu_metrics.head().to_string(index=False))

# 일별 모델 학습
d_train = add_daily_feats(train_df)
wk_train = add_weekly_feats(build_weekly(train_df))
d_train = add_weekly_feats_to_daily(d_train, wk_train)
d_val = add_daily_feats(hist_28)
wk_for_val = add_weekly_feats(build_weekly(hist_28))
d_val = add_weekly_feats_to_daily(d_val, wk_for_val)

# Add menu features after merging weekly features
d_train = add_menu_features(d_train)
d_val = add_menu_features(d_val)


train_d_nonnull = d_train.copy()
val_d_nonnull = d_val.copy()

# 일별 특성 컬럼 정의 (지정한 피처만 사용, week_end 제외)
daily_feat_cols = [
    'daily_std_7', '요일', 'dow_avg_ratio', 'd_lag_2', 'dow_max', 'd_lag_1', 'd_lag_3',
    'd_lag_4', '일', 'd_lag_5', 'd_lag_6', 'd_lag_same_day_1', 'd_lag_7',
    'd_lag_same_day_4', '주', 'd_lag_14', 'overall_max_28', 'd_lag_same_day_3', 'd_lag_12',
    'd_lag_10', 'd_lag_11', 'd_lag_9', 'd_lag_same_day_2', '공휴일여부', 'd_lag_13',
    'd_lag_8', '휴가철', 'dow_slope_4to1'
]
week_specific_feats = [c for c in week_feat_cols if c not in ['년', '월', '주', '분기']]
all_feat_cols = daily_feat_cols + week_specific_feats + list(menu_categories.keys())

Xd_tr, yd_tr = train_d_nonnull[all_feat_cols], train_d_nonnull[TARGET_COL]
Xd_ev, yd_ev = val_d_nonnull[all_feat_cols], val_d_nonnull[TARGET_COL]

cat_cols = ['계절'] + list(menu_categories.keys())  # 범주형 컬럼 (계절 + 메뉴 카테고리)
cat_idx_tr = [Xd_tr.columns.get_loc(c) for c in cat_cols if c in Xd_tr.columns]
cat_idx_ev = [Xd_ev.columns.get_loc(c) for c in cat_cols if c in Xd_ev.columns]

# 타겟 0 제외 (MAPE 계산 위해)
mask_tr_nz = yd_tr != 0
mask_ev_nz = yd_ev != 0
Xd_tr_nz, yd_tr_nz = Xd_tr[mask_tr_nz], yd_tr[mask_tr_nz]
Xd_ev_nz, yd_ev_nz = Xd_ev[mask_ev_nz], yd_ev[mask_ev_nz]

print(f"Xd_tr_nz shape: {Xd_tr_nz.shape}, yd_tr_nz shape: {yd_tr_nz.shape}")
print(f"Xd_ev_nz shape: {Xd_ev_nz.shape}, yd_ev_nz shape: {Xd_ev_nz.shape}")

if len(Xd_tr_nz) < 10:
    raise ValueError("학습 데이터가 너무 적습니다.")

# 일별 모델 학습 (CatBoost, MAPE 손실)
m_daily = CatBoostRegressor(
    task_type='CPU',
    depth=10,
    learning_rate=0.05,
    iterations=10000,
    loss_function='MAPE',
    eval_metric='SMAPE',
    random_seed=RANDOM_SEED + 1,
    bootstrap_type='No',
    od_type='Iter',
    od_wait=400
)
m_daily.fit(
    Pool(Xd_tr_nz, yd_tr_nz, cat_features=cat_idx_tr),
    eval_set=Pool(Xd_ev_nz, yd_ev_nz, cat_features=cat_idx_ev),
    use_best_model=True,
    verbose=200
)
print(f"[DAILY] best_iteration={m_daily.get_best_iteration()}, best_val_SMAPE={m_daily.get_best_score()['validation']['SMAPE']:.4f}")
if SAVE_FILES:
    m_daily.save_model("daily_model.cbm")

# =========================================
# 5) 검증 7일 예측 - 상한 클리핑 제거
# =========================================
# 다음 7일 예측 함수 (상한 클리핑 제거)
def predict_next_7days_from_block_no_upper_clip(history_28, target_start, target_end):
    last_week_end = (target_start - pd.Timedelta(days=1)).to_period('W-SUN').end_time.floor('D')
    wk_cur_full = add_weekly_feats(build_weekly(history_28))
    cur_wk = wk_cur_full[wk_cur_full['주차_끝일'] == last_week_end].copy()
    if cur_wk.empty:
        return pd.DataFrame(columns=['영업장명_메뉴명', DATE_COL, '예측수량'])

    Xw_cur = cur_wk[week_feat_cols]
    cur_wk['pred_next_week_max'] = np.clip(m_week_max.predict(Xw_cur), 1, None)  # 주간 최대 예측

    pred_days = pd.date_range(target_start, target_end, freq='D')
    out = []

    for _, r in cur_wk.iterrows():
        store, menu = r['영업장명'], r['메뉴명']
        weekly_max = float(r['pred_next_week_max'])

        # 과거 요일별 통계
        hist_key = history_28[(history_28['영업장명'] == store) & (history_28['메뉴명'] == menu)].copy().sort_values(DATE_COL)
        hist_key['요일'] = hist_key[DATE_COL].dt.dayofweek
        dow_stats = hist_key.groupby('요일')[TARGET_COL].agg(['min', 'max']).reset_index()
        overall_min = hist_key[TARGET_COL].min()
        overall_max = hist_key[TARGET_COL].max()

        feat_rows = []
        weekly_feats = {c: r[c] for c in week_specific_feats}

        for d in pred_days:
            dow = d.dayofweek
            new = {
                '영업장명': store, '메뉴명': menu, DATE_COL: d,
                '년': d.year, '월': d.month, '일': d.day,
                '요일': dow, '주': d.isocalendar().week,
                '공휴일여부': int(d.date() in holiday_set),
                '휴가철': int(d.month in [7, 8, 12, 1, 2]),
                '계절': season(d.month),
                'week_end': pd.Timestamp(d).to_period('W-SUN').end_time.floor('D')
            }
            for i in range(1, 15):  # 지연값 채움
                lag_date = d - timedelta(days=i)
                v = hist_key.loc[hist_key[DATE_COL] == lag_date, TARGET_COL]
                new[f'd_lag_{i}'] = v.iloc[0] if not v.empty else np.nan
            for j in range(1, 5):
                lag_date_same_day = d - timedelta(days=7 * j)
                v_same_day = hist_key.loc[hist_key[DATE_COL] == lag_date_same_day, TARGET_COL]
                new[f'd_lag_same_day_{j}'] = v_same_day.iloc[0] if not v_same_day.empty else np.nan
            dow_row = dow_stats[dow_stats['요일'] == dow]
            new['dow_min'] = dow_row['min'].values[0] if not dow_row.empty else overall_min
            new['dow_max'] = dow_row['max'].values[0] if not dow_row.empty else overall_max
            new['overall_min_28'] = overall_min
            new['overall_max_28'] = overall_max
            # daily_std_7 추가
            hist_key_sorted = hist_key.sort_values(DATE_COL)
            recent_7 = hist_key_sorted[hist_key_sorted[DATE_COL] <= d - timedelta(days=1)].tail(7)
            new['daily_std_7'] = recent_7[TARGET_COL].std() if len(recent_7) >= 1 else 0
            # dow_avg_ratio 추가
            dow_avg = hist_key[hist_key['요일'] == dow][TARGET_COL].mean()
            overall_avg = hist_key[TARGET_COL].mean()
            new['dow_avg_ratio'] = dow_avg / overall_avg if overall_avg != 0 else 1
            # 추가: 해당 요일에서 4주 전과 1주 전 해당 요일의 기울기
            new['dow_slope_4to1'] = (new['d_lag_same_day_1'] - new['d_lag_same_day_4']) / 3.0 if not pd.isna(new['d_lag_same_day_1']) and not pd.isna(new['d_lag_same_day_4']) else 0
            new.update(weekly_feats)
            feat_rows.append(new)

        Xd_cur = pd.DataFrame(feat_rows)
        Xd_cur = add_menu_features(Xd_cur)  # 예측 시에도 메뉴 특성 추가
        for c in all_feat_cols:  # 누락 컬럼 채움
            if c not in Xd_cur.columns:
                Xd_cur[c] = np.nan
        Xd_cur = Xd_cur[all_feat_cols]
        cat_idx_cur = [Xd_cur.columns.get_loc(c) for c in cat_cols if c in Xd_cur.columns]

        daily_pred = np.clip(m_daily.predict(Pool(Xd_cur, cat_features=cat_idx_cur)), 1, None)  # 일별 예측

        # 클리핑: 요일별 최소 클리핑만 적용 (상한 클리핑 제거)
        for i, d in enumerate(pred_days):
            dow = d.dayofweek
            dow_row = dow_stats[dow_stats['요일'] == dow]
            lower = dow_row['min'].values[0] if not dow_row.empty else overall_min
            daily_pred[i] = np.clip(daily_pred[i], max(lower, 1), None)

        out += [{
            '영업장명_메뉴명': f'{store}_{menu}',
            DATE_COL: d,
            '예측수량': int(round(p))
        } for d, p in zip(pred_days, daily_pred)]

    return pd.DataFrame(out)

# 상한 클리핑 제거한 예측 수행
pred_7_no_upper_clip = predict_next_7days_from_block_no_upper_clip(hist_28, val_target_start, val_target_end)

# =========================================
# 6) SMAPE 계산
# =========================================
# 실제 값 준비
val_true = (df_daily[(df_daily[DATE_COL] >= val_target_start) & (df_daily[DATE_COL] <= val_target_end)]
            .assign(영업장명_메뉴명=lambda x: x['영업장명'] + '_' + x['메뉴명'])
            [[DATE_COL, '영업장명_메뉴명', TARGET_COL]])

# 예측과 병합
eval_df_no_upper_clip = val_true.merge(
    pred_7_no_upper_clip.rename(columns={'예측수량': 'pred'}),
    on=[DATE_COL, '영업장명_메뉴명'], how='left'
).fillna({'pred': 0})

score_no_upper_clip = smape_excl_zero_clip1(eval_df_no_upper_clip[TARGET_COL].values, eval_df_no_upper_clip['pred'].values)
print(f"[VAL 35일, 상한 클리핑 제거] SMAPE (28 입력 → 다음 7일, true==0 제외, pred>=1 clip): {score_no_upper_clip:.3f}")

# =========================================
# 7) 결과 저장
# =========================================
if SAVE_FILES:
    pred_7_no_upper_clip.to_csv("val_last7_predictions_no_upper_clip.csv", index=False)
    eval_df_no_upper_clip.to_csv("val_last7_eval_join_no_upper_clip.csv", index=False)
    menu_metrics.to_csv("menu_max_metrics.csv", index=False)
    print("Saved: val_last7_predictions_no_upper_clip.csv / val_last7_eval_join_no_upper_clip.csv / menu_max_metrics.csv")
    print("Saved models: daily_model.cbm / week_max_model.cbm")