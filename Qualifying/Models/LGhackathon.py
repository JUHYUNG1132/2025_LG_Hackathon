import pandas as pd
import numpy as np
import glob
import datetime
import holidays
from dateutil.relativedelta import relativedelta
from sklearn.preprocessing import MinMaxScaler


def dset_loader(target:str):
    """데이터셋 로더
    폴더 명을 입력하면, 내부의 csv파일들을 찾아서 불러옵니다.

    Args:
        target (str): 목표 '폴더명' (./fpath/ 형식)

    Returns:
        단일 파일
            pd.DataFrame : 단일 파일만 존재할 경우 데이터프레임으로 반환
        복수 파일
            list : 복수 파일이 존재할 경우 데이터프레임으로 구성된 리스트 반환
    """
    dset = list()
    
    for csvfile in sorted(glob.glob(target + "*.csv", )):
        print(csvfile, 'found!')
        try:
            data = pd.read_csv(csvfile)
            data['영업일자'] = pd.to_datetime(data['영업일자'], format="%Y-%m-%d")
            dset.append(data)

        except FileNotFoundError:
            print("* error: cannot open the file")
            exit(1)
    
    if len(dset) == 1:
        print('* returning in DataFrame')
        return dset[0]
    else:
        print('* returning in list')
        return dset
    
def div_dset(dataset:pd.DataFrame)-> list:
    """데이터셋 디바이더
    원본 데이터셋을 품목별 매출 리스트로 나눕니다.

    Args:
        dataset (pd.DataFrame): 원본 데이터셋

    Returns:
        list: 품목별로 분리된 데이터셋
    """
    by_menu = list()
    for key, group in dataset.groupby('영업장명_메뉴명'):
        group.index = group['영업일자']
        by_menu.append(pd.DataFrame(group['매출수량']))
        
    return by_menu    

def rescale_dset(dataset:pd.DataFrame, scaler:MinMaxScaler=None)-> tuple:
    """데이터셋 표준화

    Args:
        dataset (pd.DataFrame): 원본 데이터셋
        scaler (StandardScaler, optional): 사용할 스케일러

    Returns:
        tuple ((StandardScaler, pd.DataFrame)): 스케일러와 표준화된 데이터
    """
    if scaler:
        pass
    else:
        scaler = MinMaxScaler()
        scaler.fit(dataset)
    
    menu_standardized = pd.DataFrame(scaler.transform(dataset)).fillna(0)
    menu_standardized.index = dataset.index
    menu_standardized.columns = dataset.columns
    
    return (scaler, menu_standardized)

def revert_dset(dataset:pd.DataFrame, scaler:MinMaxScaler)-> pd.DataFrame:
    """ 데이터셋 복원

    Args:
        dataset (pd.DataFrame): 표준화된 데이터셋
        scaler (StandardScaler): 표준화 한 스케일러 모델

    Returns:
        pd.DataFrame: 복원된 데이터셋
    """
    menu_reverted = pd.DataFrame(scaler.inverse_transform(dataset[dataset >= 0.1 | dataset <= -0.1])).fillna(0)
    menu_reverted.index = dataset.index
    menu_reverted.columns = dataset.columns
    
    return menu_reverted

def get_weekends(start_date_str:str = '2023-01-01', end_date_str:str = '2024-06-15', return_list:bool = True):
    """ 지정 기간 내의 주말 데이터 생성
    기간 내의 주말 정보를 불러와
    1. 주말로만 이루어진 리스트
    혹은
    2. 전체 기간에 대해 boolean 값으로 이루어진 DataFrame
    을 반환합니다.

    Args:
        start_date_str (str, optional): 시작일. Defaults to '2023-01-01'.
        end_date_str (str, optional): 종료일. Defaults to '2024-06-15'.
        return_list (bool, optional): 리스트로 반환 여부. Defaults to True.

    Returns:
        return_list == True 일 경우
            list : 기간 내 주말로 이루어진 리스트
        return_list == False 일 경우
            pd.DataFrame : 전체 기간에 대해 주말만 True인 필터 DataFrame 반환
    """
    start_date = datetime.date.fromisoformat(start_date_str)
    end_date = datetime.date.fromisoformat(end_date_str)
    
    days = pd.date_range(start_date, end_date)
    weekends = pd.to_datetime(days[(days.day_of_week==5) | (days.day_of_week == 6)], format="%Y-%m-%d").strftime("%Y-%m-%d").to_list()
    
    if return_list:
        return weekends
    else:
        weekends_df = pd.DataFrame(index=days)
        weekends_df['is_weekend'] = (weekends_df.index.dayofweek == 5) | (weekends_df.index.dayofweek == 6)
        return weekends_df
    
def get_holidays(start_date_str:str = '2023-01-01', end_date_str:str = '2024-06-15', return_list:bool = True):
    """ 지정 기간 내의 공휴일 데이터 생성
    기간 내의 공휴일 정보를 불러와
    1. 공휴일로만 이루어진 리스트
    혹은
    2. 전체 기간에 대해 boolean 값으로 이루어진 DataFrame을 반환합니다

    Args:
        start_date_str (str, optional): 시작일. Defaults to '2023-01-01'.
        end_date_str (str, optional): 종료일. Defaults to '2024-06-15'.
        return_list (bool, optional): 리스트로 반환 여부. Defaults to True.

    Returns:
        return_list == True 일 경우
            list : 기간 내 공휴일로 이루어진 리스트
        return_list == False 일 경우
            pd.DataFrame : 전체 기간에 대해 공휴일만 True인 필터 DataFrame 반환
    """
    start_date = datetime.date.fromisoformat(start_date_str)
    end_date = datetime.date.fromisoformat(end_date_str)
    
    days = pd.date_range(start_date, end_date)
    holidays_lst = list()
    
    kr_holidays = holidays.KR(years=range(start_date.year, end_date.year + 1))
    current_date = start_date
    while current_date <= end_date:
        if current_date in kr_holidays.keys():
            holidays_lst.append(current_date.strftime("%Y-%m-%d"))
        current_date += datetime.timedelta(days=1)
        
    if return_list:
        return holidays_lst
    else:
        holidays_df = pd.DataFrame(index=days)
        holidays_df['is_holiday'] = holidays_df.index.isin(holidays_lst)
        return holidays_df
    
def get_offdays_df(start_date_str:str = '2023-01-01', end_date_str:str = '2024-06-15')->pd.DataFrame:
    """휴일 정보를 데이터프레임으로 반환합니다

    Args:
        start_date_str (str, optional): 시작일. Defaults to '2023-01-01'.
        end_date_str (str, optional): 종료일. Defaults to '2024-06-15'.

    Returns:
        pd.DataFrame: 휴일 정보
    """
    holiday_df = get_holidays(start_date_str, end_date_str, return_list=False)
    weekend_df = get_weekends(start_date_str, end_date_str, return_list=False)
    
    return holiday_df['is_holiday'] | weekend_df['is_weekend']
    
def identify_seasonal_classes_monthly(
    menu: pd.DataFrame,
    threshold_sales_ratio: float = 0.375, # 전체 매출의 35% 이상
    threshold_monthly_avg: float = 1.20, # 연평균 월간 매출의 120% 이상
    min_months_for_class1: int = 3 # 최소 3개월 이상 지속
) -> bool:
    """계절성이 존재하는지 확인하는 함수
    월별 평균 매출을 기준으로
    월 매출이 (평균 * threshold_monthly_avg) 이상이고 3개월 이상 연속하면 Class 1
    그 중, 해당 기간의 (매출 지분 >= threshold_sales_ratio) 이면 Class2 로
    Class 2 항목들은 주기성을 가지는 것으로 반환합니다.

    Args:
        menu (pd.DataFrame): 단일 품목의 매출 데이터
        threshold_sales_ratio (float, optional): 매출 지분의 Threshold, Class 2 결정 . Defaults to 0.375.
        threshold_monthly_avg (float, optional): 월 평균 매출의 Threshold, Class 1 결정. Defaults to 1.20.
        min_months_for_class1 (int, optional): 연속 기간의 Threshold, Class 1 결정. Defaults to 3.

    Returns:
        dict: bool
    """

    monthly_sales = menu['매출수량'].resample('ME').mean()
    
    annual_monthly_avg = monthly_sales.mean()
    
    class1_months_idx = monthly_sales[monthly_sales > annual_monthly_avg * threshold_monthly_avg].index
    
    if class1_months_idx.empty:
        return False
    
    possible_class1 = []
    current_start = class1_months_idx[0]
    current_end = current_start
    
    for i in range(1, len(class1_months_idx)):
        if class1_months_idx[i].month == (current_end + relativedelta(months=1)).month:
            current_end = class1_months_idx[i]
        else:
            possible_class1.append({'start': current_start, 'end': current_end})
            current_start = class1_months_idx[i]
            current_end = current_start
    possible_class1.append({'start': current_start, 'end': current_end})
    
    # Class 1
    class1_periods = [
        p for p in possible_class1
        if (p['end'].year - p['start'].year) * 12 + p['end'].month - p['start'].month + 1 >= min_months_for_class1
    ]

    total_sales = menu['매출수량'].sum()
    
    for period in class1_periods:
        period_start = period['start']
        period_end = period['end'] + pd.offsets.MonthEnd(0)
        
        period_sales = menu.loc[period_start:period_end, '매출수량'].sum()
        
        if (period_sales / total_sales) > threshold_sales_ratio:
            # Class 2
            return True
    
        else:
            return False
    return False

def make_samples(t_dataset:pd.DataFrame, LookBack_Window:int=28, Predict_Window:int=7, extra_feat:bool = True, test = False) ->tuple:
    """데이터셋 시계열 분해 (XGBoost전용)

    Args:
        t_dataset (pd.DataFrame): 원본 매출 데이터셋
        LookBack_Window (int, optional): 샘플 당 날짜 수. Defaults to 28.
        Predict_Window (int, optional): 예측할 날짜 수. Defaults to 7.
        extra_feat (bool, optional): 파생변수 포함 여부. Defaults to True.

    Returns:
        (np.ndarray, np.ndarray): 분해된 데이터셋 row-> m sample, column -> n days
    """
    X_trains = []
    y_trains = []
    
    if ~test:
        if extra_feat:
            for i in range(len(t_dataset) - LookBack_Window - Predict_Window + 1):
                X_trains.append(t_dataset.iloc[i:i+LookBack_Window, :].to_numpy().flatten())
                y_trains.append(t_dataset.iloc[i+LookBack_Window:i+LookBack_Window+Predict_Window, 0].to_numpy().flatten())

        else:
            for i in range(len(t_dataset) - LookBack_Window - Predict_Window + 1):
                X_trains.append(t_dataset.iloc[i:i+LookBack_Window, 0:1].to_numpy().flatten())
                y_trains.append(t_dataset.iloc[i+LookBack_Window:i+LookBack_Window+Predict_Window, 0].to_numpy().flatten())        

        return np.array(X_trains), np.array(y_trains)
    
    else:
        if extra_feat:
            return t_dataset.iloc[0:28,:].to_numpy().flatten(), None
        else:
            return t_dataset.iloc[0:28,0:1].to_numpy().flatten(), None

def set_param_submission_name(name:str='Submission.csv'):
    Submission_File = Submission_Path + name
    print('set Submission to: ', Submission_File)
    return Submission_File

def smape_for_xgboost(preds:np.array, dtrain:np.array)-> np.array:

    labels = dtrain.flatten()
    preds_valid = preds[dtrain != 0]
    dtrain_valid = dtrain[dtrain != 0]
    
    epsilon = 1e-7
    numerator = np.abs(preds_valid - dtrain_valid)
    denominator = (np.abs(dtrain_valid) + np.abs(preds_valid)) / 2 + epsilon
    smape = np.mean(numerator / denominator)
    return smape

Root_Path = './'
Train_Path = Root_Path + 'train/'
Test_Path = Root_Path + 'test/'
Submission_Path = Root_Path + 'Submission/'
Sample_Path = Submission_Path + 'sample_submission.csv'
Submission_File = Submission_Path + 'Foo.csv'

if __name__ == '__main__':
    print("LG Hackathon")