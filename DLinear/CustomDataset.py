import pandas as pd
import numpy as np

import holidays

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler


class Dataset_Custom(Dataset):
    def __init__(self, root_path:str, file_name:str,
                 flag:str='train', len_val:int=0, scale:bool = True,
                 lookback_window = 28, prediction_window = 7
                 ):
        
        # 생성할 데이터셋의 성격
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        
        # 기본 멤버변수 정의
        self.fpath = root_path + file_name  # 파일 경로
        self.LOOKBACK_WINDOW = lookback_window  # 학습 크기
        self.PREDICT_WINDOW = prediction_window # 예측 크기
        self.dset_type = type_map[flag] # 데이터셋 타입 (type_map 참고)
        if self.dset_type == 1:
            assert (len_val >= self.PREDICT_WINDOW + self.LOOKBACK_WINDOW), "* Invalid validation set length! Will cause scaler or dataloader problem!"
        self.len_val = len_val  # Validation set 크기
        self.scale = scale  # 스케일링 여부
        #######
        
        # 데이터셋 불러오기 및 스케일링
        self.__read_data__()
        #######
        
        # 피처 테이블 생성
        self.n_cols = self.data_X.shape[1]
        self.embed_dayofweek_()
        self.embed_month_()
        self.find_holiday_()
        self.make_decay_(0.001)        
        #######
        
        # 텐서로 변환
        self.data_X = torch.tensor(self.data_X, dtype=torch.float32)
        self.data_y = torch.tensor(self.data_y, dtype=torch.float32)
        self.day_sin_lst = torch.tensor(self.day_sin_lst, dtype=torch.float32)
        self.day_cos_lst = torch.tensor(self.day_cos_lst, dtype=torch.float32)
        self.holiday_lst = torch.tensor(self.holiday_lst, dtype=torch.float32)
        self.decay_lst = torch.tensor(self.decay_lst, dtype=torch.float32)
        self.month_sin_lst = torch.tensor(self.month_sin_lst, dtype=torch.float32)
        self.month_cos_lst = torch.tensor(self.month_cos_lst, dtype=torch.float32)
        #######
        
    def __read_data__(self):
        # CSV파일 데이터프레임으로 불러오기
        df_raw = pd.read_csv(self.fpath)
        
        # 데이터타입 변경 및 테이블 reshape (Column에 메뉴, Row에 날짜 -> Submission 형식과 동일)
        df_raw['영업일자'] = pd.to_datetime(df_raw['영업일자'], format='%Y-%m-%d')
        
        df = df_raw.pivot_table(index='영업일자',
                                columns='영업장명_메뉴명',
                                values='매출수량')  # 기대 shape: (532,193)
        
        #######
        
        # 테이터셋 성격에 따라 시작 / 종료 지점 변경
        start_lst = [0, len(df)-self.len_val, 0]
        end_lst = [len(df)-self.len_val, len(df), self.LOOKBACK_WINDOW]
        
        start = start_lst[self.dset_type]
        end = end_lst[self.dset_type]
        #######
        
        data = df.to_numpy()
        target = data[start:end]
        
        if self.scale:
            # 스케일러는 학습 데이터로 피팅
            self.scaler_fit(data[start_lst[0]:end_lst[0]])
            target = self.scaler_transform(target)
        
        # 처리된 데이터셋을 멤버 변수로 저장
        
        self.data_X = target # shape: (샘플 요일 수, 193)
        self.data_y = target
        self.data_stamp = df.index.to_list()[start:end]
        self.data_col = np.vstack(df.columns.str.split('_', expand=True))
        #######
    
    def __getitem__(self, index):
        # 입력 인덱스에 따라 시퀀스 시작, 종료 지점 인덱싱
        l_begin = index
        l_end = index + self.LOOKBACK_WINDOW
        t_begin = l_end
        t_end = l_end + self.PREDICT_WINDOW
        #######
        # 데이터 슬라이싱
        seq_x_sales = self.data_X[l_begin:l_end] # (28,193)
        seq_x_max = seq_x_sales.max(dim=0)[0].repeat(28,1)  # (28,193)
        seq_x_min = seq_x_sales.min(dim=0)[0].repeat(28,1)  # (28,193)
        seq_x_mean = seq_x_sales.mean(dim=0).repeat(28,1)   # (28,193)
        seq_x_total = seq_x_sales.sum(dim=0).repeat(28,1)   # (28,193)
        
        seq_x_day_sin = self.day_sin_lst[l_begin:l_end] # (28,193)
        seq_x_day_cos = self.day_cos_lst[l_begin:l_end] # (28,193)
        seq_x_month_sin = self.month_sin_lst[l_begin:l_end] # (28,193)
        seq_x_month_cos = self.month_cos_lst[l_begin:l_end] # (28,193)
        seq_x_holiday = self.holiday_lst[l_begin:l_end] # (28,193)
        seq_x_decay = self.decay_lst    # (28,193)

        
        # seq_x = torch.stack([seq_x_sales, seq_x_max, seq_x_min, seq_x_mean, seq_x_total,
        #                      seq_x_day_sin, seq_x_day_cos, seq_x_month_sin, seq_x_month_cos,
        #                      seq_x_holiday, seq_x_decay], dim=0)
        seq_x = torch.stack([seq_x_sales,
                             seq_x_day_sin, seq_x_day_cos,
                             seq_x_holiday, seq_x_decay], dim=0)        
        seq_y = self.data_y[t_begin:t_end]
        
        #######
        return seq_x, seq_y
    
    def __len__(self):
        # test 데이터셋일때는 크기 고정되므로 따로 처리
        if self.dset_type == 2:
            return len(self.data_X)
        else:
            return len(self.data_X) - self.LOOKBACK_WINDOW - self.PREDICT_WINDOW + 1
        
    def __repr__(self):
        return f"Dataset_Custom(fpath:{self.fpath}, flag: type{self.dset_type}, len_val:{self.len_val}, scale:{self.scale}, lookback:{self.LOOKBACK_WINDOW}, prediction:{self.PREDICT_WINDOW})"
    
    
    def find_holiday_(self):
        # 공휴일 멤버변수 추가 shape: (샘플 수, 193)
        data = np.ndarray((self.data_X.shape[0], self.n_cols), dtype=np.float32)
        stamp = self.data_stamp
        
        for i, date in enumerate(stamp):
            if (date in holidays.KR()):
                data[i,:] = True
            else:
                data[i,:] = False
                
        self.holiday_lst = data    
    
    def embed_dayofweek_(self):
        # 요일 멤버변수 추가 shape: 각각 (샘플 수, 193)
        date = pd.to_datetime(self.data_stamp)
        data_sin = np.sin(2 * np.pi * date.weekday / 7).to_numpy().reshape(-1,1)
        data_cos = np.cos(2 * np.pi * date.weekday / 7).to_numpy().reshape(-1,1)
        
        self.day_sin_lst = np.full((self.data_X.shape[0], self.n_cols), data_sin)
        self.day_cos_lst = np.full((self.data_X.shape[0], self.n_cols), data_cos)
    
    def embed_month_(self):
        date = pd.to_datetime(self.data_stamp)
        data_sin = np.sin(2 * np.pi * date.month / 12).to_numpy().reshape(-1,1)
        data_cos = np.cos(2 * np.pi * date.month / 12).to_numpy().reshape(-1,1)
        
        self.month_sin_lst = np.full((self.data_X.shape[0], self.n_cols), data_sin)
        self.month_cos_lst = np.full((self.data_X.shape[0], self.n_cols), data_cos)
        
    def make_decay_(self, l=0.001):
        # 날짜별 감쇠 멤버변수 추가 shape: (28,193)
        weight = np.exp(-np.linspace(self.LOOKBACK_WINDOW-1, 0, self.LOOKBACK_WINDOW) * l).reshape(self.LOOKBACK_WINDOW, 1)
        data = np.full((self.LOOKBACK_WINDOW, self.n_cols), weight)
        self.decay_lst = data
    
    def scaler_fit(self, data):
        self.scaler = MinMaxScaler()
        self.scaler.fit(data)
    
    def scaler_transform(self, data):
        return self.scaler.transform(data)
    
    def scaler_transform_(self, scaler):
        self.data_X = torch.tensor(scaler.transform(self.data_X), dtype=torch.float32)
        self.data_y = torch.tensor(scaler.transform(self.data_y), dtype=torch.float32)
        
    def scaler_inverse(self, data):
        return self.scaler.inverse_transform(data)
    
    def scaler_inverse_(self, scaler):
        self.data_X = torch.tensor(scaler.inverse_transform(self.data_X), dtype=torch.float32)
        self.data_y = torch.tensor(scaler.inverse_transform(self.data_y), dtype=torch.float32)

def data_provider(args):
    """ 인자를 받아 데이터셋과 데이터로더 생성

    Args:
        args (NameSpace Object): Argument object containing prarmeters
    
    Parameters:
        root_path (str): 파일 폴더
        file_name (str): 파일 이름
        flag (str): 데이터셋 성격
        len_val (int): 검증 세트 길이
        sclae (bool): 스케일링 여부
        batch_size (int): 배치 사이즈(데이터로더)
        shuffle (bool): 셔플 여부(데이터로더)

    Returns:
        _type_: Dataset, DataLoader Object
    """
    dataset = Dataset_Custom(args.root_path, args.file_name,
                             args.flag, args.len_val, args.scale)
    
    dataloader = DataLoader(dataset, 
                            batch_size=args.batch_size, 
                            shuffle=args.shuffle)
    return dataset, dataloader