import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

from sklearn.preprocessing import MinMaxScaler

import holidays

class Dataset_Custom(Dataset):
    """ 학습에 사용되는 데이터셋 클래스입니다
    """
    def __init__(self, root_path:str, file_name:str, target_col:int,
                 flag:str='train', len_val:int=0, scale:bool = True,
                 lookback_window = 28, prediction_window = 7):
        """ 학습에 사용되는 데이터셋 클래스입니다
        
        Args:
            root_path (str): 폴더명
            file_name (str): 파일명
            target_col (int): 타겟 메뉴 명
            flag (str, optional): 데이터셋 성격. Defaults to 'train'.
            len_val (int, optional): 검증셋 길이. Defaults to 0.
            scale (bool, optional): 스케일링 여부. Defaults to True.
            lookback_window (int, optional): 입력 시퀀스 길이. Defaults to 28.
            prediction_window (int, optional): 출력 시퀀스 길이. Defaults to 7.
        """
        
        # 생성할 데이터셋의 성격
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        
        self._type = type_map[flag]
        self.len_val = len_val
        self.id = target_col
        self._LOOKBACK = lookback_window
        self._PREDICT = prediction_window
        
        self.__read_data__(root_path + file_name)
        
        if scale:
            self.scaler = MinMaxScaler()
            self.sales = self.scaler.fit_transform(self.sales)
        else:
            self.scaler = None
            
        self.day_sin_lst, self.day_cos_lst = self.embed_dayofweek(self.date)
        self.holiday_lst = self.find_holiday(self.date) 
        self.week_sin_lst, self.week_cos_lst = self.get_weeknumber(self.date)
                

    def __read_data__(self, fpath):
        df = pd.read_csv(fpath, parse_dates=['영업일자'])
        df['menu_id']= pd.factorize(df.영업장명_메뉴명)[0]
        data = df[df.menu_id==self.id]
        
        s_idx = [0, len(data)-self.len_val-self._LOOKBACK, 0][self._type]
        e_idx = [len(data)-self.len_val, len(data), 28][self._type]
        data = data[s_idx:e_idx]
        
        self._raw = data
        self._raw['매출수량'] = self._raw['매출수량'].clip(lower=0)
        
        self.sales = data.매출수량.values.reshape(-1,1)
        
        if (len(self._raw)<35) & (self._type!=0):
            self.date = pd.concat([self._raw['영업일자'], 
                                   pd.Series([self._raw['영업일자'].max() + pd.Timedelta(days=i) for i in range(1, self._PREDICT+1)])
                                   ], axis=0)
        else:
            self.date = self._raw['영업일자']
        
        
    def __getitem__(self, index):
        l_begin = index
        l_end = index + self._LOOKBACK
        t_end = l_end + self._PREDICT
        
        # 28일 + 7일 (총 35일 외부변수 포함)
        seq_sales = self.sales[l_begin:l_end]   # 과거 매출
        seq_sales_future = np.full((self._PREDICT, 1), -1)  # 미래 매출은 dummy
        
        sales_all = np.concatenate([seq_sales, seq_sales_future], axis=0)
        
        day_sin_all = self.day_sin_lst[l_begin:t_end].reshape(-1, 1)
        day_cos_all = self.day_cos_lst[l_begin:t_end].reshape(-1, 1)
        holiday_all = self.holiday_lst[l_begin:t_end].reshape(-1, 1)
        week_sin_all = self.week_sin_lst[l_begin:t_end].reshape(-1,1)
        week_cos_all = self.week_cos_lst[l_begin:t_end].reshape(-1,1)
        
        # 입력: 매출(과거28+dummy7) + 외부변수(35일)
        seq_x = torch.tensor(
            np.concatenate([sales_all, day_sin_all, day_cos_all, week_sin_all, week_cos_all, holiday_all], axis=-1),
            dtype=torch.float32
        )
        
        # 출력: 미래 매출 (7일)
        seq_y = torch.tensor(self.sales[l_end:t_end], dtype=torch.float32)
        
        return seq_x, seq_y.squeeze(-1)
        
    def __len__(self):
        return len(self._raw) - self._LOOKBACK - self._PREDICT + 1
    
    def __repr__(self):
        return (f"Dataset_Custom(id:{self.id},type:{self._type},len_val:{self.len_val},scale:{self.scaler})")
    
    def find_holiday(self, date):
        data = np.ndarray((date.shape[0], 1), dtype=np.float32)
        
        for i, d in enumerate(date):
            if (d in holidays.KR()):
                data[i,:] = True
            else:
                data[i,:] = False
                
        return data
    
    def embed_dayofweek(self, date):
        dow = date.dt.dayofweek.values
        day_sin = np.sin(2 * np.pi * dow / 7).reshape(-1,1)
        day_cos = np.cos(2 * np.pi * dow / 7).reshape(-1,1)
        return day_sin, day_cos
    
    def get_weeknumber(self, date):
        woy = date.dt.isocalendar().week.values
        week_sin = np.sin(2 * np.pi * woy / 52).reshape(-1,1)
        week_cos = np.cos(2 * np.pi * woy / 52).reshape(-1,1)
        return week_sin, week_cos
    
    def inverse_transform(self, data:torch.Tensor):
        """ 스케일링 복원

        Args:
            data (torch.Tensor): shape (Batch, Predict)

        Returns:
            np.array: rescaled data
        """
        return np.concat([self.scaler.inverse_transform(x.reshape(-1,1)) for x in data], axis=1).T
    
    
    
class Dataset_Custom_Revised(Dataset):
    """ 여러개의 메뉴를 한번에 제공
    """
    def __init__(self, root_path:str, file_name:str, target_cols:list, features:list,
                 flag:str='train', len_val:int=0, scale:bool = True,
                 lookback_window = 28, prediction_window = 7):
        """ 학습에 사용되는 데이터셋 클래스입니다
        
        Args:
            root_path (str): 폴더명
            file_name (str): 파일명
            target_col (list): 타겟 메뉴 리스트
            flag (str, optional): 데이터셋 성격. Defaults to 'train'.
            len_val (int, optional): 검증셋 길이. Defaults to 0.
            scale (bool, optional): 스케일링 여부. Defaults to True.
            lookback_window (int, optional): 입력 시퀀스 길이. Defaults to 28.
            prediction_window (int, optional): 출력 시퀀스 길이. Defaults to 7.
        """
        
        # 생성할 데이터셋의 성격
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        
        assert set(features).issubset(set(['sales', 'day_cos', 'day_sin', 'holiday'])), f'invalide featrue{set(features) - set(['sales', 'day_cos', 'day_sin', 'holiday'])}'
        
        self.n_features = len(features)
        self.features = features
        
        self.ids = target_cols
        self.n_ids = len(target_cols)
        
        self._type = type_map[flag]
        self.len_val = len_val
        self._LOOKBACK = lookback_window
        self._PREDICT = prediction_window
        
        self.__read_data__(root_path + file_name)
        
        if scale:
            if self._type != 0:
                print('* Scaling non-training dataset')
            self.scaler = MinMaxScaler()
            self.sales = self.scaler.fit_transform(self.sales)
        else:
            self.scaler = None
            
        self._data = list()
        self._data.append(self.sales)
        
        if ('day_cos' in features) | ('day_sin' in features):
            if ('day_cos' in features) & ('day_sin' in features):
                self.day_sin_lst, self.day_cos_lst = self.embed_dayofweek(self.date)
                self._data.append(self.day_sin_lst)
                self._data.append(self.day_cos_lst)
            else:
                raise Exception("'day_cos' and 'day_sin' must come together!")
        if ('holiday' in features):
            self.holiday_lst = self.find_holiday(self.date)
            self._data.append(self.holiday_lst)
            
        self._data = np.concat(self._data, axis=1)
        
    def __read_data__(self, fpath):
        df = pd.read_csv(fpath, parse_dates=['영업일자'])
        df['menu_id']= pd.factorize(df.영업장명_메뉴명)[0]  # id 추가
        data = df[df.menu_id.isin(self.ids)].pivot_table(values='매출수량', index='영업일자', columns='영업장명_메뉴명')    # 테이블 회전
        
        s_idx = [0, len(data)-self.len_val-self._LOOKBACK, 0][self._type]
        e_idx = [len(data)-self.len_val, len(data), 28][self._type]
                
        self._raw = data[s_idx:e_idx]    # 인덱싱
        self._raw = self._raw.clip(lower=0) # 이상치(음수) 처리
        
        self.sales = self._raw.values
        
        if (len(self._raw)<35) & (self._type!=0):
            self.date = pd.Index.union(self._raw.index, [self._raw.index.max() + pd.Timedelta(days=i) for i in range(1, self._PREDICT+1)])
            self.sales = np.concat([self.sales, np.full((self._PREDICT, self.n_ids), -1)])
        else:
            self.date = self._raw.index
        
        
    def __getitem__(self, index):
        l_begin = index
        l_end = index + self._LOOKBACK
        t_end = l_end + self._PREDICT
        
        # 입력: 매출(35일, 과거28+dummy7) + 외부변수(35일)
        seq_x = torch.tensor(self._data[l_begin:t_end], dtype=torch.float32)
        
        # 출력: 미래 매출 (7일)
        seq_y = torch.tensor(self._data[l_end:t_end], dtype=torch.float32)
        
        return seq_x, seq_y.squeeze(-1)
        
    def __len__(self):
        return len(self._raw) - self._LOOKBACK - self._PREDICT + 1
    
    def __repr__(self):
        return (f"Dataset_Custom(id:{self.ids},type:{self._type},len_val:{self.len_val},scale:{self.scaler})")
    
    def find_holiday(self, date):
        data = np.ndarray((date.shape[0], 1), dtype=np.float32)
        
        for i, d in enumerate(date):
            if (d in holidays.KR()):
                data[i,:] = True
            else:
                data[i,:] = False
                
        return data
    
    def embed_dayofweek(self, date):
        dow = date.dayofweek.values
        day_sin = np.sin(2 * np.pi * dow / 7).reshape(-1,1)
        day_cos = np.cos(2 * np.pi * dow / 7).reshape(-1,1)
        return day_sin, day_cos
    
    def inverse_transform(self, data:torch.Tensor):
        """ 스케일링 복원

        Args:
            data (torch.Tensor): shape (Batch, Predict)

        Returns:
            np.array: rescaled data
        """
        return np.concat([self.scaler.inverse_transform(x.reshape(-1,1)) for x in data], axis=1).T