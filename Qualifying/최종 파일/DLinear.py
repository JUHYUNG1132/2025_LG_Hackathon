# ================================== #
# 파일 정보:
#   - 파일명:   DLinear.py
#   - 팀명:     유사대학생
#   - 작성자:   이주형

# 개발 환경:
#   - 개발 OS:  macOS Sequoia 15.6.1
#   - 파이썬:   3.12.9

# 라이브러리 버전:
#   - pandas        2.3.1
#   - numpy         2.3.1
#   - tqdm          4.67.1
#   - holidays      0.48
#   - matplotlib    3.10.0
#   - pytorch       2.6.0
#   - scikit-learn  1.7.1
# ================================== #

import pandas as pd
import numpy as np
from tqdm import tqdm
from types import SimpleNamespace

import os
import random

import holidays

import matplotlib.pyplot as plt
# plt.rc('font', family = 'D2Coding') # 한글 폰트 깨짐 방지

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

# ================================== #
# 글로벌 파라미터
TRAIN_PATH = './data/train/'                    # 학습 데이터 폴더명
TEST_PATH = './data/test/'                      # 테스트 데이터 폴더명
SAMPLE_NAME = './data/sample_submission.csv'    # 제출용 포맷 파일명
SUBMISSION_NAME = './data/DLinear_pred.csv'     # 생성될 제출 파일명
SHUFFLE_TRAIN = True                        # 학습 데이터 셔플 여부
SHUFFLE_VAL = False                         # 검증 데이터 셔플 여부
device = 'cpu'                              # 학습 디바이스
n_features = 4                              # 피처 갯수
# 하이퍼파라미터
LOOKBACK = 28                               # 입력 일 수
PREDICT = 7                                 # 예측 일 수
KERNEL_SIZE = 21                            # 이동평균 커널
BATCH_SIZE = 2                              # 배치 크기
EPOCH = 25                                  # 에포크 수
LEARNING_RATE = 0.0001                      # 학습률
# ================================== #

# ================================== #
# 커스텀 데이터셋 클래스
class Dataset_Custom(Dataset):
    def __init__(self, root_path:str, file_name:str,
                 flag:str='train', len_val:int=0, scale:bool = True,
                 lookback_window = 28, prediction_window = 7
                 ):
        """ 학습에 사용되는 데이터셋 클래스입니다

        Args:
            root_path (str): 폴더명
            file_name (str): 파일명
            flag (str, optional): 데이터셋 성격. Defaults to 'train'.
            len_val (int, optional): 검증셋 길이. Defaults to 0.
            scale (bool, optional): 스케일링 여부. Defaults to True.
            lookback_window (int, optional): 입력 시퀀스 길이. Defaults to 28.
            prediction_window (int, optional): 출력 시퀀스 길이. Defaults to 7.
        """
        
        # 생성할 데이터셋의 성격
        assert flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        
        # 기본 멤버변수 정의
        self.fpath = root_path + file_name          # 파일 경로
        self.LOOKBACK_WINDOW = lookback_window      # 학습 크기
        self.PREDICT_WINDOW = prediction_window     # 예측 크기
        self.dset_type = type_map[flag]             # 데이터셋 타입 (type_map 참고)
        if self.dset_type == 1:
            assert (len_val >= self.PREDICT_WINDOW + self.LOOKBACK_WINDOW), "* Invalid validation set length! Will cause scaler or dataloader problem!"
        self.len_val = len_val                      # Validation set 크기
        self.scale = scale                          # 스케일링 여부
        #######
        
        # 데이터셋 불러오기 및 스케일링
        self.__read_data__()
        #######
        
        # 피처 테이블 생성
        self.n_cols = self.data_X.shape[1]
        self.embed_dayofweek_()
        self.find_holiday_()
        #######
        
        # 멤버 변수들 텐서로 변환
        self.data_X = torch.tensor(self.data_X, dtype=torch.float32)
        self.data_y = torch.tensor(self.data_y, dtype=torch.float32)
        self.day_sin_lst = torch.tensor(self.day_sin_lst, dtype=torch.float32)
        self.day_cos_lst = torch.tensor(self.day_cos_lst, dtype=torch.float32)
        self.holiday_lst = torch.tensor(self.holiday_lst, dtype=torch.float32)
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
        end_lst =   [len(df)-self.len_val, len(df), self.LOOKBACK_WINDOW]
        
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
        """인덱싱에 따른 반환을 정의합니다
            이곳에서 피처 개수를 지정할 수 있습니다
        Args:
            index (int): 샘플 인덱스

        Returns:
            _type_: (X_sample, y_sample)
        """
        # 입력 인덱스에 따라 시퀀스 시작, 종료 지점 인덱싱
        l_begin = index
        l_end = index + self.LOOKBACK_WINDOW
        t_begin = l_end
        t_end = l_end + self.PREDICT_WINDOW
        #######
        # 데이터 슬라이싱
        seq_x_sales = self.data_X[l_begin:l_end] # (28,193)
        
        seq_x_day_sin = self.day_sin_lst[l_begin:l_end] # (28,193)
        seq_x_day_cos = self.day_cos_lst[l_begin:l_end] # (28,193)
        seq_x_holiday = self.holiday_lst[l_begin:l_end] # (28,193)


        seq_x = torch.stack([seq_x_sales,
                             seq_x_day_sin, seq_x_day_cos,
                             seq_x_holiday], dim=0)
        seq_y = self.data_y[t_begin:t_end]
        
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
# ================================== #

# ================================== #
def data_provider(args):
    """ SimpleNameSpace 인자를 받아 데이터셋과 데이터로더 생성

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
                             args.flag, args.len_val, args.scale,
                             lookback_window=LOOKBACK, prediction_window=PREDICT)
    
    dataloader = DataLoader(dataset, 
                            batch_size=args.batch_size, 
                            shuffle=args.shuffle)
    return dataset, dataloader
# ================================== #

# ================================== #
# DLinear 모델 클래스
class moving_avg(torch.nn.Module):
    def __init__(self, kernel_size, stride):
        """이동평균 생성 클래스

        Args:
            kernel_size (_type_): 이동평균 계산할 윈도우 크기
            stride (_type_):
        """
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = torch.nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1) 
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1)                           # Same padding이 되도록 데이터를 앞뒤로 붙입니다
        x = self.avg(x.permute(0, 2, 1))
        x = x.permute(0, 2, 1)
        return x
    
    
class series_decomp(torch.nn.Module):
    def __init__(self, kernel_size):
        """ 이동평균, 잔차를 반환하는 클래스

        Args:
            kernel_size (_type_): 이동평균 계산할 윈도우 크기
        """
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        residual = x - moving_mean
        return moving_mean, residual 
    
    
class LTSF_DLinear(torch.nn.Module):
    def __init__(self, window_size, forcast_size, kernel_size, menu_size, feature_size):
        """DLinear 클래스

        Args:
            window_size (_type_): 입력 날짜 수
            forcast_size (_type_): 출력 날짜 수
            kernel_size (_type_): 이동평균 계산할 윈도우 크기
            menu_size (_type_): 메뉴 갯수
            feature_size (_type_): 피처 갯수
        """
        super(LTSF_DLinear, self).__init__()
        
        self.window_size = window_size
        self.forcast_size = forcast_size
        self.decompsition = series_decomp(kernel_size)
        self.n_channels = menu_size
        self.n_features = feature_size
        
        self.Seq_Trend = torch.nn.ModuleList()
        self.Seq_Seasonal = torch.nn.ModuleList()
        
        for i in range(self.n_channels):        # 메뉴(칼럼)별로 독립된 레이어를 가집니다
            self.Seq_Trend.append(
                torch.nn.Sequential(
                    torch.nn.Flatten(),
                    torch.nn.Linear(self.window_size, self.forcast_size)
                )
            )
            self.Seq_Seasonal.append(
                torch.nn.Sequential(
                    torch.nn.Linear(self.n_features,1),
                    torch.nn.Flatten(),
                    torch.nn.Linear(self.window_size, self.forcast_size)
                )
            )

    def forward(self, x):
        """순전파

        Args:
            x (tensor): shape(batch_size, n_features, lookback_window, n_menus)

        Returns:
            predictions (tensor): shape(batch_size, prediction_window, n_menus)
        """
        if self.n_features==1:
            sales_feat = x
        else:
            # 기대 Input shape: (Batch_size, n_features, 28, 193)
            sales_feat = x[:,0 ,:,:] # (batch_size, 28, 193)
            extra_feat = x[:,1:,:,:] # (batch_size, n_features-1, 28, 193)
            extra_feat = extra_feat.permute(0,3,2,1) # (batch_size, 193, 28, n_features-1)
        
        
        trend_init, seasonal_init = self.decompsition(sales_feat)
        trend_init, seasonal_init = trend_init.permute(0,2,1), seasonal_init.permute(0,2,1)
        
        trend_input = trend_init.unsqueeze(3)
        
        seasonal_input = seasonal_init.unsqueeze(3) # (batch_size, 193, 28, 1)
        seasonal_input = torch.cat([seasonal_input, extra_feat], dim=-1) # (batch_size, 193, 28, n_features)
        
        trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.forcast_size], dtype=trend_init.dtype).to(trend_init.device)
        seasonal_output = torch.zeros([seasonal_init.size(0), seasonal_init.size(1), self.forcast_size], dtype=seasonal_init.dtype).to(seasonal_init.device)
        
        for idx in range(self.n_channels):
            trend_output[:, idx, :] = self.Seq_Trend[idx](trend_input[:, idx, :])
            seasonal_output[:, idx, :] = self.Seq_Seasonal[idx](seasonal_input[:, idx, :, :])

        x = seasonal_output + trend_output
        return x.permute(0,2,1)
# ================================== #

# ================================== #
# SMAPE metric 함수
def smape(preds:np.array, dtrain:np.array)-> np.array:
    """ 전체 기간의 SMAPE 평균을 계산합니다

    Args:
        preds (np.array): Model prediction values
        dtrain (np.array): Ground truth values

    Returns:
        np.array: _description_
    """

    preds_valid = preds[dtrain != 0]
    dtrain_valid = dtrain[dtrain != 0]
    
    epsilon = 1e-7
    numerator = np.abs(preds_valid - dtrain_valid)
    denominator = (np.abs(dtrain_valid) + np.abs(preds_valid)) / 2 + epsilon
    smape = np.mean(numerator / denominator)
    return smape
# ================================== #

# ================================== #
# 랜덤 시드 설정 함수
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
# ================================== #

# ================================== #
# 모델 트레이너 함수
def train_model(dataloader, eval_dataloader):
    """모델 트레이너

    Args:
        dataloader (DataLoader): train dataloader
        eval_dataloader (DataLoader): validation dataloader

    Returns:
        Tuple[Validation loss per epoch (list), Trained model]
    """
    model = LTSF_DLinear(LOOKBACK, PREDICT, KERNEL_SIZE, 193, n_features).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    epoch_info = list()

    for epoch in tqdm(range(EPOCH)):
        model.train()
        
        for _, (x_batch, y_batch) in enumerate(dataloader):     # 모델 학습
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            predictions= model(x_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
        
        if eval_dataloader is not None:                         # 모델 validation loss 계산
            with torch.no_grad():
                for (x_eval, y_eval) in eval_dataloader:
                    model.eval()
                    predictions = model(x_eval.to(device))
                    score = smape(predictions.cpu().numpy(), y_eval.cpu().numpy())

            epoch_info.append(score)
        
    return epoch_info, model
# ================================== #

# ================================== #
# 모델 검증 함수
def eval_model(model, dataset, dataloader, scaler, bistro_filters):
    """모델 검증 함수

    Args:
        model : Trained Model to Validate
        dataset : Validation Dataset
        dataloader : Validation Dataloader
        scaler : Scaler from Train Dataset
        bistro_filters (_type_): Bistro filters

    Returns:
        list: SMAPE score per bistro
    """
    res = list()
    
    model.eval()
    dataset.scaler_transform_(scaler)
    
    for bistro_num, bistro_filter in enumerate(bistro_filters):
        by_filter = list()
        
        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(device), y.to(device)
                predictions = model(x)
                
                predictions_np = predictions.cpu().numpy()
                gt_np = y.cpu().numpy()
                inp_np = x.cpu().numpy()
                for pred, truth, input_x in zip(predictions_np, gt_np, inp_np):
                    a = scaler.inverse_transform(pred)
                    b = scaler.inverse_transform(truth)
                    c = scaler.inverse_transform(input_x[0,:,:])
                    
                    a[a<1] = 1
                    
                    score = smape(a[:, bistro_filter], b[:, bistro_filter])
                    by_filter.append(score)
        res.append(np.array(by_filter).mean(axis=0) / bistro_filter.sum())
    dataset.scaler_inverse_(scaler)
    
    return np.array(res)
# ================================== #


# ================================== #
# 메인 검증 함수
def validate():
    # 시드 고정
    set_seed(42)

    # 인자 리스트 생성
    args_lst = list()
    args_lst.append(SimpleNamespace(batch_size=BATCH_SIZE, shuffle=SHUFFLE_TRAIN, root_path=TRAIN_PATH, file_name='train.csv', flag='train', len_val=35, scale = True))
    args_lst.append(SimpleNamespace(batch_size=BATCH_SIZE, shuffle=SHUFFLE_VAL, root_path=TRAIN_PATH, file_name='train.csv', flag='val', len_val=35, scale = False))
    
    # 학습 / 검증 폴드 생성
    Fold = list()

    for args in args_lst:
        Fold.append(data_provider(args))    # 데이터셋, 데이터로더 순서대로 저장됩니다
    ### Dimension: (train-val 인덱스, 0:데이터셋/1:데이터로더, 샘플 인덱스, 0:X sample/1:y sample)
    ### 각 샘플은 X:(n_features, LOOKBACK_WINDOW, n_menus) y:(1, PREDICT_WINDOW, n_menus) 의 shape 로 나옵니다
    
    global n_features
    n_features = Fold[0][0][0][0].shape[0]  # 피처 갯수, Supposed to 4

    models = list()
    train_infos = list()

    # 모델 학습
    for fold in Fold[::2]:
        print(fold[0])
        train_info, model = train_model(fold[1], Fold[1][1])
        train_infos.append(train_info)
        models.append(model)
    ############################################################
    
    # 학습 결과 출력
    plt.plot(train_infos[0][1:], label = 'val_len 35 SMAPE')
    plt.title('Epoch score(val)')
    plt.legend()
    plt.show()
    #############################################################
    
    # 메뉴 별 SMAPE 스코어 계산
    ### * 이 부분에서 np.nan 계산으로 인한 오류가 발생할 수 있습니다. 결과에는 문제 X
    val_score = list()

    for menu_num, menu_name in enumerate(Fold[1][0].data_col[:, 0] + Fold[1][0].data_col[:, 1]):
        for model, val, train in zip(models, Fold[1::2], Fold[0::2]):
            model.train(False)
            scaler = train[0].scaler
            val[0].scaler_transform_(scaler)

            res = list()

            with torch.no_grad():
                for x_test, y_test in val[1]:
                    x_test, y_test = x_test.to(device), y_test.to(device)
                    predictions = model(x_test)
                    predictions_np = predictions.cpu().numpy()
                    gt_np = y_test.cpu().numpy()
                    former = x_test.cpu().numpy()

                    for pred, truth in zip(predictions_np, gt_np):
                        a = scaler.inverse_transform(pred)
                        b = scaler.inverse_transform(truth)
                        a[a<1] = 1

                        res.append(smape(a[:, menu_num], b[:, menu_num]))
                val_score.append(np.array(res).mean())
            val[0].scaler_inverse_(scaler)
    
    score_sorted = np.argsort(val_score)
    print('메뉴별 SMAPE 순위(index):', score_sorted)
    #############################################################

    # 업장명 매출 필터 생성
    menu_array = Fold[0][0].data_col
    bistro_filters = list()
    for bistro in np.unique(menu_array[:,0]):
        bistro_filters.append(menu_array[:,0] == bistro)

    bistro_filters = np.array(bistro_filters)
    bistro_unique = np.unique(menu_array[:,0])
    print('업장 수:', len(bistro_unique), '\n', bistro_unique)
    #############################################################
    
    # 메뉴 별 예측 값 플로팅
    ### * 이 부분에서 한글 글꼴 관련 오류가 발생할 수 있습니다. 결과에는 문제 X
    r = score_sorted
    for rank, i in enumerate(r):
        c = scaler.inverse_transform(former[-1,0,:,:])
        plt.title(f'{menu_array[i]}, score: {round(val_score[i], 2)}')
        plt.axvline(27, color='black', ls='--')
        plt.plot(np.concatenate((c[:,i], a[:,i]), axis=None), marker = 'x', label = 'pred')
        plt.plot(np.concatenate((c[:,i], b[:,i]), axis=None), marker = 'o', label = 'truth')
        plt.legend()
        plt.savefig(f'./Pred_by_score/{rank}.png')
        # plt.show()
        plt.close()
    #############################################################
    
    # 업장별 SMAPE 스코어 계산
    score_by_bistro = list()

    for bistro_num, bistro_name in enumerate(bistro_unique):
        for model, val, train in zip(models, Fold[1::2], Fold[0::2]):
            model.train(False)
            scaler = train[0].scaler
            val[0].scaler_transform_(scaler)

            res = list()

            with torch.no_grad():
                for x_test, y_test in val[1]:
                    x_test, y_test = x_test.to(device), y_test.to(device)
                    predictions = model(x_test)
                    predictions_np = predictions.cpu().numpy()
                    gt_np = y_test.cpu().numpy()
                    former = x_test.cpu().numpy()

                    for pred, truth in zip(predictions_np, gt_np):
                        a = scaler.inverse_transform(pred)
                        b = scaler.inverse_transform(truth)
                        a[a<1] = 1

                        res.append(smape(a[:,bistro_filters[bistro_num]], b[:, bistro_filters[bistro_num]]))
                score_by_bistro.append(np.array(res).mean())
            val[0].scaler_inverse_(scaler)
    
    for i, s in enumerate(score_by_bistro):
        print(round(s / bistro_filters[i].sum(), 2), bistro_unique[i])
    #############################################################
    
    
    
    # 최종 검증 점수 출력
    scores = list() # shape: (폴드, 영업장, 샘플, (점수, 진리, 입력))
    for model, val, train in zip(models, Fold[1::2], Fold[0::2]):
        print(val)
        scores.append(eval_model(model, val[0], val[1], train[0].scaler, bistro_filters))

    print('최종 SMAPE:', np.array(scores).round(2).sum(axis=1))
# ================================== #

# ================================== #
# 메인 테스트 함수
def test():
    # 시드 고정
    set_seed(42)
    train = SimpleNamespace(batch_size=BATCH_SIZE, shuffle=SHUFFLE_TRAIN, root_path=TRAIN_PATH, file_name='train.csv', flag='train', len_val=0, scale = True)

    train, train_loader = data_provider(train)
    scaler = train.scaler

    train_info, model = train_model(train_loader, None)
    sample_submission = pd.read_csv(SAMPLE_NAME)

    for i in range(10):
        # 테스트 데이터셋 로드
        test = Dataset_Custom(TEST_PATH, f'TEST_0{i}.csv', 'test', 0, False)
            # 테스트 데이터셋 스케일링
        test.data_X = torch.tensor(scaler.transform(test.data_X), dtype=torch.float32)
            # 모델 Prediction
        with torch.no_grad():
            predictions = model(test[0][0].unsqueeze(0).to(device))
            predictions_np = predictions.cpu().numpy()
            # 스케일 복원
        res = scaler.inverse_transform(predictions_np[0])
        test.data_X = torch.tensor(scaler.inverse_transform(test.data_X), dtype=torch.float32)
            # 제출 세트에 추가 (1 이하는 1로 클리핑)
        res[res<1] = 1
        res = np.int16(res)
        sample_submission.iloc[7*i:7*(i+1),1:] = res
    
    # 최종 결과물 저장
    sample_submission.to_csv(SUBMISSION_NAME, index=False)
# ================================== #


# ================================== #
print(f"Using device: {device}")    # cuda 보다 cpu가 더 빠를 수 있습니다

if __name__ == '__main__':
    
    # mode = 'tune'           # 학습-검증 셋 및 테스트 결과 생성
    mode = 'test'           # 제출용 학습 및 csv 생성
    
    if mode == 'tune':
        validate()
        
    elif mode == 'test':
        test()
        
    else:
        exit(0)
# ================================== #