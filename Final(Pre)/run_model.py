from Utils.Metrics import *
from Utils.CustomDataset import *
from Utils.Model_Trainer import *
from Model.DLinear_baseline import *
# from Model.DLinear_qualifying import *
from torch.utils.data import DataLoader

import torch
import torch.nn as nn
import torch.optim as optim

import yaml
import pickle
from tqdm import tqdm

from types import SimpleNamespace

import matplotlib.pyplot as plt
plt.rc('font', family = 'D2Coding') # 한글 폰트 깨짐 방지


# 글로벌 파라미터
TRAIN_PATH = './data/train/'                    # 학습 데이터 폴더명
TEST_PATH = './data/test/'                      # 테스트 데이터 폴더명
SAMPLE_NAME = './data/sample_submission.csv'    # 제출용 포맷 파일명
SUBMISSION_NAME = './data/DLinear_pred.csv'     # 생성될 제출 파일명
SHUFFLE_TRAIN = True                        # 학습 데이터 셔플 여부
device = 'cpu'                              # 학습 디바이스
n_features = 4                              # 피처 갯수
# 하이퍼파라미터
LOOKBACK = 28                               # 입력 일 수
PREDICT = 7                                 # 예측 일 수
LEN_VAL = 14                                # 검증셋 크기
KERNEL_SIZE = 21                            # 이동평균 커널
BATCH_SIZE = 16                              # 배치 크기
EPOCH = 300                                  # 에포크 수
LOSS_FUNC = nn.MSELoss                      # 손실함수
OPTIMIZER = optim.AdamW                     # 업데이트 함수
LEARNING_RATE = 0.0001                      # 학습률
WEIGHT_DECAY = 0.0001                        # 가중치 감쇠



if __name__ == "__main__":
    
    model_No = input('Experiment No.: ')
    Annotation = input('Annotations: ')

    args = SimpleNamespace(device=device,
                       epoch=EPOCH,
                       lr=LEARNING_RATE,
                       decay=WEIGHT_DECAY,
                       loss=LOSS_FUNC,
                       optimizer=OPTIMIZER
                       )
    seed = 42

    models = list()
    scalers = list()
    train_infos = list()
    
    print('training started')
    for target in tqdm(range(193)):

        np.random.seed(seed)
        torch.manual_seed(seed)


        dset = Dataset_Custom(TRAIN_PATH, 'train.csv', target_col=target, flag='train', len_val=LEN_VAL, scale=True, 
                              lookback_window=LOOKBACK, prediction_window=PREDICT)
        dloader = DataLoader(dset, batch_size=BATCH_SIZE, shuffle=SHUFFLE_TRAIN, num_workers=0)

        eval_dset = Dataset_Custom(TRAIN_PATH, 'train.csv', target_col=target, flag='val', len_val=LEN_VAL, scale=False, 
                                   lookback_window=LOOKBACK, prediction_window=PREDICT)

        eval_dset.sales = dset.scaler.transform(eval_dset.sales)
        eval_dloader = DataLoader(eval_dset, batch_size=BATCH_SIZE, shuffle=False)


        model = LTSF_DLinear(LOOKBACK, PREDICT, KERNEL_SIZE, n_features).to(device)

        train_info, model = trainer(model, dloader, eval_dloader, args)

        models.append(model)
        scalers.append(dset.scaler)
        train_infos.append(train_info)


    result = pd.DataFrame(columns=['SMAPE(Final)', 'SMAPE(Best)', 'SMAPE_AImers(Final)','SMAPE_AImers(Best)','RMSE(Final)', 'RMSE(Best)', 'MAE(Final)', 'MAE(Best)', 'EPOCH(Best)'],
                          index=[id for id in range(193)], dtype=float)

    for i, train_info in enumerate(train_infos):

        result.iloc[i,:] = [train_info['SMAPE'][-1].mean(),
                            train_info['SMAPE'][train_info['best'][0]].mean(),
                            train_info['SMAPE_AImers'][-1].mean(),
                            train_info['SMAPE_AImers'][train_info['best'][0]].mean(),
                            train_info['RMSE'][-1].mean(),
                            train_info['RMSE'][train_info['best'][0]].mean(),
                            train_info['MAE'][-1].mean(),
                            train_info['MAE'][train_info['best'][0]].mean(),
                            train_info['best'][0]]

    # save experiments
    print(f'Saving args to ./Experiments/model{model_No:02}/')

    from pathlib import Path

    output_folder = Path(f'./Experiments/model{model_No:02}/save/00.pt')
    output_folder.parent.mkdir(parents=True, exist_ok=True)
    if output_folder.exists():
        print("* File already exists!")

    else:
        model_info = pd.concat([result.describe(), result])

        model_args = {
        'TRAIN_PATH' : TRAIN_PATH,                    # 학습 데이터 폴더명
        'TEST_PATH' : TEST_PATH,                      # 테스트 데이터 폴더명
        'SAMPLE_NAME' : SAMPLE_NAME,                # 제출용 포맷 파일명
        'SUBMISSION_NAME' : SUBMISSION_NAME,     # 생성될 제출 파일명
        'SHUFFLE_TRAIN' : SHUFFLE_TRAIN,                        # 학습 데이터 셔플 여부
        'device' : 'cpu',                              # 학습 디바이스
        'n_features' : n_features,                              # 피처 갯수
        'features' : ['sales', 'weekday embedding', 'holiday'],
        'LOOKBACK' : LOOKBACK,                               # 입력 일 수
        'PREDICT' : PREDICT,                                 # 예측 일 수
        'LEN_VAL' : LEN_VAL,                                # 검증셋 크기
        'KERNEL_SIZE' : KERNEL_SIZE,                            # 이동평균 커널
        'BATCH_SIZE' : BATCH_SIZE,                              # 배치 크기
        'EPOCH' : EPOCH,                                  # 에포크 수
        'LOSS_FUNC' : LOSS_FUNC,                      # 손실함수
        'OPTIMIZER' : OPTIMIZER,                     # 업데이트 함수
        'LEARNING_RATE' : LEARNING_RATE,                      # 학습률
        'WEIGHT_DECAY' : WEIGHT_DECAY,                        # 가중치 감쇠
        'MODEL': 'Qualifying',
        'ANNOTATIONS' : Annotation
        }

        model_info.to_csv(f'./Experiments/model{model_No:>02}/metrics.csv')
        print('metrics saved!')

        with open(f'./Experiments/model{model_No:>02}/args.yaml', 'w') as fw:
            yaml.dump(model_args, fw, allow_unicode=True)
            print('yaml saved!')

        with open(f'./Experiments/model{model_No:>02}/scalers.pkl', 'wb') as fw:
            pickle.dump(scalers, fw)
            print('scalers saved!')

        for i, model in enumerate(models):
            model.load_state_dict(train_infos[i]['best_params'])    # best model 불러오기
            model_scripted = torch.jit.script(model) # best model 저장
            model_scripted.save(f'./Experiments/model{model_No:>02}/save/{i:>03}_scripted.pt')
        print('model saved!')