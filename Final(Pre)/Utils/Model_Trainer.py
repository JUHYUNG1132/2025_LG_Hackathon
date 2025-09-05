
from Utils.Metrics import *
from copy import deepcopy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from types import SimpleNamespace


def trainer(model:nn.Module, dloader:DataLoader, eval_dloader:DataLoader, args:SimpleNamespace):
    EPOCH = args.epoch
    # criterion = args.loss()
    criterion = args.loss(reduction='none')       # 스파이크 가중치
    
    optimizer = args.optimizer(model.parameters(), lr=args.lr, weight_decay=args.decay)
    
    best_val_loss = float('inf')
    best_val_params = None
    
    epoch_idx = list()
    score_smape = list()
    score_smape_aimers = list()
    score_rmse = list()
    score_mae = list()
    preds = list()
    gts = list()
    
    for epoch in range(EPOCH):
        model.train()
        
        for _, (x_batch, y_batch) in enumerate(dloader):     # 모델 학습
            x_batch, y_batch = x_batch.to(args.device), y_batch.to(args.device)
            optimizer.zero_grad()
            predictions= model(x_batch)
            loss = criterion(predictions, y_batch)
            weights = torch.where(y_batch > predictions*3, 10.0, 1.0).to(args.device)     # 스파이크 가중치
            loss = (loss * weights).mean()        # 스파이크 가중치
            
            loss.backward()
            optimizer.step()
        
        if eval_dloader is not None:                         # 모델 validation loss 계산
            with torch.no_grad():
                for (x_eval, y_eval) in eval_dloader:
                    model.eval()
                    predictions = dloader.dataset.inverse_transform(model(x_eval.to(args.device)).cpu().numpy())
                    truth = dloader.dataset.inverse_transform(y_eval.cpu().numpy())
                    
                    epoch_idx.append(epoch)
                    score_smape.append(SMAPE_Metric(predictions, truth).flatten())
                    score_smape_aimers.append(SMAPE_AIMERS(predictions, truth).flatten())
                    score_rmse.append(RMSE(predictions, truth).flatten())
                    score_mae.append(MAE(predictions, truth).flatten())
                    preds.append(predictions.reshape(-1,7))
                    gts.append(truth.reshape(-1,7))
        
        if SMAPE_Metric(predictions, truth).mean() < best_val_loss:
            best_val_loss = SMAPE_Metric(predictions, truth).mean()
            best_val_params = deepcopy(model.state_dict())
    
    epoch_info = {'epoch': np.array(epoch_idx),
              'SMAPE': np.array(score_smape), 
              'SMAPE_AImers': np.array(score_smape_aimers),
              'RMSE': np.array(score_rmse),
              'MAE': np.array(score_mae),
              'pred': np.array(preds),
              'truth': np.array(gts),
              'best': np.argsort(np.array(score_smape).mean(axis=1)),
              'best_params' : best_val_params
             }
        
    return epoch_info, model