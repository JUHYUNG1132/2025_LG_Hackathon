import torch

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
        x = torch.cat([front, x, end], dim=1)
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
    def __init__(self, window_size, forcast_size, kernel_size, feature_size):
        """DLinear 클래스

        Args:
            window_size (_type_): 입력 날짜 수
            forcast_size (_type_): 출력 날짜 수
            kernel_size (_type_): 이동평균 계산할 윈도우 크기
            feature_size (_type_): 피처 갯수
        """
        super(LTSF_DLinear, self).__init__()
        
        self.window_size = window_size
        self.forecast_size = forcast_size
        self.decompsition1 = series_decomp(kernel_size)
        self.decompsition2 = series_decomp(kernel_size//3)
        self.n_features = feature_size
        
        self.seq_trend1 = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(self.window_size, self.forecast_size)
        )
        self.seq_trend2 = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(self.window_size, self.forecast_size)
        )
        self.seq_seasonal_encoder = torch.nn.Sequential(
            torch.nn.Linear(self.n_features,1),
            torch.nn.Flatten(),
            torch.nn.Linear(self.window_size, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, self.forecast_size)
        )
        self.seasonal_decoder = torch.nn.Linear(self.n_features, 1)
        
        
    def forward(self, x):
        """순전파

        Args:
            x (tensor): shape(batch_size, lookback_window, n_features)

        Returns:
            predictions (tensor): shape(batch_size, prediction_window)
        """

        sales_feat_encoder = x[:,:-self.forecast_size,0:1]  # (Batch_size, 28, 1)
        extra_feat_encoder = x[:,:-self.forecast_size,1:]   # (Batch_size, 28, n_features - 1)
        extra_feat_decoder = x[:,-self.forecast_size:,1:]   # (Batch_size, 7, n_features - 1)
        
        
        trend1_init, buff = self.decompsition1(sales_feat_encoder)
        trend2_init, seasonal_init = self.decompsition2(buff)
        trend1_init, seasonal_init = trend1_init, seasonal_init   # (Batch_size, 28, 1)
                
        seasonal_input = seasonal_init # (batch_size, 28, 1)
        seasonal_input = torch.cat([seasonal_input, extra_feat_encoder], dim=-1) # (batch_size, 28, n_features)
        
        trend1_output = self.seq_trend1(trend1_init)
        trend2_output = self.seq_trend2(trend2_init)
        seasonal_signal = self.seq_seasonal_encoder(seasonal_input)
        seasonal_output = self.seasonal_decoder(torch.cat([torch.unsqueeze(seasonal_signal, -1), extra_feat_decoder], dim=-1)).squeeze(-1)

        x = seasonal_output + trend1_output + trend2_output
        return x
