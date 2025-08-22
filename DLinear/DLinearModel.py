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
        # self.avg = torch.nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=(self.kernel_size-1)//2, count_include_pad=False)

    def forward(self, x):
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)  # 첫 요소를 앞으로 복사해넣기(padding)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)    # 마지막 요소를 뒤로 복사해넣기(padding)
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
        
        for i in range(self.n_channels):
            self.Seq_Trend.append(
                torch.nn.Sequential(
                    # torch.nn.Linear(5,1),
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
        """_summary_

        Args:
            x (_type_): # (batch_size, n_features, lookback_window, n_menus)

        Returns:
            predictions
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
        # trend_input = torch.cat([trend_input, extra_feat[:,:,:,0:4]], dim=-1)
        
        # seasonal_input = seasonal_init
        seasonal_input = seasonal_init.unsqueeze(3) # (batch_size, 193, 28, 1)
        seasonal_input = torch.cat([seasonal_input, extra_feat], dim=-1) # (batch_size, 193, 28, n_features)
        
        trend_output = torch.zeros([trend_init.size(0), trend_init.size(1), self.forcast_size], dtype=trend_init.dtype).to(trend_init.device)
        seasonal_output = torch.zeros([seasonal_init.size(0), seasonal_init.size(1), self.forcast_size], dtype=seasonal_init.dtype).to(seasonal_init.device)
        
        for idx in range(self.n_channels):
            trend_output[:, idx, :] = self.Seq_Trend[idx](trend_input[:, idx, :])
            seasonal_output[:, idx, :] = self.Seq_Seasonal[idx](seasonal_input[:, idx, :, :])

        x = seasonal_output + trend_output
        return x.permute(0,2,1)