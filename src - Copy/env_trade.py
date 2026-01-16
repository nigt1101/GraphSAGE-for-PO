import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import datetime

# import config

import sys
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium.utils import seeding
from gymnasium import spaces
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from stable_baselines3.common.vec_env import DummyVecEnv
import numpy as np
import tensorflow as tf
import tensorflow.keras as keras
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

import os
if not os.path.exists("./" + "datasets"):
    os.makedirs("./" + "datasets")
if not os.path.exists("./" + "trained_models"):
    os.makedirs("./" + "trained_models")
if not os.path.exists("./" + "tensorboard_log"):
    os.makedirs("./" + "tensorboard_log")
if not os.path.exists("./" + "results"):
    os.makedirs("./" + "results")

if not os.path.exists("./" + "plots"):
    os.makedirs("./" +"plots")
if not os.path.exists("./" + "tmp/td3"):
    os.makedirs("./" +"tmp/td3")

import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

class StockPortfolioEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self,
                 df,
                 hmax,
                 stock_list,            # Danh sách mã (10 mã)
                 sector_list,           # Danh sách ngành/quỹ (10 mã)
                 #static_edges,          # Cạnh tĩnh từ hàm build_static_graph
                 initial_amount=1000000,
                 reward_scaling=1,
                 lookback_window=20,    # Cửa sổ tính Correlation & Risk
                 #update_graph_period=5, # K bước cập nhật đồ thị động
                 #corr_threshold=0.7,    # Ngưỡng tương quan tau
                 lambda_vol=0.1,        # Phạt biến động 0.1
                 lambda_dd=0.2,         # Phạt drawdown 0.2
                 fallback_thr=0.2,      # Ngưỡng cắt lỗ tự set
                 cost_rate=0.0005,
                 Random_Start=False,
                 tech_indicator_list=[],
                 nodes=21):             # 1 Index + 10 Stocks + 10 Sectors
        
        super(StockPortfolioEnv, self).__init__()

        self.random_start = Random_Start
        self.df = df.replace([np.inf, -np.inf, np.nan], 0)
        self.stock_list = stock_list
        self.stock_dim = len(stock_list)
        self.nodes = nodes
        self.lookback_window = lookback_window
        self.initial_amount = initial_amount
        self.cost_rate = cost_rate
        self.reward_scaling = reward_scaling
        self.tech_indicator_list = tech_indicator_list
        
        # Tham số Đồ thị & Rủi ro
        # self.static_edges = static_edges
        # self.edges_dyn = []
        # self.update_graph_period = update_graph_period
        # self.corr_threshold = corr_threshold
        self.lambda_vol = lambda_vol
        self.lambda_dd = lambda_dd
        self.fallback_thr = fallback_thr

        # Định nghĩa Không gian quan sát (21 nodes, mỗi node có N features kỹ thuật)
        self.action_space = spaces.Box(low=0, high=1, shape=(self.stock_dim,))
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.nodes, len(self.tech_indicator_list)), # Đổi chỗ nodes và features
            dtype=np.float32
        )

        self.day = self.lookback_window # Bắt đầu từ ngày 60 (Offset)

    # def _get_past_prices(self):
    #     """Lấy giá trị 'change' của 60 ngày trước ngày hiện tại (self.day)"""
    #     all_dates = self.df.Date.unique()
    #     past_dates = all_dates[self.day - self.lookback_window : self.day]
        
    #     past_returns = []
    #     for d in past_dates:
    #         day_data = self.df.loc[self.df.Date == d]
    #         # Thay vì dùng 'close', chúng ta dùng 'change' (đã có sẵn trong data của bạn)
    #         r = day_data['change'].values[:self.stock_dim]
    #         past_returns.append(r)
    #     return np.array(past_returns) # Trả về ma trận lợi nhuận quá khứ

    # def _update_dynamic_edges(self):
    #     """Tính tương quan từ cột change và cập nhật cạnh động"""
    #     returns = self._get_past_prices() # Bây giờ trả về lợi nhuận trực tiếp
        
    #     # Tránh lỗi nếu dữ liệu không đổi (std = 0)
    #     if returns.shape[0] < 2: return 
        
    #     corr_matrix = np.corrcoef(returns.T)
    #     # Thay thế các giá trị NaN bằng 0 (nếu có)
    #     corr_matrix = np.nan_to_num(corr_matrix)
        
    #     new_edges = []
    #     for i in range(self.stock_dim):
    #         for j in range(i + 1, self.stock_dim):
    #             if abs(corr_matrix[i, j]) >= self.corr_threshold:
    #                 node_i, node_j = i + 1, j + 1 
    #                 new_edges.append((node_i, node_j))
    #                 new_edges.append((node_j, node_i))
    #     self.edges_dyn = new_edges

    def _get_current_drawdown(self):
        """Tính MDD dựa trên lịch sử tài sản trong episode"""
        if len(self.asset_memory) < 2: return 0.0
        peak = max(self.asset_memory)
        return (peak - self.portfolio_value) / peak

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Lấy tổng số ngày có trong dữ liệu
        unique_dates = self.df.Date.unique()
        n_days = len(unique_dates)
        
        # Đảm bảo dữ liệu đủ dài để thực hiện Offset
        if n_days <= self.lookback_window:
            raise ValueError(f"Dữ liệu quá ngắn ({n_days} ngày), không đủ cho lookback_window ({self.lookback_window} ngày)")

        # Chọn ngày bắt đầu ngẫu nhiên một cách an toàn
        if self.random_start:
            # Ngày bắt đầu phải >= lookback_window 
            # và phải nhỏ hơn tổng số ngày (trừ đi một khoảng để có thể chạy được vài step)
            self.day = np.random.randint(self.lookback_window, n_days - 10) 
        else:
            self.day = self.lookback_window
            
        # Truy xuất dữ liệu ngày hiện tại
        self.data = self.df.loc[self.df.Date == unique_dates[self.day]]
        
        # Phần còn lại giữ nguyên...
        self.state = [self.data[tech].values.tolist() for tech in self.tech_indicator_list]
        #self._update_dynamic_edges()
        
        self.portfolio_value = self.initial_amount
        self.asset_memory = [self.initial_amount]
        self.portfolio_return_memory = [0.0]
        self.actions_memory = [np.array([1/self.stock_dim]*self.stock_dim)]
        self.fallback_active = False
        
        obs = np.array(self.state).T.astype(np.float32)
        #info = {"edges": self.static_edges + self.edges_dyn}
        return obs, {} #, info

    def step(self, actions):
        self.terminal = self.day >= len(self.df.Date.unique()) - 1

        if self.terminal:
            return np.array(self.state).T.astype(np.float32), 0.0, True, False, {}

        # 1. Cơ chế FALLBACK
        curr_dd = self._get_current_drawdown()

        old_fallback_status = self.fallback_active

        if curr_dd > self.fallback_thr:
            self.fallback_active = True
            if not old_fallback_status:
                print(f"*** Fallback activated at day {self.day} due to drawdown {curr_dd:.2f} ***")
            
        
        elif curr_dd < (self.fallback_thr * 0.5): # Nếu drawdown giảm xuống dưới 5%
            self.fallback_active = False # Trả lại quyền cho AI
            if old_fallback_status:
                print(f"*** Fallback deactivated at day {self.day}, drawdown improved to {curr_dd:.2f} ***")

        if self.fallback_active:
            # Khi drawdown sâu, ép về phân bổ an toàn (Equal weight)
            actual_weights = np.array([1/self.stock_dim] * self.stock_dim)
        else:
            actual_weights = self.softmax_normalization(actions)
            
        # 2. Cập nhật ngày và đồ thị định kỳ
        self.day += 1
        # if self.day % self.update_graph_period == 0:
        #     self._update_dynamic_edges()
            
        self.data = self.df.loc[self.df.Date == self.df.Date.unique()[self.day]]
        
        # 3. Tính toán PnL & Chi phí
        # Giả sử cột 'change' là % thay đổi giá trong ngày
        portfolio_return = (self.data['change'].values[:self.stock_dim] * 0.01 * actual_weights).sum()
        
        cost = np.abs(actual_weights - self.actions_memory[-1]).sum() * self.cost_rate
        new_portfolio_value = self.portfolio_value * (1 + portfolio_return - cost)

        # 4. Tính Reward rủi ro (Risk-aware Reward)
        # Phạt Volatility
        vol = np.std(self.portfolio_return_memory[-self.lookback_window:]) if len(self.portfolio_return_memory) > 1 else 0
        # Phạt Drawdown
        pnl_reward = (portfolio_return - cost) * self.reward_scaling
        # Thành phần phạt rủi ro
        risk_penalty = (self.lambda_vol * vol + self.lambda_dd * curr_dd)
        
        reward = pnl_reward - risk_penalty

        # in ra để check scale reward, vol, risk_penalty
        if self.day % 100 == 0: # Chỉ in sau mỗi 100 bước
            print(f"--- Day {self.day} Debug ---")
            print(f"PnL Raw: {portfolio_return - cost:.6f} | PnL Scaled: {pnl_reward:.6f}")
            print(f"Vol: {vol:.6f} | Drawdown: {curr_dd:.6f} | Penalty: {risk_penalty:.6f}")
            print(f"Final Reward: {reward:.6f} | Fallback: {self.fallback_active}")
            print(
                    f"PnL contrib: {pnl_reward:.4f} | "
                    f"DD contrib: {-self.lambda_dd * curr_dd:.4f} | "
                    f"Vol contrib: {-self.lambda_vol * vol:.4f}"
                )

        # Lưu lịch sử
        self.portfolio_value = new_portfolio_value
        self.asset_memory.append(new_portfolio_value)
        self.portfolio_return_memory.append(portfolio_return)
        self.actions_memory.append(actual_weights)
        
        self.state = [self.data[tech].values.tolist() for tech in self.tech_indicator_list]
        
        obs = np.array(self.state).T.astype(np.float32) # Chuyển từ (F, 21) thành (21, F)

        # Trả về info chứa Full Edges cho GraphSAGE
        info = {
            #"edges": self.static_edges + self.edges_dyn,
            "fallback": self.fallback_active,
            "dd": curr_dd
        }

        return obs, float(reward), False, False, info

    def softmax_normalization(self, actions):
        numerator = np.exp(actions)
        denominator = np.sum(np.exp(actions))
        return numerator / denominator

    def _print_terminal_stats(self):
        print("=================================")
        print(f"begin_total_asset: {self.asset_memory[0]}")
        print(f"end_total_asset: {self.portfolio_value}")
        
        df_daily_return = pd.DataFrame(self.portfolio_return_memory, columns=['daily_return'])
        if df_daily_return['daily_return'].std() != 0:
            sharpe = (252**0.5) * df_daily_return['daily_return'].mean() / df_daily_return['daily_return'].std()
            print(f"Sharpe: {sharpe}")
        print("=================================")

    def render(self, mode='human'):
        return np.array(self.state).astype(np.float32)

    def get_sb_env(self):
        e = DummyVecEnv([lambda: self])
        obs = e.reset()
        return e, obs