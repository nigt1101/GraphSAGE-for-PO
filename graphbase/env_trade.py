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

class StockPortfolioEnv(gym.Env):
    metadata = {'render.modes': ['human']}

    def __init__(self,
                 df,
                 stock_dim,
                 hmax,
                 initial_amount,
                 transaction_cost_pct,
                 reward_scaling,
                 state_space,
                 action_space,
                 tech_indicator_list,
                 nodes=21,
                 Random_Start=False,
                 lookback=252,
                 cost_rate=0.0005,
                 day=0):
        super(StockPortfolioEnv, self).__init__()
        
        self.random_start = Random_Start
        self.day = day
        self.lookback = lookback
        self.df = df.replace([np.inf, -np.inf, np.nan], 0)
        self.stock_dim = stock_dim
        self.hmax = hmax
        self.initial_amount = initial_amount
        self.transaction_cost_pct = transaction_cost_pct
        self.reward_scaling = reward_scaling
        self.state_space = state_space
        self.nodes = nodes
        self.tech_indicator_list = tech_indicator_list
        self.cost_rate = cost_rate

        # ĐỊNH NGHĨA SPACES THEO CHUẨN GYMNASIUM
        self.action_space = spaces.Box(low=0, high=1, shape=(self.stock_dim,), dtype=np.float32)
        # Thay đổi shape từ (32, 21) thành (21, 32)
        self.observation_space = spaces.Box(
            low=-np.inf, 
            high=np.inf, 
            shape=(self.nodes, len(self.tech_indicator_list)), # (Nodes, Features)
            dtype=np.float32
        )

        self.terminal = False
        self.portfolio_value = self.initial_amount
        self.asset_memory = [self.initial_amount]
        self.portfolio_return_memory = [0]
        self.actions_memory = [[1/self.stock_dim] * self.stock_dim]
        
        # Khởi tạo dữ liệu ngày đầu tiên
        self.data = self.df.loc[self.day, :]
        self.date_memory = [self.data.Date.unique()[0]]

    def reset(self, seed=None, options=None):
        # Bắt buộc gọi super().reset để khởi tạo seed
        super().reset(seed=seed)

        if self.random_start:
            self.day = self.np_random.choice(100)
        else:
            self.day = 0
            
        self.data = self.df.loc[self.day, :]
        # self.state = [self.data[tech].values.tolist() for tech in self.tech_indicator_list]
        # Chuyển đổi list of lists thành numpy array và Transpose nó
        state_raw = np.array([self.data[tech].values.tolist() for tech in self.tech_indicator_list]) 
        self.state = state_raw.T # Đổi từ (32, 21) thành (21, 32)
        
        self.portfolio_value = self.initial_amount
        self.terminal = False
        self.asset_memory = [self.initial_amount]
        self.portfolio_return_memory = [0]
        self.actions_memory = [[1/self.stock_dim] * self.stock_dim]
        self.date_memory = [self.data.Date.unique()[0]]

        obs = np.array(self.state).astype(np.float32)
        info = {}
        return obs, info

    def step(self, actions):
        # Kiểm tra điều kiện kết thúc
        self.terminal = self.day >= len(self.df.index.unique()) - 1

        if self.terminal:
            # Logic ghi log khi kết thúc episode
            self._print_terminal_stats()
            obs = np.array(self.state).astype(np.float32)
            return obs, 0.0, True, False, {}

        else:
            # weights = self.softmax_normalization(actions)
            # self.actions_memory.append(weights)
            
            # last_day_memory = self.data
            
            # self.day += 1
            # self.data = self.df.loc[self.day, :]
            # self.state = [self.data[tech].values.tolist() for tech in self.tech_indicator_list]
            
            # # Tính toán lợi nhuận (Sửa lại chỉ số để khớp với stock_dim của bạn)
            # # Giả sử change của các mã nằm trong dải stock_dim
            # portfolio_return = (self.data.change.values[:self.stock_dim] * 0.01 * weights).sum()
            
            # # Cập nhật giá trị tài sản
            # new_portfolio_value = self.portfolio_value * (1 + portfolio_return)
            # self.portfolio_value = new_portfolio_value
            # self.portfolio_return_memory.append(portfolio_return)
            # self.date_memory.append(self.data.Date.unique()[0])
            # self.asset_memory.append(new_portfolio_value)
            
            # # Tính toán chi phí giao dịch
            # #cost = np.abs((self.actions_memory[-1] - self.actions_memory[-2])).sum() * self.cost_rate
            # cost = (
            #     np.abs(self.actions_memory[-1] - self.actions_memory[-2]).sum()
            #     * self.cost_rate
            #     * self.portfolio_value
            # )
            # #reward = (portfolio_return - cost) * self.reward_scaling
            # self.portfolio_value -= cost
            # reward = np.log(self.portfolio_value / self.asset_memory[-1])
            # obs = np.array(self.state).astype(np.float32)
            
            # # Gymnasium yêu cầu: obs, reward, terminated, truncated, info
            # return obs, float(reward), False, False, {}
            prev_portfolio_value = self.portfolio_value

            weights = self.softmax_normalization(actions)
            self.actions_memory.append(weights)

            self.day += 1
            self.data = self.df.loc[self.day, :]
            #self.state = [self.data[tech].values.tolist() for tech in self.tech_indicator_list]
            # Chuyển đổi list of lists thành numpy array và Transpose nó
            state_raw = np.array([self.data[tech].values.tolist() for tech in self.tech_indicator_list]) 
            self.state = state_raw.T # Đổi từ (32, 21) thành (21, 32)

            portfolio_return = (
                self.data.change.values[:self.stock_dim] * 0.01 * weights
            ).sum()

            self.portfolio_value *= (1 + portfolio_return)

            turnover = np.abs(self.actions_memory[-1] - self.actions_memory[-2]).sum()
            cost = turnover * self.cost_rate * prev_portfolio_value

            self.portfolio_value -= cost

            reward = np.log(self.portfolio_value / prev_portfolio_value)

            self.asset_memory.append(self.portfolio_value)
            self.portfolio_return_memory.append(portfolio_return)
            self.date_memory.append(self.data.Date.unique()[0])

            obs = np.array(self.state, dtype=np.float32)
            return obs, float(reward), False, False, {}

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