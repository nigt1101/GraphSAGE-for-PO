import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import List, Dict

from ray import state


class GraphPortfolioEnv(gym.Env):
    """
    Portfolio trading environment with GraphSAGE features
    Based on the GRL model from the paper
    """
    metadata = {"render.modes": ["human"]}
    
    def __init__(self,
                 df: pd.DataFrame,
                 stock_tickers: List[str],
                 graph_data,
                 initial_amount: float = 1000000,
                 transaction_cost: float = 0.0025,
                 tech_indicator_list: List[str] = None,
                 reward_scaling: float = 1,
                 print_verbosity: int = 10):
        """
        Args:
            df: DataFrame with columns [date, tic, close, ...features...]
            stock_tickers: List of stock symbols to trade
            graph_data: FinancialGraphData object
            initial_amount: Initial cash
            transaction_cost: Transaction cost rate (0.25% in paper)
            tech_indicator_list: List of technical indicator column names
            reward_scaling: Scale reward for training stability
            print_verbosity: Print frequency
        """
        super().__init__()
        
        self.df = df
        self.stock_tickers = stock_tickers
        self.graph_data = graph_data
        self.num_stocks = len(stock_tickers)
        self.initial_amount = initial_amount
        self.transaction_cost = transaction_cost
        self.tech_indicator_list = tech_indicator_list or []
        self.reward_scaling = reward_scaling
        self.print_verbosity = print_verbosity
        
        # Calculate state dimension
        self.num_nodes = len(graph_data.nodes)
        self.num_features = 1 + len(self.tech_indicator_list)
        self.state_dim = self.num_nodes * self.num_features
        
        # Action space: portfolio weights for m stocks
        self.action_space = spaces.Box(
            low=0, high=1, shape=(self.num_stocks,), dtype=np.float32
        )
        
        # Observation space: features for all nodes
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.state_dim,), dtype=np.float32
        )
        
        # Get unique dates
        self.dates = df.date.unique()
        self.max_step = len(self.dates) - 1
        
        print(f"\nEnvironment created:")
        print(f"  - Trading days: {len(self.dates)}")
        print(f"  - Stocks: {self.num_stocks}")
        print(f"  - State dimension: {self.state_dim}")
        print(f"  - Action dimension: {self.num_stocks}")
        
        # Episode tracking
        self.day = 0
        self.episode = 0
        self.terminal = False
        
        # Portfolio state
        self.cash = initial_amount
        self.portfolio_value = initial_amount
        self.portfolio_weights = np.zeros(self.num_stocks)
        self.stock_holdings = np.zeros(self.num_stocks)
        
        # Memory
        self.asset_memory = [initial_amount]
        self.actions_memory = []
        self.date_memory = [self.dates[0]]
        self.portfolio_return_memory = []
        
        # Costs and trades
        self.cost = 0
        self.trades = 0
        
    def reset(self, seed=None, options=None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self.day = 0
        self.terminal = False
        self.cash = self.initial_amount
        self.portfolio_value = self.initial_amount
        self.portfolio_weights = np.zeros(self.num_stocks)
        self.stock_holdings = np.zeros(self.num_stocks)
        
        self.asset_memory = [self.initial_amount]
        self.actions_memory = []
        self.date_memory = [self.dates[0]]
        self.portfolio_return_memory = []
        
        self.cost = 0
        self.trades = 0
        self.episode += 1
        
        state = self._get_state()
        
        return state, {}
    
    # def _get_state(self) -> np.ndarray:
    #     """
    #     Construct state vector with features for all nodes in graph
    #     Returns: [N * F] array where N=num_nodes, F=num_features
    #     """
    #     current_date = self.dates[self.day]
    #     day_data = self.df[self.df.date == current_date]
        
    #     # Initialize state array
    #     state = np.zeros((self.num_nodes, self.num_features))
        
    #     # Fill in features for each node
    #     for node_name in self.graph_data.nodes:
    #         node_idx = self.graph_data.node_to_idx[node_name]
            
    #         # Get data for this ticker
    #         ticker_data = day_data[day_data.tic == node_name]
            
    #         if len(ticker_data) > 0:
    #             ticker_data = ticker_data.iloc[0]
                
    #             # Feature 0: close price (normalized by 100)
    #             state[node_idx, 0] = ticker_data.close / 100.0
                
    #             # Other features: technical indicators
    #             for i, indicator in enumerate(self.tech_indicator_list):
    #                 if indicator in ticker_data:
    #                     state[node_idx, i + 1] = ticker_data[indicator]
        
    #     # Flatten to [N * F]
    #     return state.flatten().astype(np.float32)
    
    # Trong file env_setup.py -> GraphPortfolioEnv
    def _get_state(self) -> np.ndarray:
        current_date = self.dates[self.day]
        day_data = self.df[self.df.date == current_date]
        
        # Khởi tạo ma trận trạng thái [N, F]
        state = np.zeros((self.num_nodes, self.num_features))
        
        for node_name in self.graph_data.nodes:
            node_idx = self.graph_data.node_to_idx[node_name]
            ticker_data = day_data[day_data.tic == node_name]
            
            if len(ticker_data) > 0:
                ticker_row = ticker_data.iloc[0]
                
                # Gán toàn bộ đặc trưng đã được chuẩn hóa vào ma trận
                # Cột 0 là close, từ cột 1 trở đi là indicators
                #state[node_idx, 0] = ticker_row.close
                # Thay bằng log return
                state[node_idx, 0] = ticker_row.log_ret

                for i, indicator in enumerate(self.tech_indicator_list):
                    state[node_idx, i + 1] = ticker_row[indicator]
            else:
                # Xử lý trường hợp thiếu dữ liệu (Padding bằng 0 - trung bình sau chuẩn hóa Z-score)
                state[node_idx, :] = 0.0
                
        return state.flatten().astype(np.float32)
    
    # def step(self, actions):
    #     """Execute one step in environment"""
    #     self.terminal = self.day >= self.max_step
        
    #     if self.terminal:
    #         return self._handle_terminal()
        
    #     # Normalize actions to sum to 1 (portfolio weights)
    #     actions = np.array(actions)
    #     actions = np.clip(actions, 0, 1)
    #     if actions.sum() > 0:
    #         actions = actions / actions.sum()
    #     else:
    #         actions = np.ones(self.num_stocks) / self.num_stocks
        
    #     # Get current prices
    #     current_date = self.dates[self.day]
    #     day_data = self.df[self.df.date == current_date]
    #     current_prices = np.array([
    #         day_data[day_data.tic == ticker].close.values[0] 
    #         for ticker in self.stock_tickers
    #     ])
        
    #     # Calculate target portfolio value for each stock
    #     begin_portfolio_value = self.portfolio_value
    #     target_values = actions * self.portfolio_value
    #     current_values = self.stock_holdings * current_prices
        
    #     # Trong hàm step(), trước vòng lặp tính cost
    #     threshold = 0.005  # Chỉ giao dịch nếu định thay đổi trên 0.5% tỷ trọng
    #     total_cost = 0

    #     for i in range(self.num_stocks):
    #         weight_diff = abs(actions[i] - self.portfolio_weights[i])
            
    #         if weight_diff > threshold:
    #             # Thực hiện giao dịch và tính phí như cũ
    #             value_diff = target_values[i] - current_values[i]
    #             cost = abs(value_diff) * self.transaction_cost
    #             total_cost += cost
    #             self.stock_holdings[i] = (target_values[i] - cost) / current_prices[i]
    #         else:
    #             # Giữ nguyên số lượng cổ phiếu, không giao dịch, không tốn phí
    #             self.stock_holdings[i] = self.stock_holdings[i]
    #     # Execute rebalancing with transaction costs
    #     total_cost = 0
    #     for i in range(self.num_stocks):
    #         value_diff = target_values[i] - current_values[i]
            
    #         if abs(value_diff) > 1e-6:
    #             cost = abs(value_diff) * self.transaction_cost
    #             total_cost += cost
    #             self.trades += 1
    #             self.stock_holdings[i] = (target_values[i] - cost) / current_prices[i]
        
    #     self.cost += total_cost
    #     self.portfolio_weights = actions.copy()
    #     self.actions_memory.append(actions)
        
    #     # Move to next day
    #     self.day += 1
    #     next_date = self.dates[self.day]
    #     next_day_data = self.df[self.df.date == next_date]
    #     next_prices = np.array([
    #         next_day_data[next_day_data.tic == ticker].close.values[0]
    #         for ticker in self.stock_tickers
    #     ])
        
    #     # Calculate new portfolio value
    #     self.portfolio_value = (self.stock_holdings * next_prices).sum()
        
    #     # Calculate reward (logarithmic return as in paper)
    #     portfolio_return = np.log(self.portfolio_value / begin_portfolio_value)

    #     cost_ratio = total_cost / begin_portfolio_value
    #     reward = portfolio_return * self.reward_scaling - cost_ratio*1.2
        
    #     # Update memory
    #     self.asset_memory.append(self.portfolio_value)
    #     self.date_memory.append(next_date)
    #     self.portfolio_return_memory.append(portfolio_return)
        
    #     # Get next state
    #     state = self._get_state()
        
    #     return state, reward, self.terminal, False, {}
    
    def step(self, actions):
        self.terminal = self.day >= self.max_step
        if self.terminal:
            return self._handle_terminal()

        # 1. Chuẩn hóa hành động (Weights)
        actions = np.array(actions)
        actions = np.clip(actions, 0, 1)
        if actions.sum() > 0:
            actions = actions / actions.sum()
        else:
            actions = np.ones(self.num_stocks) / self.num_stocks

        # 2. Lấy dữ liệu ngày hiện tại (Lưu ý: Dùng giá RAW - chưa chuẩn hóa để tính tiền)
        current_date = self.dates[self.day]
        day_data = self.df[self.df.date == current_date]
        
        # GIẢ SỬ: Bạn có cột 'raw_close' hoặc tự lưu giá gốc trước khi chuẩn hóa
        # Nếu df truyền vào đã bị chuẩn hóa hết, bạn phải truyền thêm một cột giá gốc
        current_prices = np.array([
            day_data[day_data.tic == ticker].close.values[0] # Dùng giá gốc ở đây
            for ticker in self.stock_tickers
        ])

        begin_portfolio_value = self.portfolio_value
        target_values = actions * self.portfolio_value
        current_values = self.stock_holdings * current_prices

        # 3. THỰC HIỆN REBALANCING (Chỉ dùng 1 vòng lặp duy nhất)
        threshold = 0.005 # 0.5%
        total_cost = 0
        new_trades = 0

        for i in range(self.num_stocks):
            # Tính mức thay đổi trọng số định thực hiện
            weight_diff = abs(actions[i] - self.portfolio_weights[i])
            
            if weight_diff > threshold:
                value_diff = abs(target_values[i] - current_values[i])
                cost = value_diff * self.transaction_cost
                total_cost += cost
                new_trades += 1
                # Cập nhật số lượng cổ phiếu sau khi trừ phí
                self.stock_holdings[i] = (target_values[i] - cost) / current_prices[i]
            else:
                # Nếu không quá ngưỡng, giữ nguyên số lượng cổ phiếu cũ
                # Trọng số thực tế sẽ hơi lệch một chút do biến động giá
                self.stock_holdings[i] = self.stock_holdings[i]

        self.cost += total_cost
        self.trades += new_trades
        self.portfolio_weights = actions.copy()
        self.actions_memory.append(actions)

        # 4. Di chuyển sang ngày hôm sau để tính Giá trị tài sản mới
        self.day += 1
        next_date = self.dates[self.day]
        next_day_data = self.df[self.df.date == next_date]
        next_prices = np.array([
            next_day_data[next_day_data.tic == ticker].close.values[0] # Giá gốc
            for ticker in self.stock_tickers
        ])

        self.portfolio_value = (self.stock_holdings * next_prices).sum()

        # 5. TÍNH REWARD (Chuẩn bài báo + Penalty)
        portfolio_return = np.log(self.portfolio_value / begin_portfolio_value)
        cost_ratio = total_cost / begin_portfolio_value
        
        # Reward = Lợi nhuận - Phí giao dịch (nhân hệ số phạt 1.2 để ép AI bớt trade)
        #reward = (portfolio_return * self.reward_scaling) - (cost_ratio * 1.2)
        reward = (self.portfolio_value - begin_portfolio_value) / begin_portfolio_value
        reward -= 1.2 * cost_ratio
        reward *= self.reward_scaling

        self.portfolio_return_memory.append((self.portfolio_value - begin_portfolio_value) / begin_portfolio_value)

        self.asset_memory.append(self.portfolio_value)
        self.date_memory.append(next_date)
        
        state = self._get_state()

        info = {
        "portfolio_value": self.portfolio_value,
        "cost": total_cost,
        "portfolio_return": portfolio_return
        }

        return state, reward, self.terminal, False, info

    

    def _handle_terminal(self):
        """Handle terminal state and calculate metrics"""
        df_value = pd.DataFrame({
            'date': self.date_memory,
            'account_value': self.asset_memory
        })
        df_value['daily_return'] = df_value.account_value.pct_change()
        
        # Calculate metrics
        total_return = (self.portfolio_value - self.initial_amount) / self.initial_amount
        
        if df_value['daily_return'].std() != 0:
            sharpe = (252 ** 0.5) * df_value['daily_return'].mean() / df_value['daily_return'].std()
        else:
            sharpe = 0
        
        if self.episode % self.print_verbosity == 0:
            print(f"\n{'='*50}")
            print(f"Episode {self.episode} Complete")
            print(f"{'='*50}")
            print(f"Initial Value: ${self.initial_amount:,.2f}")
            print(f"Final Value: ${self.portfolio_value:,.2f}")
            print(f"Total Return: {total_return*100:.2f}%")
            print(f"Sharpe Ratio: {sharpe:.3f}")
            print(f"Total Cost: ${self.cost:,.2f}")
            print(f"Total Trades: {self.trades}")
            print(f"{'='*50}\n")
        
        state = self._get_state()
        return state, 0, self.terminal, False, {}
    
    def render(self, mode='human'):
        """Render environment state"""
        return self.portfolio_value
    
    def get_performance(self) -> Dict:
        """Calculate performance metrics"""
        df_value = pd.DataFrame({
            'date': self.date_memory,
            'account_value': self.asset_memory
        })
        df_value['daily_return'] = df_value.account_value.pct_change()
        
        total_return = (self.portfolio_value - self.initial_amount) / self.initial_amount
        
        if df_value['daily_return'].std() != 0:
            sharpe = (252 ** 0.5) * df_value['daily_return'].mean() / df_value['daily_return'].std()
            sortino_denominator = df_value[df_value['daily_return'] < 0]['daily_return'].std()
            if sortino_denominator != 0:
                sortino = (252 ** 0.5) * df_value['daily_return'].mean() / sortino_denominator
            else:
                sortino = 0
        else:
            sharpe = 0
            sortino = 0
        
        # Max drawdown
        cumulative = (1 + df_value['daily_return']).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = abs(drawdown.min())
        
        # Calmar ratio
        if max_drawdown != 0:
            calmar = (total_return * 252 / len(df_value)) / max_drawdown
        else:
            calmar = 0
        
        return {
            'total_return': total_return,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown': max_drawdown,
            'calmar_ratio': calmar,
            'total_trades': self.trades,
            'total_cost': self.cost,
            'asset_memory': self.asset_memory,
            'date_memory': self.date_memory
        }
