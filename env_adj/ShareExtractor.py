#inputs of extracted features 1,5,10
from typing import Callable, Dict, List, Optional, Tuple, Type, Union

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils import seeding
import torch
from torch import nn

from stable_baselines3 import PPO,DDPG
from stable_baselines3.common.policies import ActorCriticPolicy
from graph import adj
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from torch_geometric.nn import PNAConv, BatchNorm, global_add_pool, GraphSAGE

# class CustomNetwork(nn.Module):
#     def __init__(
#         self,
#         feature_dim: int,
#         observation_space: gym.spaces.Box,
#         num_nodes=21,
#         adj=adj,
#         last_layer_dim_pi: int = 10,
#         last_layer_dim_vf: int = 1,
#     ):
#         super(CustomNetwork, self).__init__()
#         # IMPORTANT:
#         # Save output dimensions, used to create the distributions
#         self.feature=feature_dim
#         self.num_nodes=num_nodes
#         self.latent_dim_pi = last_layer_dim_pi
#         self.latent_dim_vf = last_layer_dim_vf
#         # GNN layer
#         self.gnn_ac1=GraphSAGE(in_channels=feature_dim, hidden_channels=feature_dim, num_layers=2, out_channels=1).to(device)
#         self.gnn_cr1=GraphSAGE(in_channels=feature_dim, hidden_channels=feature_dim, num_layers=2, out_channels=1).to(device)
#         adj=torch.tensor(adj).to(device)
#         self.adj=torch.tensor(adj)
#         with torch.no_grad():
#           n_flatten =self.gnn_ac1(torch.permute(torch.as_tensor(observation_space.sample()[None]).float().to(device),(0,-1,-2)), edge_index=self.adj)
#         self.policy_net = nn.Sequential(

#             nn.Linear(self.num_nodes-11, last_layer_dim_pi), nn.ReLU()
#         )
#         # Value network
#         self.value_net = nn.Sequential(
#             nn.Linear(self.num_nodes-11, last_layer_dim_vf), nn.ReLU()
#         )
#     def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#         """
#         :return: (torch.Tensor, torch.Tensor) latent_policy, latent_value of the specified network.
#             If all layers are shared, then ``latent_policy == latent_value``
#         """
#         #1#50
#         features = torch.reshape(features,(-1,self.num_nodes,self.feature))
#         ac_features = self.gnn_ac1(features,self.adj)
#         cr_features = self.gnn_ac1(features,self.adj)
#         ac_features=torch.squeeze(ac_features[:,1:11,:],2)
#         cr_features=torch.squeeze(cr_features[:,1:11,:],2)
#         return self.policy_net(ac_features), self.value_net(cr_features)

#     def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
#         features=torch.reshape(features,(-1,self.num_nodes,self.feature))
#         features=self.gnn_ac1(features,self.adj)
#         features=features[:,1:11,:]
#         features=torch.squeeze(features,2)
#         return self.policy_net(features)

#     def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
#         features=torch.reshape(features,(-1,self.num_nodes,self.feature))
#         features=self.gnn_ac1(features,self.adj)
#         features=features[:,1:11,:]
#         features=torch.squeeze(features,2)
#         return self.value_net(features)

class CustomNetwork(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        observation_space: gym.spaces.Box,
        num_nodes=21,
        adj=adj,
        last_layer_dim_pi: int = 10,
        last_layer_dim_vf: int = 1,
    ):
        super(CustomNetwork, self).__init__()
        
        self.feature = feature_dim
        self.num_nodes = num_nodes
        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf
        
        # Đăng ký adj là một buffer để nó tự động chuyển sang GPU/CPU theo Model
        self.register_buffer("edge_index", torch.tensor(adj, dtype=torch.long))

        # GNN layers: out_channels nên để > 1 để giữ lại thông tin trước khi qua Linear
        # Ở đây tôi để out_channels=16 để làm embedding
        self.gnn_shared = GraphSAGE(
            in_channels=feature_dim, 
            hidden_channels=64, 
            num_layers=2, 
            out_channels=16
        )

        # Tính toán kích thước đầu vào cho Linear layer
        # Sau khi lọc lấy 10 stock từ 21 nodes, kích thước sẽ là 10 * 16 = 160
        input_lin_dim = 10 * 16 

        self.policy_net = nn.Sequential(
            nn.Linear(input_lin_dim, 64),
            nn.ReLU(),
            nn.Linear(64, last_layer_dim_pi),
            nn.ReLU()
        )
        
        self.value_net = nn.Sequential(
            nn.Linear(input_lin_dim, 64),
            nn.ReLU(),
            nn.Linear(64, last_layer_dim_vf),
            nn.ReLU()
        )

    def forward(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # 1. Reshape features từ (B, 21*32) hoặc (B, 21, 32) về đúng (B, N, F)
        batch_size = features.shape[0]
        x = features.view(batch_size, self.num_nodes, self.feature)

        # 2. Xử lý GNN cho từng item trong batch
        # Do PyG GraphSAGE bản cũ không hỗ trợ trực tiếp 3D tensor tốt, 
        # ta flatten Batch và Node thành (B*N, F)
        x_flat = x.reshape(-1, self.feature) 
        
        # Tạo edge_index cho toàn bộ batch (batching trick của PyG)
        # Tuy nhiên, nếu đồ thị là tĩnh và nhỏ, ta có thể dùng vòng lặp hoặc 
        # đơn giản là gọi GNN nếu dùng phiên bản PyG mới hỗ trợ 3D.
        # Cách an toàn nhất cho đồ thị tĩnh nhỏ:
        out = self.gnn_shared(x_flat, self.edge_index) # (B*N, out_channels)
        
        # 3. Reshape lại về (B, N, out_channels)
        out = out.view(batch_size, self.num_nodes, -1)

        # 4. Lọc lấy 10 stock nodes (index 1 đến 10)
        # Giả sử 0: Index, 1-10: Stocks, 11-20: Sectors
        stock_features = out[:, 1:11, :] 
        
        # 5. Flatten để đưa vào MLP: (B, 10 * 16)
        stock_features_flat = stock_features.reshape(batch_size, -1)

        return self.policy_net(stock_features_flat), self.value_net(stock_features_flat)

    def _get_latent(self, features: torch.Tensor) -> torch.Tensor:
        # Hàm phụ trợ cho forward_actor/critic
        batch_size = features.shape[0]
        x = features.view(batch_size, self.num_nodes, self.feature)
        x_flat = x.reshape(-1, self.feature)
        out = self.gnn_shared(x_flat, self.edge_index)
        out = out.view(batch_size, self.num_nodes, -1)
        return out[:, 1:11, :].reshape(batch_size, -1)

    def forward_actor(self, features: torch.Tensor) -> torch.Tensor:
        return self.policy_net(self._get_latent(features))

    def forward_critic(self, features: torch.Tensor) -> torch.Tensor:
        return self.value_net(self._get_latent(features))
    
class CustomActorCriticPolicy(ActorCriticPolicy):
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        action_space: gym.spaces.Space,
        lr_schedule: Callable[[float], float],
        net_arch: Optional[List[Union[int, Dict[str, List[int]]]]] = None,
        activation_fn: Type[nn.Module] = nn.Tanh,
        *args,
        **kwargs,
    ):
# model = DDPG("MlpPolicy", env, learning_rate=0.001,
#              verbose=1, tensorboard_log="./tensorboard_log/au_ag/")
# model = SAC("MlpLstmPolicy", env, learning_rate=0.001,
#            verbose=1, tensorboard_log="./tensorboard_log/au_ag/")

        super(CustomActorCriticPolicy, self).__init__(
            observation_space,
            action_space,
            lr_schedule,
            net_arch,
            activation_fn,
            # Pass remaining arguments to base class
            *args,
            **kwargs,
        )
        # Disable orthogonal initialization
        self.ortho_init = False

    def _build_mlp_extractor(self) -> None:
    # Sử dụng self.observation_space thay vì e_train_gym.observation_space
        self.mlp_extractor = CustomNetwork(
            feature_dim=32, 
            observation_space=self.observation_space 
        )