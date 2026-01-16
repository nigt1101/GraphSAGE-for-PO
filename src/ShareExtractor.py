import torch
import torch as th
from torch import nn
from typing import Callable, Dict, List, Optional, Tuple, Type, Union
import gym
from stable_baselines3.common.policies import ActorCriticPolicy
from torch_geometric.nn import GraphSAGE

class CustomNetwork(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        observation_space: gym.spaces.Box,
        num_nodes=21,
        adj=None, 
        last_layer_dim_pi: int = 10,
        last_layer_dim_vf: int = 1,
        corr_threshold=0.7
    ):
        super(CustomNetwork, self).__init__()
        self.feature = feature_dim
        self.num_nodes = num_nodes
        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf
        self.corr_threshold = corr_threshold
        
        # GNN Shared Extractor
        self.gnn_shared = GraphSAGE(
            in_channels=feature_dim, 
            hidden_channels=32, # feature_dim * 2
            num_layers=2, 
            out_channels=1
        )
        
        # CHỈNH SỬA TẠI ĐÂY: Logic nhận diện adj linh hoạt
        if adj is not None:
            if adj.shape[0] == 2: # Nếu truyền vào dạng COO (2 hàng)
                self.static_edge_index = adj.long()
            else: # Nếu truyền vào ma trận vuông (21x21)
                self.static_edge_index = adj.nonzero().t().contiguous()
        else:
            self.static_edge_index = torch.empty((2, 0), dtype=torch.long)

        self.policy_net = nn.Sequential(nn.Linear(10, last_layer_dim_pi), nn.ReLU())
        self.value_net = nn.Sequential(nn.Linear(10, last_layer_dim_vf), nn.ReLU())

    def _compute_dynamic_edges(self, x: th.Tensor) -> th.Tensor:
        """Tính cạnh động dựa trên độ tương đồng của features giữa các Stock (1-10)"""
        stocks = x[1:11, :] 
        # Cosine Similarity
        norm_stocks = stocks / (stocks.norm(dim=1, keepdim=True) + 1e-8)
        sim_matrix = th.mm(norm_stocks, norm_stocks.t())
        
        adj_dynamic = (sim_matrix > self.corr_threshold).int()
        dyn_edge_index = adj_dynamic.nonzero().t().contiguous()
        
        # Map lại index về (1-10)
        return dyn_edge_index + 1

    def forward(self, features: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        batch_size = features.shape[0]
        device = features.device
        
        # Đưa về (Batch, 21, F)
        x = features.view(batch_size, self.num_nodes, self.feature)
        
        all_pi = []
        all_vf = []
        
        static_edges = self.static_edge_index.to(device)
        
        for i in range(batch_size):
            dyn_edges = self._compute_dynamic_edges(x[i])
            # Gộp cạnh tĩnh và động
            full_edges = th.cat([static_edges, dyn_edges], dim=1)
            
            res = self.gnn_shared(x[i], full_edges)
            stock_res = th.squeeze(res[1:11, :], 1)
            
            all_pi.append(self.policy_net(stock_res))
            all_vf.append(self.value_net(stock_res))
            
        return th.stack(all_pi), th.stack(all_vf)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        pi, _ = self.forward(features)
        return pi

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        _, vf = self.forward(features)
        return vf


class CustomActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, adj=None, corr_threshold=0.7, *args, **kwargs):
        self.adj_matrix = adj 
        self.corr_threshold = corr_threshold # Lưu ngưỡng vào policy
        super().__init__(observation_space, action_space, lr_schedule, *args, **kwargs)
        # self.ortho_init = False # Chưa biết dòng này làm gì

    def _build_mlp_extractor(self) -> None:
        # Lấy số lượng chỉ báo (cột 2 của shape)
        f_dim = self.observation_space.shape[1] 
        self.mlp_extractor = CustomNetwork(
            feature_dim=f_dim,
            observation_space=self.observation_space,
            adj=self.adj_matrix,
            corr_threshold=self.corr_threshold # Truyền xuống CustomNetwork
        )