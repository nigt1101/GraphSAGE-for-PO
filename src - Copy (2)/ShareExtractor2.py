import torch
import torch.nn as nn
import gym
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from torch_geometric.nn import GraphSAGE

class CustomNetwork(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: gym.spaces.Box,
        feature_dim: int,       # Đây là đầu vào của GNN (số chỉ báo)
        adj=None, 
        gnn_layers=2, 
        gnn_channels=16,
        corr_threshold=0.7,
        num_nodes=21
    ):
        # Tính toán output_dim: 10 cổ phiếu * 16 channels ẩn (sau GNN)
        # Hoặc 10 cổ phiếu * 1 (nếu out_channels=1)
        gnn_out_dim = 1 
        latent_size = 10 * gnn_out_dim 
        
        super(CustomNetwork, self).__init__(observation_space, latent_size)
        
        self.feature_in = feature_dim
        self.num_nodes = num_nodes
        self.corr_threshold = corr_threshold
        
        # GNN Shared Extractor
        self.gnn_shared = GraphSAGE(
            in_channels=feature_dim, 
            hidden_channels=gnn_channels, 
            num_layers=gnn_layers, 
            out_channels=gnn_out_dim
        )
        
        # Xử lý ma trận Adj
        if adj is not None:
            if adj.shape[0] == 2:
                self.static_edge_index = adj.long()
            else:
                self.static_edge_index = adj.nonzero().t().contiguous()
        else:
            self.static_edge_index = torch.empty((2, 0), dtype=torch.long)

    def _compute_dynamic_edges(self, x):
        # Giữ nguyên logic tính Cosine Similarity của bạn
        stocks = x[1:11, :] 
        norm_stocks = stocks / (stocks.norm(dim=1, keepdim=True) + 1e-8)
        sim_matrix = torch.mm(norm_stocks, norm_stocks.t())
        adj_dynamic = (sim_matrix > self.corr_threshold).int()
        dyn_edge_index = adj_dynamic.nonzero().t().contiguous()
        return dyn_edge_index + 1

    def forward(self, features):
        batch_size = features.shape[0]
        device = features.device
        
        # Đưa về (Batch, 21, F)
        x = features.view(batch_size, self.num_nodes, self.feature_in)
        static_edges = self.static_edge_index.to(device)
        
        batch_outputs = []
        for i in range(batch_size):
            dyn_edges = self._compute_dynamic_edges(x[i])
            full_edges = torch.cat([static_edges, dyn_edges], dim=1)
            
            res = self.gnn_shared(x[i], full_edges) # (21, out_channels)
            # Chỉ lấy output của 10 stocks
            stock_res = res[1:11, :].reshape(-1) # Flatten thành vector
            batch_outputs.append(stock_res)
            
        return torch.stack(batch_outputs) # Trả về (Batch, 10)

class CustomActorCriticPolicy(ActorCriticPolicy):
    def __init__(self, observation_space, action_space, lr_schedule, adj=None, corr_threshold=0.7, **kwargs):
        # Lấy tham số GNN ra khỏi kwargs để tránh lỗi khi truyền vào super()
        gnn_layers = kwargs.pop("gnn_layers", 2)
        gnn_channels = kwargs.pop("gnn_channels", 16)
        
        # Định nghĩa kiến trúc Policy và Value heads sau GNN (Ví dụ: mỗi head thêm 1 lớp 10 nodes)
        # Tương ứng với policy_net và value_net cũ của bạn
        net_arch = [dict(pi=[10], vf=[10])] 

        super(CustomActorCriticPolicy, self).__init__(
            observation_space, 
            action_space, 
            lr_schedule,
            net_arch=net_arch,
            features_extractor_class=CustomNetwork,
            features_extractor_kwargs=dict(
                feature_dim=observation_space.shape[1], 
                adj=adj, 
                gnn_layers=gnn_layers, 
                gnn_channels=gnn_channels,
                corr_threshold=corr_threshold
            ),
            **kwargs
        )