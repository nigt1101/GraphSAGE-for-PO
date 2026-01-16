import torch
import numpy as np
from torch_geometric.utils import to_undirected

Top10adj=np.array([[0,0, 1, 1, 1, 1, 1, 2, 2, 2, 2,   3, 3, 3, 4, 4, 4, 4, 5, 5, 5,  6, 6,  6, 6, 7, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10,10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 17, 18, 18, 18,19,20        ],
                   [0,18,1, 7, 8, 12,18,2, 9, 15,18,  3, 11,18,4, 5, 13,18,5, 13,18, 6, 10,14, 18,7, 8, 12,18,8, 12,18,9, 15,18,10, 14,18, 11, 18, 12, 18, 13, 18, 14, 18, 15, 18, 16, 18, 17, 18, 20, 18, 19, 20,19,20      ]])
# ['000001.SS', 'AAPL', 'AMZN', 'BRK-B', 'GOOG', 'GOOGL', 'JNJ', 'MSFT', 'NVDA', 'TSLA', 'UNH', 'XLF', 'XLK', 'XLP', 'XLV', 'XLY', '^FTSE', '^FVX', '^GSPC', '^N225', '^TNX']
# stock: [1:11]
from torch_geometric.utils import to_dense_adj
from torch_geometric.utils import dense_to_sparse
import networkx as nx
dense_adj=to_dense_adj(torch.tensor(Top10adj))

G=nx.DiGraph(np.array(dense_adj[0]))
G=G.to_undirected()
G=nx.adjacency_matrix(G)
adj=np.array(G.todense())
adj = dense_to_sparse(torch.tensor(adj))
adj =np.array(adj[0])
adj

