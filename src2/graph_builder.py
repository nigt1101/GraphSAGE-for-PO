import torch
from typing import List, Dict


class FinancialGraphData:
    """
    Manages the financial graph structure with stocks, sector funds, and market indexes
    Implements static graph as described in the paper
    """
    def __init__(self, 
                 stock_tickers: List[str],
                 sector_mapping: Dict[str, str],
                 market_indexes: List[str] = ['SPY', 'QQQ', 'DIA']):
        """
        Args:
            stock_tickers: List of stock symbols in portfolio
            sector_mapping: Dict mapping stock ticker to sector ETF (e.g., {'AAPL': 'XLK'})
            market_indexes: List of market index tickers
        """
        self.stock_tickers = stock_tickers
        self.sector_mapping = sector_mapping
        self.market_indexes = market_indexes
        
        # Get unique sectors
        self.sectors = list(set(sector_mapping.values()))
        
        # Build node list: stocks + sectors + market indexes
        self.nodes = stock_tickers + self.sectors + market_indexes
        self.node_to_idx = {node: idx for idx, node in enumerate(self.nodes)}
        
        # Build edge index
        self.edge_index = self._build_edge_index()
        
        print(f"Graph created with {len(self.nodes)} nodes:")
        print(f"  - {len(stock_tickers)} stocks")
        print(f"  - {len(self.sectors)} sector ETFs")
        print(f"  - {len(market_indexes)} market indexes")
        print(f"  - {self.edge_index.shape[1]} edges (undirected)")
        
    def _build_edge_index(self) -> torch.Tensor:
        """
        Build adjacency matrix as edge_index for PyTorch Geometric
        Implements the static graph structure from the paper
        """
        edges = []
        
        # 1. Connect each stock to its sector fund
        for stock, sector in self.sector_mapping.items():
            stock_idx = self.node_to_idx[stock]
            sector_idx = self.node_to_idx[sector]
            edges.append([stock_idx, sector_idx])
            edges.append([sector_idx, stock_idx])  # Undirected
        
        # 2. Connect all nodes to market indexes (depth 2 connectivity)
        for market_idx_ticker in self.market_indexes:
            market_idx = self.node_to_idx[market_idx_ticker]
            for node_idx in range(len(self.nodes)):
                if node_idx != market_idx:
                    edges.append([node_idx, market_idx])
                    edges.append([market_idx, node_idx])
        
        # 3. Connect stocks in same sector (as they are correlated)
        sector_stocks = {}
        for stock, sector in self.sector_mapping.items():
            if sector not in sector_stocks:
                sector_stocks[sector] = []
            sector_stocks[sector].append(stock)
        
        for sector, stocks in sector_stocks.items():
            for i, stock1 in enumerate(stocks):
                for stock2 in stocks[i+1:]:
                    idx1 = self.node_to_idx[stock1]
                    idx2 = self.node_to_idx[stock2]
                    edges.append([idx1, idx2])
                    edges.append([idx2, idx1])
        
        # Remove duplicates and convert to tensor
        edges = list(set(tuple(e) for e in edges))
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        
        return edge_index
    
    def get_stock_indices(self) -> List[int]:
        """Return indices of stock nodes only (for extracting stock embeddings)"""
        return [self.node_to_idx[stock] for stock in self.stock_tickers]
    
    def visualize_graph(self):
        """Visualize the financial graph structure"""
        try:
            import networkx as nx
            import matplotlib.pyplot as plt
            
            G = nx.Graph()
            
            # Add nodes with types
            for i, node in enumerate(self.nodes):
                if node in self.stock_tickers:
                    G.add_node(node, node_type='stock')
                elif node in self.sectors:
                    G.add_node(node, node_type='sector')
                else:
                    G.add_node(node, node_type='market')
            
            # Add edges
            edge_list = self.edge_index.t().numpy()
            for edge in edge_list:
                G.add_edge(self.nodes[edge[0]], self.nodes[edge[1]])
            
            # Draw
            pos = nx.spring_layout(G, k=0.5, iterations=50)
            
            # Color by type
            colors = []
            for node in G.nodes():
                if G.nodes[node]['node_type'] == 'stock':
                    colors.append('lightblue')
                elif G.nodes[node]['node_type'] == 'sector':
                    colors.append('lightgreen')
                else:
                    colors.append('orange')
            
            plt.figure(figsize=(12, 8))
            nx.draw(G, pos, node_color=colors, with_labels=True, 
                   node_size=1000, font_size=8, font_weight='bold')
            plt.title("Financial Graph Structure")
            plt.tight_layout()
            plt.savefig('results/financial_graph.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("Graph visualization saved to results/financial_graph.png")
            
        except ImportError:
            print("NetworkX not available for visualization")