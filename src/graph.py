# import numpy as np
# import torch 

# # Ma trận tĩnh đã lọc bỏ Stock-Stock (chỉ giữ Stock-Index/Sector)
# # Node 1-10 là Stocks, Node 0, 11-20 là Index/Sector
# filtered_adj = np.array([
#     [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 17, 18, 18, 18, 19, 20],
#     [0, 18, 1, 12, 18, 2, 15, 18, 3, 11, 18, 4, 13, 18, 5, 13, 18, 6, 14, 18, 7, 12, 18, 8, 12, 18, 9, 15, 18, 10, 14, 18, 11, 18, 12, 18, 13, 18, 14, 18, 15, 18, 16, 18, 17, 18, 20, 18, 19, 20, 19, 20]
# ])

# # Chuyển thành tensor để ném vào policy_kwargs
# adj = torch.tensor(filtered_adj, dtype=torch.long)

import numpy as np
import torch

# 1. Đây là mảng gốc bạn đã lọc (vẫn giữ nguyên)
filtered_adj_raw = np.array([
    [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 17, 18, 18, 18, 19, 20],
    [0, 18, 1, 12, 18, 2, 15, 18, 3, 11, 18, 4, 13, 18, 5, 13, 18, 6, 14, 18, 7, 12, 18, 8, 12, 18, 9, 15, 18, 10, 14, 18, 11, 18, 12, 18, 13, 18, 14, 18, 15, 18, 16, 18, 17, 18, 20, 18, 19, 20, 19, 20]
])

# 2. Tạo biến cho ENV: Chuyển mảng 2 hàng thành danh sách các cặp (tuple)
# Kết quả: [(0, 0), (0, 18), (1, 1), ...]
filtered_adj_for_env = [(int(filtered_adj_raw[0, i]), int(filtered_adj_raw[1, i])) for i in range(filtered_adj_raw.shape[1])]

# 3. Tạo biến cho POLICY (Bộ não): Giữ nguyên dạng Tensor 2 hàng
adj_static_tensor = torch.tensor(filtered_adj_raw, dtype=torch.long)