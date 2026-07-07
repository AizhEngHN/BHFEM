import numpy as np
import torch
from dataclasses import dataclass
from typing import Union


# 定义允许输入的邻接矩阵类型
# 可以是 numpy.ndarray，也可以是 torch.Tensor
ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass
class GraphInput:
    """
    图输入的数据结构

    属性说明：
    ----------
    adj_matrix : torch.Tensor
        处理后的邻接矩阵，类型统一为 torch.Tensor
    num_nodes : int
        图的节点数
    num_edges : int
        图的边数（无向图中只统计一次，即上三角非零边数）
    weighted : bool
        是否为带权图
    device : str
        当前张量所在设备，例如 "cpu" 或 "cuda"
    dtype : torch.dtype
        邻接矩阵的数据类型
    """
    adj_matrix: torch.Tensor
    num_nodes: int
    num_edges: int
    weighted: bool
    device: str
    dtype: torch.dtype


def load_graph_from_adjacency(
    adjacency: ArrayLike,
    make_binary: bool = False,
    remove_self_loops: bool = True,
    symmetrize: str = "avg",
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    edge_eps: float = 1e-12,
) -> GraphInput:
    """
    输入一个图的邻接矩阵，输出统一格式的图结构对象。

    参数说明：
    ----------
    adjacency : np.ndarray 或 torch.Tensor
        输入的邻接矩阵，要求为 n×n 的方阵。

    make_binary : bool, 默认 False
        是否将图转为二值图。
        如果为 True，则所有绝对值大于 edge_eps 的元素都置为 1，其余置为 0。

    remove_self_loops : bool, 默认 True
        是否去除自环。
        如果为 True，则将邻接矩阵对角线元素全部置为 0。

    symmetrize : str, 默认 "avg"
        用于将邻接矩阵转为对称矩阵的方法，适用于无向图。
        可选值包括：
        - "avg"   : 使用 (A + A^T) / 2
        - "max"   : 使用 max(A, A^T)
        - "upper" : 保留上三角，然后复制到下三角

    device : str, 默认 "cpu"
        输出张量所在设备，例如 "cpu" 或 "cuda"。

    dtype : torch.dtype, 默认 torch.float32
        输出邻接矩阵的数据类型。

    edge_eps : float, 默认 1e-12
        判断边是否存在的阈值。
        当某个元素绝对值大于 edge_eps 时，认为存在一条边。

    返回：
    ----------
    GraphInput
        统一格式的图结构对象，包含邻接矩阵、节点数、边数等信息。

    异常：
    ----------
    TypeError
        如果输入 adjacency 既不是 numpy.ndarray 也不是 torch.Tensor。

    ValueError
        如果输入 adjacency 不是二维方阵；
        或 symmetrize 参数不在允许范围内。
    """

    # ==========================================================
    # 第一步：将输入统一转换为 torch.Tensor
    # ==========================================================
    if isinstance(adjacency, np.ndarray):
        # 如果输入是 numpy 数组，则转为 torch 张量
        A = torch.tensor(adjacency, dtype=dtype)
    elif isinstance(adjacency, torch.Tensor):
        # 如果输入本身就是 torch 张量，则只统一数据类型
        A = adjacency.to(dtype=dtype)
    else:
        # 输入类型不合法，抛出异常
        raise TypeError("输入 adjacency 必须是 numpy.ndarray 或 torch.Tensor 类型。")

    # ==========================================================
    # 第二步：检查输入是否为二维方阵
    # ==========================================================
    if A.ndim != 2:
        raise ValueError("输入 adjacency 必须是二维矩阵。")

    if A.shape[0] != A.shape[1]:
        raise ValueError("输入 adjacency 必须是方阵，即形状应为 (n, n)。")

    # 获取节点数
    n = A.shape[0]

    # ==========================================================
    # 第三步：根据需要去除自环
    # ==========================================================
    if remove_self_loops:
        # clone 一份，避免直接修改原始输入
        A = A.clone()
        # 将对角线全部置为 0
        A.fill_diagonal_(0.0)

    # ==========================================================
    # 第四步：根据指定策略对称化
    # 这里默认按照无向图处理
    # ==========================================================
    if symmetrize == "avg":
        # 方式1：取平均
        A = 0.5 * (A + A.T)
    elif symmetrize == "max":
        # 方式2：逐元素取较大值
        A = torch.maximum(A, A.T)
    elif symmetrize == "upper":
        # 方式3：只保留上三角，然后复制给下三角
        A = torch.triu(A, diagonal=1)
        A = A + A.T
    else:
        raise ValueError("参数 symmetrize 只能取 'avg'、'max' 或 'upper'。")

    # ==========================================================
    # 第五步：如果需要，转成二值图
    # ==========================================================
    if make_binary:
        # 大于阈值的边记为 1，其余记为 0
        A = (A.abs() > edge_eps).to(dtype)

    # ==========================================================
    # 第六步：统计无向图的边数
    # 只统计上三角（不含对角线）中非零元素的个数
    # ==========================================================
    # 构造上三角掩码
    upper_mask = torch.triu(
        torch.ones((n, n), dtype=torch.bool, device=A.device),
        diagonal=1
    )

    # 提取上三角元素
    upper_values = A[upper_mask]

    # 判断哪些位置存在边
    edge_mask = upper_values.abs() > edge_eps

    # 统计边数
    num_edges = int(edge_mask.sum().item())

    # ==========================================================
    # 第七步：判断是否为带权图
    # 如果所有非零边权都等于 1，则认为是非带权图
    # 否则认为是带权图
    # ==========================================================
    if num_edges == 0:
        # 如果图中没有边，这里默认记为非带权图
        weighted = False
    else:
        # 取出所有非零边权
        nonzero_edges = upper_values[edge_mask]
        # 判断这些边权是否全都等于 1
        weighted = not torch.all(torch.isclose(nonzero_edges, torch.ones_like(nonzero_edges)))

    # ==========================================================
    # 第八步：将邻接矩阵移动到指定设备
    # ==========================================================
    A = A.to(device)

    # ==========================================================
    # 第九步：封装成统一的数据结构并返回
    # ==========================================================
    graph = GraphInput(
        adj_matrix=A,
        num_nodes=n,
        num_edges=num_edges,
        weighted=weighted,
        device=device,
        dtype=dtype
    )

    return graph



#
# import numpy as np
#
# # 构造一个简单的邻接矩阵
# A = np.array([
#     [0, 1, 1, 0],
#     [1, 0, 1, 1],
#     [1, 1, 0, 0],
#     [0, 1, 0, 0]
# ], dtype=float)
#
# # 调用输入接口函数
# graph = load_graph_from_adjacency(
#     adjacency=A,
#     make_binary=False,         # 是否转成0/1图
#     remove_self_loops=True,    # 是否去掉自环
#     symmetrize="avg",          # 对称化方式
#     device="cpu",              # 输出设备
#     dtype=torch.float32        # 数据类型
# )
#
# # 打印结果
# print("节点数:", graph.num_nodes)
# print("边数:", graph.num_edges)
# print("是否带权:", graph.weighted)
# print("邻接矩阵:")
# print(graph.adj_matrix)