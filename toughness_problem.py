import torch


class FixedKToughnessProblem:
    """
    固定 k 的韧度下层问题定义类。

    本类负责：
    1. 固定 k 的平均场期望能量
    2. 固定 k 的显式梯度
    3. 从平均场概率解码离散状态
    4. 计算离散状态下的真实能量
    5. 向 FEM customize 接口提供 expected_func / grad_func / infer_func

    状态定义：
    ----------
    对每个顶点 i，其状态 sigma_i ∈ {0, 1, ..., k}
    - sigma_i = 0 : 顶点被删除
    - sigma_i = a : 顶点被分配到第 a 个标签，a ∈ {1, ..., k}
    """

    def __init__(
        self,
        k: int,
        alpha: float,
        lambda_: float,
        lower_bound: int,
        upper_bound: int,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32
    ):
        """
        初始化固定 k 的韧度问题定义。
        """
        self.k = int(k)
        self.alpha = float(alpha)
        self.lambda_ = float(lambda_)
        self.lower_bound = int(lower_bound)
        self.upper_bound = int(upper_bound)
        self.device = device
        self.dtype = dtype

        # 当前阶段按你的设定，直接把 M_k 固定为问题上界
        self.mk = float(upper_bound)

        # manual_grad 模式下由 solver 在每一步写入当前 beta
        self.current_beta = None

    def _check_expected_probability_tensor(self, p: torch.Tensor, num_nodes: int):
        """
        检查 expectation / manual_grad 阶段传入的概率张量是否合法。
        当前 FEM 在 expectation 阶段传入：
            p.shape = [batch, N, q]
        其中 q = k + 1
        """
        if p.ndim != 3:
            raise ValueError(
                f"概率张量 p 应为三维张量 [batch, N, q]，当前维度为 {p.ndim}。"
            )

        if p.shape[1] != num_nodes:
            raise ValueError(
                f"概率张量第二维应为顶点数 {num_nodes}，当前为 {p.shape[1]}。"
            )

        if p.shape[2] != self.k + 1:
            raise ValueError(
                f"概率张量第三维应为状态数 k+1={self.k + 1}，当前为 {p.shape[2]}。"
            )

    def _reshape_infer_probability(self, adjacency_matrix: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        将 FEM 在 inference 阶段传入的二维概率张量恢复为三维。
        输入 p 形状为 [batch*N, q]，恢复为 [batch, N, q]。
        """
        num_nodes = adjacency_matrix.shape[0]

        if p.ndim != 2:
            raise ValueError(
                f"inference 阶段传入的 p 应为二维张量 [batch*N, q]，当前维度为 {p.ndim}。"
            )

        if p.shape[1] != self.k + 1:
            raise ValueError(
                f"inference 阶段传入的 p 第二维应为状态数 k+1={self.k + 1}，当前为 {p.shape[1]}。"
            )

        if p.shape[0] % num_nodes != 0:
            raise ValueError(
                f"inference 阶段传入的 p 第一维 {p.shape[0]} 不能被顶点数 {num_nodes} 整除，无法恢复 batch 维。"
            )

        batch_size = p.shape[0] // num_nodes
        p = p.view(batch_size, num_nodes, self.k + 1)
        return p

    def compute_expected_energy(self, adjacency_matrix: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        计算固定 k 下的平均场期望能量。

        U_MF^{(k)}
        =
        sum_i p_{i,0}
        +
        alpha * sum_(i,j)∈E [ (1-p_{i,0})(1-p_{j,0}) - sum_{a=1}^k p_{i,a}p_{j,a} ]
        +
        lambda * sum_{a=1}^k prod_i (1-p_{i,a})

        输入：
        ----------
        p.shape = [batch, N, k+1]

        返回：
        ----------
        energy : [batch]
        """
        A = adjacency_matrix.to(device=p.device, dtype=p.dtype)
        num_nodes = A.shape[0]

        self._check_expected_probability_tensor(p, num_nodes)

        batch_size = p.shape[0]

        # 第一项：删除代价
        deletion_cost = p[:, :, 0].sum(dim=1)

        # 第二项：冲突边惩罚
        edge_mask = torch.triu(A > 0, diagonal=1)
        edge_index = edge_mask.nonzero(as_tuple=False)

        if edge_index.shape[0] > 0:
            row = edge_index[:, 0]
            col = edge_index[:, 1]

            p_i0 = p[:, row, 0]
            p_j0 = p[:, col, 0]

            p_i_label = p[:, row, 1:]
            p_j_label = p[:, col, 1:]

            retained_term = (1.0 - p_i0) * (1.0 - p_j0)
            same_label_term = (p_i_label * p_j_label).sum(dim=2)

            edge_penalty = self.alpha * (retained_term - same_label_term).sum(dim=1)
        else:
            edge_penalty = torch.zeros(batch_size, device=p.device, dtype=p.dtype)

        # 第三项：空标签惩罚
        empty_label_penalty = torch.zeros(batch_size, device=p.device, dtype=p.dtype)

        for a in range(1, self.k + 1):
            empty_prob_a = torch.prod(1.0 - p[:, :, a], dim=1)
            empty_label_penalty = empty_label_penalty + self.lambda_ * empty_prob_a

        energy = deletion_cost + edge_penalty + empty_label_penalty
        return energy

    def compute_manual_gradient(self, adjacency_matrix: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        使用完整显式梯度：

        State s=0:
        g_i^p(0)=1-α∑_j[1-p_{j,0}] + (1/β)(ln p_{i,0}+1)

        State s=a∈{1,...,k}:
        g_i^p(a)=-α∑_j p_{j,a}
                 -λ∏_{l != i}(1-p_{l,a})
                 +(1/β)(ln p_{i,a}+1)

        注意：
        ----------
        这里的求和按邻接关系实现，即对邻居求和。
        若要严格运行这套“完整显式梯度”，solver_fem.py 的 manual_grad 分支
        不能再额外减 entropy_grad / beta。
        """
        if self.current_beta is None:
            raise ValueError(
                "manual_grad 模式下 current_beta 尚未设置。"
                "需要由 solver 在每一步迭代前写入当前 beta。"
            )

        beta = torch.tensor(self.current_beta, device=p.device, dtype=p.dtype)
        A = adjacency_matrix.to(device=p.device, dtype=p.dtype)
        num_nodes = A.shape[0]

        self._check_expected_probability_tensor(p, num_nodes)

        grad = torch.zeros_like(p)
        eps = 1e-12

        # ----------------------------------------------------------
        # State s = 0
        # g_i^p(0)=1-α∑_j[1-p_{j,0}] + (1/β)(ln p_{i,0}+1)
        # ----------------------------------------------------------
        p0 = p[:, :, 0]  # [batch, N]
        retained_neighbor_sum = torch.matmul((1.0 - p0), A.T)  # [batch, N]
        entropy_term_0 = (torch.log(torch.clamp(p0, min=eps)) + 1.0) / beta
        grad[:, :, 0] = 1.0 - self.alpha * retained_neighbor_sum + entropy_term_0

        # ----------------------------------------------------------
        # State s = a in {1,...,k}
        # g_i^p(a)=-α∑_j p_{j,a}
        #          -λ∏_{l != i}(1-p_{l,a})
        #          +(1/β)(ln p_{i,a}+1)
        # ----------------------------------------------------------
        for a in range(1, self.k + 1):
            p_a = p[:, :, a]  # [batch, N]

            # -alpha * sum_{j in N(i)} p_{j,a}
            same_label_grad = -self.alpha * torch.matmul(p_a, A.T)

            # -lambda * prod_{l != i}(1-p_{l,a})
            one_minus = 1.0 - p_a
            total_prod = torch.prod(one_minus, dim=1, keepdim=True)
            safe_one_minus = torch.clamp(one_minus, min=eps)
            prod_except_i = total_prod / safe_one_minus
            empty_grad = -self.lambda_ * prod_except_i

            entropy_term_a = (torch.log(torch.clamp(p_a, min=eps)) + 1.0) / beta

            grad[:, :, a] = same_label_grad + empty_grad + entropy_term_a

        return grad

    def decode_configuration(self, p: torch.Tensor) -> torch.Tensor:
        """
        根据平均场概率做 argmax 解码，得到离散状态配置。
        """
        if p.ndim != 3:
            raise ValueError(
                f"decode_configuration 中 p 应为三维张量 [batch, N, q]，当前维度为 {p.ndim}。"
            )

        sigma = torch.argmax(p, dim=2)
        return sigma

    def compute_discrete_energy(self, adjacency_matrix: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """
        计算离散配置 sigma 下的真实能量 E_k(sigma)。
        """
        A = adjacency_matrix.to(device=sigma.device)
        num_nodes = A.shape[0]

        if sigma.ndim != 2:
            raise ValueError(
                f"sigma 应为二维张量 [batch, N]，当前维度为 {sigma.ndim}。"
            )

        if sigma.shape[1] != num_nodes:
            raise ValueError(
                f"sigma 第二维应为顶点数 {num_nodes}，当前为 {sigma.shape[1]}。"
            )

        batch_size = sigma.shape[0]
        sigma = sigma.long()

        # 第一项：删除代价
        deletion_cost = (sigma == 0).to(self.dtype).sum(dim=1)

        # 第二项：冲突边惩罚
        edge_mask = torch.triu(A > 0, diagonal=1)
        edge_index = edge_mask.nonzero(as_tuple=False)

        if edge_index.shape[0] > 0:
            row = edge_index[:, 0]
            col = edge_index[:, 1]

            sigma_i = sigma[:, row]
            sigma_j = sigma[:, col]

            undeleted_i = (sigma_i != 0)
            undeleted_j = (sigma_j != 0)
            different_label = (sigma_i != sigma_j)

            violating_edge = undeleted_i & undeleted_j & different_label
            edge_penalty = self.alpha * violating_edge.to(self.dtype).sum(dim=1)
        else:
            edge_penalty = torch.zeros(batch_size, device=sigma.device, dtype=self.dtype)

        # 第三项：空标签惩罚
        empty_label_penalty = torch.zeros(batch_size, device=sigma.device, dtype=self.dtype)

        for a in range(1, self.k + 1):
            is_empty = torch.all(sigma != a, dim=1)
            empty_label_penalty = empty_label_penalty + self.lambda_ * is_empty.to(self.dtype)

        energy = deletion_cost + edge_penalty + empty_label_penalty
        return energy

    def fem_expected_func(self, adjacency_matrix: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        提供给 FEM customize 接口的期望函数。
        """
        return self.compute_expected_energy(adjacency_matrix, p)

    def fem_grad_func(self, adjacency_matrix: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        提供给 FEM customize 接口的显式梯度函数。
        """
        return self.compute_manual_gradient(adjacency_matrix, p)

    def fem_infer_func(self, adjacency_matrix: torch.Tensor, p: torch.Tensor):
        """
        提供给 FEM customize 接口的推断函数。
        """
        p_reshaped = self._reshape_infer_probability(adjacency_matrix, p)
        sigma = self.decode_configuration(p_reshaped)
        energy = self.compute_discrete_energy(adjacency_matrix, sigma)
        return sigma, energy

    def build_feedback_from_solution(
        self,
        best_sigma: torch.Tensor,
        best_energy: float,
        best_prob: torch.Tensor = None
    ) -> dict:
        """
        将下层结果整理成统一反馈字典，供上层使用。
        """
        feedback = {
            "best_energy": float(best_energy),
            "mk": float(self.mk),
            "best_sigma": best_sigma.detach().clone(),
            "best_prob": None if best_prob is None else best_prob.detach().clone(),
            "raw_state_for_restart": None if best_prob is None else best_prob.detach().clone()
        }
        return feedback