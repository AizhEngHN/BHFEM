import torch
from FEM import FEM
from toughness_problem import FixedKToughnessProblem


class FixedKToughnessFEMWrapper:
    """
    fixed-k toughness 下层问题的 FEM 封装器。
    """

    def __init__(
        self,
        adjacency_matrix: torch.Tensor,
        k: int,
        config: dict,
        lower_bound: int,
        upper_bound: int
    ):
        self.adjacency_matrix = adjacency_matrix
        self.k = int(k)
        self.config = config
        self.lower_bound = int(lower_bound)
        self.upper_bound = int(upper_bound)

        self.num_nodes = adjacency_matrix.shape[0]

        edge_mask = torch.triu(adjacency_matrix > 0, diagonal=1)
        self.num_edges = int(edge_mask.sum().item())

        self.problem_def = FixedKToughnessProblem(
            k=self.k,
            alpha=float(config["alpha"]),
            lambda_=float(config["lambda_"]),
            lower_bound=self.lower_bound,
            upper_bound=self.upper_bound,
            device=config.get("device", "cpu"),
            dtype=self._resolve_dtype()
        )

    def _resolve_dtype(self):
        dtype_value = self.config.get("dtype", torch.float32)

        if isinstance(dtype_value, torch.dtype):
            return dtype_value

        if isinstance(dtype_value, str):
            if dtype_value == "float32":
                return torch.float32
            if dtype_value == "float64":
                return torch.float64

        raise ValueError(f"不支持的 dtype 配置：{dtype_value}")

    def _use_manual_grad(self) -> bool:
        """
        只有当：
        1. 配置 manual_grad=True
        2. problem_def 提供 fem_grad_func
        才启用显式梯度
        """
        config_flag = bool(self.config.get("manual_grad", False))
        has_grad_func = hasattr(self.problem_def, "fem_grad_func") and callable(
            getattr(self.problem_def, "fem_grad_func")
        )
        return config_flag and has_grad_func

    def _build_fem_instance(self) -> FEM:
        use_manual_grad = self._use_manual_grad()
        customize_grad_func = self.problem_def.fem_grad_func if use_manual_grad else None

        fem = FEM.from_couplings(
            problem_type="customize",
            num_nodes=self.num_nodes,
            num_interactions=self.num_edges,
            couplings=self.adjacency_matrix,
            customize_expected_func=self.problem_def.fem_expected_func,
            customize_grad_func=customize_grad_func,
            customize_infer_func=self.problem_def.fem_infer_func
        )

        dtype = self._resolve_dtype()

        fem.set_up_solver(
            num_trials=int(self.config.get("num_trials", 100)),
            num_steps=int(self.config.get("num_steps", 1000)),
            betamin=float(self.config.get("betamin", 0.01)),
            betamax=float(self.config.get("betamax", 0.5)),
            anneal=self.config.get("anneal", "inverse"),
            optimizer=self.config.get("optimizer", "adam"),
            learning_rate=float(self.config.get("learning_rate", 0.1)),
            dev=self.config.get("device", "cpu"),
            dtype=dtype,
            seed=int(self.config.get("seed", 1)),
            q=self.k + 1,
            manual_grad=use_manual_grad,
            h_factor=float(self.config.get("h_factor", 0.01)),
            sparse=bool(self.config.get("sparse", False))
        )

        return fem

    def _one_hot_prob_from_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        if sigma.ndim == 1:
            sigma = sigma.unsqueeze(0)

        sigma = sigma.long()
        prob = torch.nn.functional.one_hot(
            sigma,
            num_classes=self.k + 1
        ).to(self._resolve_dtype())

        return prob

    def _normalize_init_prob(self, init_prob: torch.Tensor) -> torch.Tensor:
        if init_prob is None:
            return None

        dtype = self._resolve_dtype()
        dev = self.config.get("device", "cpu")

        init_prob = init_prob.detach().clone().to(device=dev, dtype=dtype)

        if init_prob.ndim == 2:
            init_prob = init_prob.unsqueeze(0)

        if init_prob.ndim != 3:
            raise ValueError(
                f"init_prob 应为二维或三维张量，当前维度为 {init_prob.ndim}。"
            )

        if init_prob.shape[1] != self.num_nodes:
            raise ValueError(
                f"init_prob 的第二维应为顶点数 {self.num_nodes}，当前为 {init_prob.shape[1]}。"
            )

        if init_prob.shape[2] != self.k + 1:
            raise ValueError(
                f"init_prob 的第三维应为状态数 {self.k + 1}，当前为 {init_prob.shape[2]}。"
            )

        init_prob = torch.clamp(init_prob, min=1e-8)
        init_prob = init_prob / init_prob.sum(dim=2, keepdim=True)

        return init_prob

    def _try_set_initial_probability(self, fem: FEM, init_prob: torch.Tensor) -> bool:
        if init_prob is None:
            return False

        init_prob = self._normalize_init_prob(init_prob)

        if hasattr(fem, "set_initial_probability"):
            fem.set_initial_probability(init_prob)
            return True

        return False

    def _extract_best_prob(self, fem: FEM, best_idx: int, best_sigma: torch.Tensor) -> torch.Tensor:
        best_prob = None

        if hasattr(fem, "last_marginal"):
            final_marginal = fem.last_marginal
            if final_marginal is not None:
                if not isinstance(final_marginal, torch.Tensor):
                    final_marginal = torch.tensor(final_marginal, dtype=self._resolve_dtype())

                final_marginal = final_marginal.detach().clone()

                if final_marginal.ndim == 3 and final_marginal.shape[0] > best_idx:
                    best_prob = final_marginal[best_idx:best_idx + 1]

        if best_prob is None:
            best_prob = self._one_hot_prob_from_sigma(best_sigma)

        return best_prob

    def solve(self, init_prob=None) -> dict:
        fem = self._build_fem_instance()

        init_prob_was_provided = init_prob is not None
        init_prob_was_used = False

        if init_prob_was_provided:
            init_prob_was_used = self._try_set_initial_probability(fem, init_prob)

        all_sigma, all_energy = fem.solve()

        if not isinstance(all_sigma, torch.Tensor):
            all_sigma = torch.tensor(all_sigma)

        if not isinstance(all_energy, torch.Tensor):
            all_energy = torch.tensor(all_energy, dtype=torch.float32)

        all_sigma = all_sigma.detach().cpu()
        all_energy = all_energy.detach().cpu()

        best_idx = int(torch.argmin(all_energy).item())
        best_sigma = all_sigma[best_idx].long()
        best_energy = float(all_energy[best_idx].item())

        best_prob = self._extract_best_prob(fem, best_idx, best_sigma)

        feedback = self.problem_def.build_feedback_from_solution(
            best_sigma=best_sigma,
            best_energy=best_energy,
            best_prob=best_prob
        )

        result_dict = {
            "k": self.k,
            "best_energy": best_energy,
            "best_sigma": best_sigma,
            "best_prob": best_prob,
            "raw_state_for_restart": feedback["raw_state_for_restart"],
            "mk": feedback["mk"],
            "feedback": feedback,
            "all_sigma": all_sigma,
            "all_energy": all_energy,
            "best_index": best_idx,
            "init_prob_was_provided": init_prob_was_provided,
            "init_prob_was_used": init_prob_was_used
        }

        return result_dict