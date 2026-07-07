import torch
from .problem import OptimizationProblem
from math import log


def entropy_q(p):
    """
    p is the probabilities for each group, shape [batch, N, q], with q denoting the number of groups
    return - \sum_{i=1}^N sum_{t=1}^q p(t)*\log p(t)
    """
    return - (p * torch.log(p)).sum(2).sum(1)


def entropy_grad_q(p):
    return -p * (torch.log(p) - (p * torch.log(p)).sum(2, keepdim=True).expand(p.shape))


def entropy_binary(p):
    return -((p * torch.log(p)) + (1 - p) * torch.log(1 - p)).sum(1)


def entropy_grad_binary(p):
    grad = -(p * (1 - p) * (p.log() - (1 - p).log()))
    return grad


class Solver:
    def __init__(
            self,
            problem, num_trials, num_steps, betamin=0.01, betamax=0.5,
            anneal='inverse', optimizer='adam', learning_rate=0.1, dev='cuda',
            dtype=torch.float32, seed=1, q=2, manual_grad=False,
            h_factor=0.01, sparse=False
        ):
        self.dtype = dtype
        self.dev = dev

        if anneal == 'lin':
            betas = torch.linspace(betamin, betamax, num_steps)
        elif anneal == 'exp':
            betas = torch.exp(torch.linspace(log(betamin), log(betamax), num_steps))
        elif anneal == 'inverse':
            betas = 1 / torch.linspace(betamax, betamin, num_steps)
        else:
            raise ValueError("Unknown anneal type.")

        self.betas = betas.to(self.dtype).to(self.dev)
        self.num_trials = num_trials
        self.seed = seed
        self.q = q
        self.manual_grad = manual_grad
        self.h_factor = h_factor
        self.problem = problem
        self.problem.set_up_couplings_status(dev, dtype)
        self.problem.extra_preparation(num_trials, sparse)
        self.binary = True if self.problem.problem_type in ['maxcut', 'vertexcover'] else False

        if self.binary:
            assert self.q == 2

        self.optimizer = optimizer
        self.learning_rate = learning_rate

        # 支持外部初始化与最终概率缓存
        self.init_prob = None
        self.init_field = None
        self.last_marginal = None

    def set_initial_probability(self, init_prob: torch.Tensor):
        """
        设置初始概率状态。
        对于多类问题，形状应为 [batch, N, q] 或 [N, q]。
        对于二元问题，若传 [batch, N, 2]，后续会自动转为 field。
        """
        if init_prob is None:
            self.init_prob = None
            return

        init_prob = init_prob.detach().clone().to(device=self.dev, dtype=self.dtype)

        if self.binary:
            if init_prob.ndim == 3 and init_prob.shape[-1] == 2:
                pass
            elif init_prob.ndim == 2:
                pass
            else:
                raise ValueError(
                    f"Binary problem 的 init_prob 应为 [batch, N, 2] 或 [batch, N]，当前为 {tuple(init_prob.shape)}"
                )
        else:
            if init_prob.ndim == 2:
                init_prob = init_prob.unsqueeze(0)
            if init_prob.ndim != 3:
                raise ValueError(
                    f"Multiclass problem 的 init_prob 应为 [batch, N, q] 或 [N, q]，当前为 {tuple(init_prob.shape)}"
                )
            if init_prob.shape[-1] != self.q:
                raise ValueError(
                    f"init_prob 最后一维应为 q={self.q}，当前为 {init_prob.shape[-1]}"
                )

        self.init_prob = init_prob
        self.init_field = None

    def set_initial_field(self, init_field: torch.Tensor):
        """
        直接设置初始 field h。
        """
        if init_field is None:
            self.init_field = None
            return

        init_field = init_field.detach().clone().to(device=self.dev, dtype=self.dtype)

        if self.binary:
            if init_field.ndim != 2:
                raise ValueError(
                    f"Binary problem 的 init_field 应为 [batch, N]，当前为 {tuple(init_field.shape)}"
                )
        else:
            if init_field.ndim == 2:
                init_field = init_field.unsqueeze(0)
            if init_field.ndim != 3:
                raise ValueError(
                    f"Multiclass problem 的 init_field 应为 [batch, N, q] 或 [N, q]，当前为 {tuple(init_field.shape)}"
                )
            if init_field.shape[-1] != self.q:
                raise ValueError(
                    f"init_field 最后一维应为 q={self.q}，当前为 {init_field.shape[-1]}"
                )

        self.init_field = init_field
        self.init_prob = None

    def _build_field_from_probability(self, init_prob: torch.Tensor) -> torch.Tensor:
        """
        将概率初始化转换为 field 初始化。
        """
        init_prob = torch.clamp(init_prob, min=1e-8, max=1 - 1e-8)

        if self.binary:
            # 若传入 [batch, N, 2]，取第 1 类概率；若已是 [batch, N]，直接用
            if init_prob.ndim == 3 and init_prob.shape[-1] == 2:
                p1 = init_prob[:, :, 1]
            else:
                p1 = init_prob
            h = torch.log(p1) - torch.log(1 - p1)
        else:
            # softmax(h)=p，可取 h = log(p)
            h = torch.log(init_prob)

        return h

    def initialize(self):
        """
        初始化优化变量 h。
        优先级：
        1. init_field
        2. init_prob -> 转换为 field
        3. 随机初始化
        """
        if self.seed >= 0:
            torch.manual_seed(self.seed)

        if self.init_field is not None:
            h = self.init_field.detach().clone().to(device=self.dev, dtype=self.dtype)

        elif self.init_prob is not None:
            prob = self.init_prob.detach().clone().to(device=self.dev, dtype=self.dtype)

            # 自动扩展 batch 维
            if not self.binary and prob.ndim == 2:
                prob = prob.unsqueeze(0)

            h = self._build_field_from_probability(prob)

        else:
            if self.binary:
                h = self.h_factor * torch.randn(
                    [self.num_trials, self.problem.num_nodes],
                    device=self.dev, dtype=self.dtype
                )
            else:
                h = self.h_factor * torch.randn(
                    [self.num_trials, self.problem.num_nodes, self.q],
                    device=self.dev, dtype=self.dtype
                )

        # 若外部传入 batch=1，但当前 num_trials>1，则自动扩展
        if self.binary:
            if h.shape[0] == 1 and self.num_trials > 1:
                h = h.repeat(self.num_trials, 1)
        else:
            if h.shape[0] == 1 and self.num_trials > 1:
                h = h.repeat(self.num_trials, 1, 1)

        if self.manual_grad:
            h.requires_grad = False
        else:
            h.requires_grad = True

        return h

    def set_up_optimizer(self, params):
        if self.optimizer == 'adam':
            self.opt = torch.optim.Adam([params], lr=self.learning_rate)
        elif self.optimizer == 'rmsprop':
            self.opt = torch.optim.RMSprop(
                [params], lr=self.learning_rate, alpha=0.98, eps=1e-08,
                weight_decay=0.01, momentum=0.91, centered=False
            )
        else:
            raise ValueError("Unknown optimizer, valid choices are ['adam', 'rmsprop'].")

    def iterate(self):
        h = self.initialize()
        self.set_up_optimizer(h)

        for step in range(len(self.betas)):
            p = torch.sigmoid(h) if self.binary else torch.softmax(h, dim=2)
            self.opt.zero_grad()

            if self.binary:
                entropy = entropy_binary
            else:
                entropy = entropy_q

            if self.manual_grad:
                # manual_grad 模式下，problem.manual_grad(p) 约定返回“完整显式梯度”，
                # 已包含 1/beta * (ln p + 1) 这一熵项贡献，
                # 因此这里不再重复减 entropy_grad / beta。
                if hasattr(self.problem, "current_beta"):
                    self.problem.current_beta = float(self.betas[step].item())

                h.grad = self.problem.manual_grad(p)
            else:
                free_energy = self.problem.expectation(p) - entropy(p) / self.betas[step]
                free_energy.backward(gradient=torch.ones_like(free_energy))

            self.opt.step()

        final_p = torch.sigmoid(h) if self.binary else torch.softmax(h, dim=2)
        return final_p

    def solve(self):
        marginal = self.iterate()
        self.last_marginal = marginal.detach().clone()
        configs, results = self.problem.inference_value(marginal)
        return configs, results