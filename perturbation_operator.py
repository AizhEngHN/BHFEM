import math
import random
from typing import List, Dict, Tuple


def judge_feasibility(best_energy: float, mk: float) -> Tuple[bool, float]:
    """
    根据下层返回的最优能量值和当前层阈值判断是否可行。

    参数：
    ----------
    best_energy : float
        下层 fixed-k 优化返回的最优能量值 E_k^*

    mk : float
        当前层的可行性阈值 M_k

    返回：
    ----------
    is_feasible : bool
        是否可行

    delta_energy : float
        违反度 ΔE_k = max(0, E_k^* - M_k)
    """
    delta_energy = max(0.0, best_energy - mk)
    is_feasible = best_energy <= mk
    return is_feasible, delta_energy


def local_search_operator(
    current_k: int,
    k_min: int,
    k_max: int,
    tau: float
) -> Tuple[int, int, int]:
    """
    局部向上邻域搜索算子。

    当当前层可行时，不再只做 {0,1} 的固定微调，
    而是在一个小的向上局部邻域内随机采样：

        k' = k + delta_k,
        delta_k ∈ {0,1,...,Delta_k}

    其中：
        Delta_k = max(1, ceil(tau * (k_max - k_min)))

    参数：
    ----------
    current_k : int
        当前参数 k

    k_min : int
        搜索区间下界

    k_max : int
        搜索区间上界

    tau : float
        局部邻域比例参数，例如 0.05

    返回：
    ----------
    new_k : int
        扰动后的参数

    delta_k : int
        实际采样得到的局部步长

    local_radius : int
        局部邻域半径 Delta_k
    """
    interval_length = k_max - k_min
    local_radius = max(1, math.ceil(tau * interval_length))

    delta_k = random.randint(0, local_radius)
    new_k = current_k + delta_k

    return new_k, delta_k, local_radius


def global_jump_operator(
    current_k: int,
    delta_energy: float,
    mk: float,
    k_min: int,
    k_max: int,
    rho: float,
    eta: float,
    epsilon: float
) -> Tuple[int, int]:
    """
    全局跳跃算子。

    当当前层不可行时，按照违反度自适应确定向下跳跃步长。

    参数：
    ----------
    current_k : int
        当前参数 k

    delta_energy : float
        当前层违反度 ΔE_k

    mk : float
        当前层阈值 M_k

    k_min : int
        合法区间下界

    k_max : int
        合法区间上界

    rho : float
        最大跳跃比例超参数

    eta : float
        违反度敏感度超参数

    epsilon : float
        数值稳定项

    返回：
    ----------
    new_k : int
        扰动后的参数

    jump_size : int
        本次跳跃步长 Δ_k
    """
    interval_length = k_max - k_min
    delta_max = max(1, math.floor(rho * interval_length))

    scaled_violation = eta * delta_energy / (mk + epsilon)

    jump_size = max(
        1,
        math.ceil(delta_max * math.tanh(scaled_violation))
    )

    new_k = current_k - jump_size
    return new_k, jump_size


def project_to_interval(value: int, lower_bound: int, upper_bound: int) -> int:
    """
    将整数投影到给定区间内。
    """
    return max(lower_bound, min(value, upper_bound))


def perturbation_based_candidate_generation(
    population: List[int],
    feedback_list: List[Dict],
    lower_bound: int,
    upper_bound: int,
    config: Dict
) -> Tuple[List[int], List[Dict]]:
    """
    基于扰动的候选生成函数。

    规则：
    ----------
    1. 若当前层可行，则执行局部向上邻域搜索
    2. 若当前层不可行，则执行基于违反度的全局向下跳跃
    3. 最终结果投影回合法区间

    参数：
    ----------
    population : List[int]
        当前种群，每个个体是一个整数 k

    feedback_list : List[Dict]
        与 population 一一对应的下层反馈列表，
        每个元素至少包含：
        - best_energy
        - mk

    lower_bound : int
        合法区间下界

    upper_bound : int
        合法区间上界

    config : Dict
        配置字典，要求至少包含：
        - random_seed
        - rho
        - eta
        - epsilon
        - tau

    返回：
    ----------
    candidate_set : List[int]
        生成的新候选集合

    feedback_records : List[Dict]
        调试记录
    """
    if len(population) != len(feedback_list):
        raise ValueError(
            f"population 长度 {len(population)} 与 feedback_list 长度 {len(feedback_list)} 不一致。"
        )

    random_seed = config["random_seed"]
    rho = config["rho"]
    eta = config["eta"]
    epsilon = config["epsilon"]
    tau = config.get("tau", 0.05)

    if random_seed >= 0:
        random.seed(random_seed)

    candidate_set = []
    feedback_records = []

    for current_k, feedback in zip(population, feedback_list):
        k_min = lower_bound
        k_max = upper_bound

        best_energy = float(feedback["best_energy"])
        mk = float(feedback["mk"])

        is_feasible, delta_energy = judge_feasibility(best_energy, mk)

        if is_feasible:
            new_k, local_step, local_radius = local_search_operator(
                current_k=current_k,
                k_min=k_min,
                k_max=k_max,
                tau=tau
            )
            jump_size = 0
            operator_type = "local_search_upward"
        else:
            new_k, jump_size = global_jump_operator(
                current_k=current_k,
                delta_energy=delta_energy,
                mk=mk,
                k_min=k_min,
                k_max=k_max,
                rho=rho,
                eta=eta,
                epsilon=epsilon
            )
            local_step = None
            local_radius = None
            operator_type = "global_jump"

        projected_k = project_to_interval(new_k, k_min, k_max)
        candidate_set.append(projected_k)

        feedback_records.append({
            "current_k": current_k,
            "best_energy": best_energy,
            "mk": mk,
            "is_feasible": is_feasible,
            "delta_energy": delta_energy,
            "operator_type": operator_type,
            "local_radius": local_radius,
            "local_step": local_step,
            "jump_size": jump_size,
            "raw_new_k": new_k,
            "projected_k": projected_k,
            "tau": tau,
            "rho": rho,
            "eta": eta,
            "epsilon": epsilon
        })

    return candidate_set, feedback_records


if __name__ == "__main__":
    test_population = [14, 15, 16, 17, 18]
    test_feedback = [
        {"best_energy": 1.0, "mk": 1.0},
        {"best_energy": 1.2, "mk": 1.0},
        {"best_energy": 0.8, "mk": 1.0},
        {"best_energy": 1.5, "mk": 1.0},
        {"best_energy": 1.0, "mk": 1.0},
    ]

    test_config = {
        "random_seed": 42,
        "tau": 0.05,
        "rho": 0.2,
        "eta": 1.0,
        "epsilon": 1e-8
    }

    candidates, records = perturbation_based_candidate_generation(
        population=test_population,
        feedback_list=test_feedback,
        lower_bound=2,
        upper_bound=20,
        config=test_config
    )

    print("原始种群：", test_population)
    print("生成候选：", candidates)
    print("\n详细记录：")
    for i, record in enumerate(records, start=1):
        print(f"个体 {i}: {record}")