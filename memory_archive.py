import random
import torch


def clone_tensor_or_none(x):
    if x is None:
        return None
    return x.detach().clone()


def initialize_archive_entry(k, result):
    """
    为首次出现的 k 建立 archive 条目。
    """
    entry = {
        "k": int(k),

        # 历史最优
        "historical_best_energy": float(result["best_energy"]),
        "historical_best_sigma": clone_tensor_or_none(result.get("best_sigma")),
        "historical_best_prob": clone_tensor_or_none(result.get("best_prob")),
        "raw_state_for_restart": clone_tensor_or_none(
            result.get("raw_state_for_restart", result.get("best_prob"))
        ),

        # 最近一次
        "last_energy": float(result["best_energy"]),
        "last_sigma": clone_tensor_or_none(result.get("best_sigma")),
        "last_prob": clone_tensor_or_none(result.get("best_prob")),

        # revisit 统计
        "revisit_count": 0,
        "p_hot": 0.5,
        "p_rsb": 0.5,
        "last_selected_strategy": None
    }
    return entry


def sample_revisit_strategy(entry):
    """
    按 p_hot / p_rsb 轮盘赌选择策略。
    """
    p_hot = float(entry["p_hot"])
    r = random.random()
    return "hot" if r < p_hot else "rsb"


def perturb_prob_state(prob_state, noise_scale=0.05):
    """
    对 archived 概率状态做轻微扰动，用于 rsb 策略。
    默认输入形状假设为 [batch, N, q]。
    """
    if prob_state is None:
        return None

    perturbed = prob_state.detach().clone()
    noise = noise_scale * torch.randn_like(perturbed)
    perturbed = perturbed + noise
    perturbed = torch.clamp(perturbed, min=1e-8)

    # 按最后一维归一化
    perturbed = perturbed / perturbed.sum(dim=-1, keepdim=True)
    return perturbed


def update_archive_entry(entry, result, selected_strategy, delta=0.05, pmin=0.1, pmax=0.9):
    """
    根据本次运行结果更新 archive 条目。
    """
    old_best = float(entry["historical_best_energy"])
    new_energy = float(result["best_energy"])
    improved = new_energy < old_best

    # 更新最近一次结果
    entry["last_energy"] = new_energy
    entry["last_sigma"] = clone_tensor_or_none(result.get("best_sigma"))
    entry["last_prob"] = clone_tensor_or_none(result.get("best_prob"))
    entry["raw_state_for_restart"] = clone_tensor_or_none(
        result.get("raw_state_for_restart", result.get("best_prob"))
    )
    entry["last_selected_strategy"] = selected_strategy

    # 若改进，则更新历史最优
    if improved:
        entry["historical_best_energy"] = new_energy
        entry["historical_best_sigma"] = clone_tensor_or_none(result.get("best_sigma"))
        entry["historical_best_prob"] = clone_tensor_or_none(result.get("best_prob"))
        entry["raw_state_for_restart"] = clone_tensor_or_none(
            result.get("raw_state_for_restart", result.get("best_prob"))
        )

        if selected_strategy == "hot":
            entry["p_hot"] = min(pmax, entry["p_hot"] + delta)
        else:
            entry["p_hot"] = max(pmin, entry["p_hot"] - delta)
    else:
        if selected_strategy == "hot":
            entry["p_hot"] = max(pmin, entry["p_hot"] - delta)
        else:
            entry["p_hot"] = min(pmax, entry["p_hot"] + delta)

    entry["p_rsb"] = 1.0 - entry["p_hot"]
    entry["revisit_count"] += 1

    return entry, improved


def solve_with_memory_revisit(
    k,
    archive,
    solve_func,
    config
):
    """
    对单个 k 执行 memory-driven revisit。

    参数
    ----
    k : int
    archive : dict
    solve_func : callable
        必须支持 solve_func(k, init_prob) -> result
    config : dict

    返回
    ----
    result : dict
    archive : dict
    """
    k = int(k)

    # 首次访问：直接正常求解
    if k not in archive:
        result = solve_func(k, None)
        result["k"] = k
        result["from_archive"] = False
        result["selected_strategy"] = "fresh"

        archive[k] = initialize_archive_entry(k, result)

        result["revisit_count"] = archive[k]["revisit_count"]
        result["p_hot"] = archive[k]["p_hot"]
        result["p_rsb"] = archive[k]["p_rsb"]
        result["improved_archive_best"] = None
        return result, archive

    # revisited k
    entry = archive[k]

    if entry["raw_state_for_restart"] is None:
        entry["p_hot"] = 0.5
        entry["p_rsb"] = 0.5

    selected_strategy = sample_revisit_strategy(entry)

    if selected_strategy == "hot":
        init_prob = clone_tensor_or_none(entry["raw_state_for_restart"])
    else:
        init_prob = perturb_prob_state(
            entry["raw_state_for_restart"],
            noise_scale=config.get("archive_perturb_noise", 0.05)
        )

    result = solve_func(k, init_prob)
    result["k"] = k
    result["from_archive"] = True
    result["selected_strategy"] = selected_strategy

    archive[k], improved = update_archive_entry(
        entry=entry,
        result=result,
        selected_strategy=selected_strategy,
        delta=config.get("archive_prob_delta", 0.05),
        pmin=config.get("archive_pmin", 0.1),
        pmax=config.get("archive_pmax", 0.9)
    )

    result["revisit_count"] = archive[k]["revisit_count"]
    result["p_hot"] = archive[k]["p_hot"]
    result["p_rsb"] = archive[k]["p_rsb"]
    result["improved_archive_best"] = improved

    return result, archive


def evaluate_candidate_set_with_memory(candidate_set, archive, solve_func, config):
    """
    对候选集逐个执行 memory-driven revisit。
    """
    results = []
    for k in candidate_set:
        result, archive = solve_with_memory_revisit(
            k=k,
            archive=archive,
            solve_func=solve_func,
            config=config
        )
        results.append(result)
    return results, archive


def build_feedback_list_from_results(results):
    """
    提取给上层扰动算子使用的反馈信息。
    """
    feedback_list = []

    for result in results:
        feedback = {
            "k": int(result["k"]),
            "best_energy": float(result["best_energy"]),
            "mk": float(result["mk"]),
            "best_sigma": result.get("best_sigma", None),
            "selected_strategy": result.get("selected_strategy", None),
            "revisit_count": int(result.get("revisit_count", 0)),
            "p_hot": float(result.get("p_hot", 0.5)),
            "p_rsb": float(result.get("p_rsb", 0.5))
        }
        feedback_list.append(feedback)

    return feedback_list