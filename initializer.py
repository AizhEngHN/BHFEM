import random
import math
import time
from typing import List, Tuple


def initialize_population(graph, config: dict) -> Tuple[List[int], dict]:
    """
    根据图结构信息和配置参数初始化上层种群。

    当前问题中：
    - 每个个体表示一个固定参数 k
    - k 的理论合法范围为 [2, n-1]
    - 初始化时，个体仅在 [ceil(range_prp * k_max), k_max] 范围内生成

    参数：
    ----------
    graph : GraphInput
        图输入对象，要求至少包含属性 graph.num_nodes

    config : dict
        配置字典，要求至少包含：
        - population_size
        - random_seed
        - allow_duplicate_individuals
        - range_prp

    返回：
    ----------
    population : List[int]
        初始化得到的种群，每个元素是一个整数 k

    init_info : dict
        初始化辅助信息
    """

    # ==========================================================
    # 第一步：读取图的顶点数
    # ==========================================================
    num_nodes = graph.num_nodes

    # ==========================================================
    # 第二步：检查图规模是否合法
    # ==========================================================
    if num_nodes < 3:
        raise ValueError(
            f"图的顶点数必须至少为 3，当前 num_nodes = {num_nodes}，"
            "无法构造合法的 k 取值范围 [2, n-1]。"
        )

    # ==========================================================
    # 第三步：读取配置中的超参数
    # ==========================================================
    population_size = config["population_size"]
    random_seed = config["random_seed"]
    allow_duplicate_individuals = config["allow_duplicate_individuals"]
    range_prp = config["range_prp"]

    # ==========================================================
    # 第四步：设置随机种子
    # ==========================================================
    if random_seed >= 0:
        random.seed(random_seed)

    # ==========================================================
    # 第五步：确定理论合法范围
    # ==========================================================
    k_min = 2
    k_max = num_nodes - 1

    # ==========================================================
    # 第六步：确定初始化采样范围
    # ==========================================================
    init_k_min = max(k_min, math.ceil(range_prp * k_max))
    init_k_max = k_max

    if init_k_min > init_k_max:
        raise ValueError(
            f"初始化范围非法：init_k_min = {init_k_min}, init_k_max = {init_k_max}。"
        )
    start_time = time.time()
    # ==========================================================
    # 第七步：生成初始种群
    # ==========================================================
    if allow_duplicate_individuals:
        population = [
            random.randint(init_k_min, init_k_max)
            for _ in range(population_size)
        ]
    else:
        candidate_pool = list(range(init_k_min, init_k_max + 1))

        if population_size > len(candidate_pool):
            raise ValueError(
                f"当前设置不允许重复个体，但种群规模 population_size = {population_size} "
                f"大于初始化区间内可选 k 的个数 {len(candidate_pool)}。"
            )

        population = random.sample(candidate_pool, population_size)

    # ==========================================================
    # 第八步：整理初始化辅助信息
    # ==========================================================
    init_info = {
        "num_nodes": num_nodes,
        "population_size": population_size,
        "k_min": k_min,
        "k_max": k_max,
        "range_prp": range_prp,
        "init_k_min": init_k_min,
        "init_k_max": init_k_max,
        "allow_duplicate_individuals": allow_duplicate_individuals
    }

    return population, init_info