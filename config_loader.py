import os
import yaml


def load_config(config_path: str) -> dict:
    """
    读取 YAML 配置文件，并检查关键字段是否合法。

    参数：
    ----------
    config_path : str
        配置文件路径，例如 "config.yaml"

    返回：
    ----------
    dict
        读取后的配置字典
    """

    # ==========================================================
    # 第一步：检查配置文件是否存在
    # ==========================================================
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")

    # ==========================================================
    # 第二步：读取 YAML 文件
    # ==========================================================
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    if config is None:
        raise ValueError("配置文件为空，请检查 config.yaml 内容。")

    # ==========================================================
    # 第三步：检查必要字段是否存在
    # ==========================================================
    required_keys = [
        "population_size",
        "random_seed",
        "allow_duplicate_individuals",
        "range_prp",
        "p_loc",
        "rho",
        "eta",
        "epsilon"
    ]

    for key in required_keys:
        if key not in config:
            raise ValueError(f"配置文件缺少必要字段：{key}")

    # ==========================================================
    # 第四步：检查字段合法性
    # ==========================================================
    if not isinstance(config["population_size"], int) or config["population_size"] <= 0:
        raise ValueError("population_size 必须是正整数。")

    if not isinstance(config["random_seed"], int):
        raise ValueError("random_seed 必须是整数。")

    if not isinstance(config["allow_duplicate_individuals"], bool):
        raise ValueError("allow_duplicate_individuals 必须是布尔值。")

    if not isinstance(config["range_prp"], (int, float)):
        raise ValueError("range_prp 必须是数值类型。")
    if not (0 < config["range_prp"] <= 1):
        raise ValueError("range_prp 必须满足 0 < range_prp <= 1。")

    if not isinstance(config["p_loc"], (int, float)):
        raise ValueError("p_loc 必须是数值类型。")
    if not (0 <= config["p_loc"] <= 1):
        raise ValueError("p_loc 必须满足 0 <= p_loc <= 1。")

    if not isinstance(config["rho"], (int, float)):
        raise ValueError("rho 必须是数值类型。")
    if not (0 < config["rho"] <= 1):
        raise ValueError("rho 必须满足 0 < rho <= 1。")

    if not isinstance(config["eta"], (int, float)):
        raise ValueError("eta 必须是数值类型。")
    if config["eta"] <= 0:
        raise ValueError("eta 必须是正数。")

    if not isinstance(config["epsilon"], (int, float)):
        raise ValueError("epsilon 必须是数值类型。")
    if config["epsilon"] <= 0:
        raise ValueError("epsilon 必须是正数。")

    return config