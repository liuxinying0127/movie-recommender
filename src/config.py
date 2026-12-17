# -*- coding: utf-8 -*-
"""路径与实验参数。

config 只在被调用时才创建目录：import 这个模块不应该有副作用，
否则别人只想 `from config import RANDOM_STATE` 也会在硬盘上建目录。
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw" / "ml-latest-small"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FIGURES_DIR = BASE_DIR / "docs" / "figs"

RANDOM_STATE = 42
TEST_RATIO = 0.2
# 物品协同过滤只保留评分数不少于该阈值的活跃物品，降低相似度矩阵规模
MIN_ITEM_RATINGS = 20


def ensure_dirs(*paths):
    """显式建目录。不放在模块顶层，避免 import 时产生副作用。"""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)
