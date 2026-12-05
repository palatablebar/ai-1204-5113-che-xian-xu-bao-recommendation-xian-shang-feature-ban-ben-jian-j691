"""M3 跨版本核保特征分箱对齐、防穿越仅历史折编码与 Welford 标准化子包。"""

from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
    WelfordFeatureStats,
)
from insure_rec_features.binning_compat_bridge.service import BinningCompatBridgeService

__all__ = [
    "AlignedFeatureFrame",
    "BinningArtifact",
    "BinningCompatBridgeService",
    "WelfordFeatureStats",
]
