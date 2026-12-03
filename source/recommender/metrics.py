# ==============================================================================
# IMPLEMENTATION OF RANKING METRICS FOR EVALUATION DURING TRAINING
# ==============================================================================
import logging
from abc import ABC, abstractmethod
from typing import Optional, Sequence

import torch
from torchmetrics import Metric, MetricCollection


def _compute_hits(recommendations: torch.Tensor, ground_truth: torch.Tensor) -> torch.Tensor:
    """Compute binary hits matrix.

    Args:
        recommendations (torch.Tensor): recommended items sorted by score in descending order,
            tensor of shape (B, N), where B - batch size, N - number of recommended items.
        ground_truth (torch.Tensor): relevant items for each user in batch, tensor of shape (B,).

    Returns:
        torch.Tensor: binary hits matrix, tensor of shape (B, N).
    """
    return recommendations.eq(ground_truth[..., None]).float()


class RankingMetric(Metric, ABC):
    """Base class for computing ranking metrics."""

    def __init__(self, top_k: int | Sequence[int]) -> None:
        super().__init__()

        top_k = tuple(top_k) if isinstance(top_k, Sequence) else (top_k,)
        max_k = max(top_k)

        if not all(k > 0 for k in top_k):
            raise ValueError("All K values must be greater than 0.")

        self.top_k = top_k
        self.max_k = max_k

        self.register_buffer("k_idx", torch.tensor(top_k, dtype=torch.long) - 1)

        self.add_state("total", torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("values", torch.zeros(len(top_k)), dist_reduce_fx="sum")

    def update(
        self,
        recommendations: Optional[torch.Tensor] = None,
        ground_truth: Optional[torch.Tensor] = None,
        hits: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Args:
            recommendations (Optional[torch.Tensor], optional): recommended items sorted by score in descending order,
                tensor of shape (B, N), where B - batch size, N - number of recommended items.
                Defaults to None.
            ground_truth (Optional[torch.Tensor], optional): relevant items for each user in batch, tensor of shape (B,).
                Defaults to None.
            hits (Optional[torch.Tensor], optional): precomputed binary hits matrix, tensor of shape (B, N).
                If provided `recommendations` and `ground_truth` should be `None`.
                Defaults to None.
        """
        if hits is None:
            if (recommendations is None) or (ground_truth is None):
                raise ValueError("You must specify both `recommendations` and `ground_truth` when `hits` is omitted.")
            else:
                hits = _compute_hits(recommendations, ground_truth)
        else:
            if (recommendations is not None) or (ground_truth is not None):
                logging.warning(
                    "Any specified `recommendations` and/or `ground_truth` will be "
                    "overridden because `hits` is provided."
                )

        self.total += hits.shape[0]
        self.values += self._compute(hits)[:, self.k_idx].sum(dim=0)

    def compute(self) -> dict[str, torch.Tensor]:
        return {f"{self.name}@{k}": value for k, value in zip(self.top_k, self.values / self.total)}

    @abstractmethod
    def _compute(self, hits: torch.Tensor) -> torch.Tensor: ...

    @property
    @abstractmethod
    def name(self) -> str: ...


class HitRate(RankingMetric):
    """Implementation of HitRate."""

    def _compute(self, hits: torch.Tensor) -> torch.Tensor:
        return torch.cummax(hits, dim=1).values

    @property
    def name(self) -> str:
        return "HitRate"


class MRR(RankingMetric):
    """Implementation of Mean Reciprocal Rank (MRR)."""

    def __init__(self, top_k: int | Sequence[int]) -> None:
        super().__init__(top_k)

        self.register_buffer("reciprocal_ranks", 1 / (torch.arange(self.max_k) + 1))

    def _compute(self, hits: torch.Tensor) -> torch.Tensor:
        return torch.cummax(hits * self.reciprocal_ranks, dim=1).values

    @property
    def name(self) -> str:
        return "MRR"


class NDCG(RankingMetric):
    """Implementation of Normalized Discounted Cumulative Gain (NDCG).

    Note:
        Formally computes DCG, but result is equivalent to NDCG since ground truth contains only one relevant item.
    """

    def __init__(self, top_k: int | Sequence[int]) -> None:
        super().__init__(top_k)

        self.register_buffer("discount_factors", 1 / torch.log2(torch.arange(self.max_k) + 2))

    def _compute(self, hits: torch.Tensor) -> torch.Tensor:
        return torch.cumsum(hits * self.discount_factors, dim=1)

    @property
    def name(self) -> str:
        return "NDCG"


class TorchEvaluator(MetricCollection):
    """Collection of HitRate, MRR and NDCG ranking metrics optimized for shared computation."""

    def __init__(self, top_k: int | Sequence[int], prefix: Optional[str] = None) -> None:
        """
        Args:
            top_k (int | Sequence[int]): K values for metrics calculation.
            prefix (Optional[str], optional): prefix for metric names. Defaults to None.
        """
        metrics = tuple(metric_cls(top_k) for metric_cls in (HitRate, MRR, NDCG))

        super().__init__(metrics, prefix=prefix)

    def update(self, recommendations: torch.Tensor, ground_truth: torch.Tensor) -> None:
        """
        Args:
            recommendations (torch.Tensor): recommended items sorted by score in descending order,
                tensor of shape (B, N), where B - batch size, N - number of recommended items.
            ground_truth (torch.Tensor): relevant items for each user in batch, tensor of shape (B,).
        """
        hits = _compute_hits(recommendations, ground_truth)

        for metric in self.values():
            metric.update(hits=hits)
