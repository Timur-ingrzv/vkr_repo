from __future__ import annotations

import logging

import numpy as np
import polars as pl
import torch
from torch.nn.functional import pad

from .base_model import BaseHelper


class SANSA(BaseHelper):
    """Binary SASRec contexts scored with the diagonal-corrected SANSA product."""

    requires_training = True

    def __init__(
        self, user_key: str = "uid", item_key: str = "item_id", weight: float = 1.0,
        context_length: int = 20, l2: float = 20.0, weight_matrix_density: float = 0.0001,
        factorization_shift_step: float = 0.001, factorization_shift_multiplier: float = 2.0,
        scans: int = 1, finetune_steps: int = 5,
    ) -> None:
        super().__init__(weight=weight, log1p=False, normalization="none")
        if context_length < 1:
            raise ValueError("SANSA context_length must be positive")
        self.user_key, self.item_key = user_key, item_key
        self.context_length = context_length
        self.l2 = l2
        self.density = weight_matrix_density
        self.factorizer = dict(factorization_shift_step=factorization_shift_step,
                               factorization_shift_multiplier=factorization_shift_multiplier)
        self.inverter = dict(scans=scans, finetune_steps=finetune_steps)
        for name in ("row_ptr", "col_idx", "values"):
            self.register_buffer(name, None, persistent=False)

    def _model(self):
        try:
            import sansa
        except ImportError as exc:
            raise ImportError("SANSA requires the optional packages in requirements-sansa.txt") from exc
        return sansa.SANSA(sansa.SANSAConfig(
            l2=self.l2, weight_matrix_density=self.density,
            gramian_factorizer_config=sansa.ICFGramianFactorizerConfig(**self.factorizer),
            lower_triangle_inverter_config=sansa.UMRUnitLowerTriangleInverterConfig(**self.inverter),
        ))

    def fit(self, interactions: pl.DataFrame, num_items: int,
            reference_times: pl.DataFrame | None = None) -> SANSA:
        from scipy import sparse

        model = self._model()
        pairs = interactions.select(self.user_key, self.item_key).filter(pl.col(self.item_key) != 0).unique()
        if not pairs.height:
            raise ValueError("No active items in SANSA training window")
        active, cols = np.unique(pairs[self.item_key].to_numpy(), return_inverse=True)
        rows = pairs[self.user_key].rank("dense").to_numpy() - 1
        matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)))
        del pairs, rows, cols
        try:
            model.fit(matrix)
            del matrix
            left, right = model.weights
            product = left @ right
            del model, left, right
            product.setdiag(product.diagonal() + 1)
            product.eliminate_zeros()
            self._store(product, active, num_items)
        except MemoryError as exc:
            raise MemoryError("Insufficient RAM for SANSA factorization or full sparse product. "
                              "Reduce sansa.weight_matrix_density.") from exc
        return self

    def _store(self, product, active: np.ndarray, num_items: int) -> None:
        """Map sorted active IDs to catalog IDs without creating a catalog-sized square matrix."""
        product.sum_duplicates()
        product.sort_indices()
        self.num_items = num_items
        counts = np.zeros(num_items, dtype=np.int64)
        counts[active] = np.diff(product.indptr)
        self.search_steps = int(counts.max()).bit_length()
        self.row_ptr = torch.from_numpy(np.cumsum(np.r_[0, counts]))
        self.col_idx = torch.from_numpy(np.asarray(active, dtype=np.int32)[product.indices])
        self.values = torch.from_numpy(product.data.astype(np.float32, copy=False))
        size = sum(t.numel() * t.element_size() for t in self.buffers())
        logging.info("SANSA product: %d nonzeros, %.2f GiB CSR", product.nnz, size / 2**30)
        if torch.cuda.is_available() and size > torch.cuda.mem_get_info()[0]:
            raise MemoryError(f"SANSA CSR needs {size / 2**30:.2f} GiB, exceeding available GPU memory. "
                              "Reduce sansa.weight_matrix_density.")

    def _lookup(self, rows, cols):
        """Batched binary search within sorted CSR rows. No global int64 key table."""
        if not self.search_steps:
            return self.values.new_zeros(torch.broadcast_shapes(rows.shape, cols.shape))
        lo = self.row_ptr[rows]
        end = self.row_ptr[rows + 1]
        hi = end
        for _ in range(self.search_steps):
            mid = (lo + hi) // 2
            smaller = self.col_idx[mid.clamp_max(self.values.numel() - 1)] < cols
            lo = torch.where(smaller & (lo < hi), mid + 1, lo)
            hi = torch.where(smaller, hi, mid)
        idx = lo.clamp_max(self.values.numel() - 1)
        return torch.where((lo < end) & (self.col_idx[idx] == cols), self.values[idx], 0.)

    def _windows(self, inputs):
        k = self.context_length
        windows = pad(inputs, (k - 1, 0)).unfold(1, k, 1)
        ordered = windows.sort(dim=-1).values
        return ordered.masked_fill(ordered == pad(ordered[..., :-1], (1, 0)), 0)

    def _sliding(self, inputs, candidates):
        # Add on first occurrence and subtract only on expiry of the last copy.
        k = self.context_length
        windows = pad(inputs, (k, 0)).unfold(1, k + 1, 1)
        entering = (windows[..., :-1] != inputs.unsqueeze(-1)).all(-1)
        leaving = (windows[..., 1:] != windows[..., :1]).all(-1)
        if candidates.ndim == 1:
            unique, inverse = torch.unique(inputs, return_inverse=True)
            scores = self._lookup(unique[:, None], candidates)[inverse]
        else:
            scores = self._lookup(inputs[..., None], candidates)
        delta = scores * entering.unsqueeze(-1)
        if k < inputs.size(1):
            delta[:, k:] -= scores[:, :-k] * leaving[:, k:, None]
        return delta.cumsum(1)

    def _contexts(self, batch):
        if "labels" in batch and batch["labels"].ndim == 2:
            return self._windows(batch["inputs"].long())
        histories = [torch.as_tensor(h[-self.context_length:], dtype=torch.long) for h in batch["history"]]
        inputs = torch.nn.utils.rnn.pad_sequence(histories, batch_first=True, padding_side="left")
        if not inputs.size(1):
            return self.row_ptr.new_zeros((len(histories), 1))
        return self._windows(inputs.to(self.row_ptr.device))[:, -1]

    def get_scores(self, batch: dict, items_idx_col: str) -> torch.Tensor:
        items = batch[items_idx_col]
        if items is not None and "labels" in batch and batch["labels"].ndim == 2:
            if items.ndim == 1 or (items.ndim == 3 and items.size(1) == 1):
                return self._sliding(batch["inputs"].long(), items)
        contexts = self._contexts(batch)
        if items is not None:
            return self._lookup(contexts.unsqueeze(-1), items.unsqueeze(-2)).sum(-2)
        scores = self.values.new_zeros((*contexts.shape[:-1], self.num_items))
        self._scatter(scores, contexts, 1.)
        return scores

    def add_full_scores(self, logits: torch.Tensor, batch: dict) -> None:
        self._scatter(logits, self._contexts(batch), self.weight)

    def _scatter(self, logits, contexts, weight):
        # Only expand outgoing edges of visible tracks. Multiple tracks may vote for one candidate.
        width = contexts.size(-1)
        flat = logits.view(-1, self.num_items)
        for offset, block in enumerate(contexts.reshape(-1, width).split(128)):
            sources = block.flatten()
            starts = self.row_ptr[sources]
            lengths = self.row_ptr[sources + 1] - starts
            rows = torch.arange(len(sources), device=sources.device).repeat_interleave(lengths)
            edges = (starts + lengths - lengths.cumsum(0))[rows] + torch.arange(len(rows), device=rows.device)
            flat.index_put_((rows // width + offset * 128, self.col_idx[edges].long()),
                            (self.values[edges] * weight).to(logits.dtype), accumulate=True)
