"""Inference-only query chunking for the pinned upstream geometric transformer."""

from __future__ import annotations

import torch
from torch import nn


class ChunkedGeometricTransformer(nn.Module):
    """Reuse all pretrained layers, keys and neighbors without storing full N*N*C embeddings."""

    def __init__(self, base: nn.Module, chunk_size: int):
        super().__init__()
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if base.transformer.return_attention_scores:
            raise ValueError("Chunked inference does not retain full attention score matrices")
        self.base = base
        self.chunk_size = chunk_size

    def _embedding(self, indices: tuple[torch.Tensor, torch.Tensor], start: int, stop: int):
        geometry = self.base.embedding
        distances, angles = indices
        distances = geometry.proj_d(geometry.embedding(distances[:, start:stop].contiguous()))
        angles = geometry.proj_a(geometry.embedding(angles[:, start:stop].contiguous()))
        if geometry.reduction_a == "max":
            # Unlike max(...)[0], amax does not allocate unused int64 argmax indices.
            angles = angles.amax(dim=3)
        else:
            angles = angles.mean(dim=3)
        return distances + angles

    def _self_layer(self, layer, features, indices, masks):
        outputs = []
        for start in range(0, features.shape[1], self.chunk_size):
            stop = min(start + self.chunk_size, features.shape[1])
            embeddings = self._embedding(indices, start, stop)
            outputs.append(
                layer(features[:, start:stop], features, embeddings, memory_masks=masks)[0]
            )
        return torch.cat(outputs, dim=1)

    def _cross_layer(self, layer, queries, memory, masks):
        return torch.cat(
            [
                layer(
                    queries[:, start : start + self.chunk_size],
                    memory,
                    memory_masks=masks,
                )[0]
                for start in range(0, queries.shape[1], self.chunk_size)
            ],
            dim=1,
        )

    def forward(self, ref_points, src_points, ref_feats, src_feats, ref_masks=None, src_masks=None):
        if self.training or self.base.training or torch.is_grad_enabled():
            raise RuntimeError(
                "Chunked GeoTransformer requires eval() and inference_mode()/no_grad()"
            )
        ref_indices = self.base.embedding.get_embedding_indices(ref_points)
        src_indices = self.base.embedding.get_embedding_indices(src_points)
        ref_feats = self.base.in_proj(ref_feats)
        src_feats = self.base.in_proj(src_feats)
        transformer = self.base.transformer
        for block, layer in zip(transformer.blocks, transformer.layers, strict=True):
            if block == "self":
                ref_feats = self._self_layer(layer, ref_feats, ref_indices, ref_masks)
                src_feats = self._self_layer(layer, src_feats, src_indices, src_masks)
            elif block == "cross":
                new_ref = self._cross_layer(layer, ref_feats, src_feats, src_masks)
                # The KITTI model updates the reference BEFORE its source cross-attention.
                memory = ref_feats if transformer.parallel else new_ref
                src_feats = self._cross_layer(layer, src_feats, memory, ref_masks)
                ref_feats = new_ref
            else:
                raise ValueError(f"Unsupported upstream transformer block: {block}")
        return self.base.out_proj(ref_feats), self.base.out_proj(src_feats)
