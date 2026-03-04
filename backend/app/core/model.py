from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 64
    max_seq_len: int = 64
    activation: str = "gelu"


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        return x.view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        q = self._split_heads(self.w_q(x))
        k = self._split_heads(self.w_k(x))
        v = self._split_heads(self.w_v(x))

        # Attention logits: Q K^T
        scores = torch.matmul(q, k.transpose(-1, -2))
        scale = self.d_head ** 0.5
        # Scaled dot-product attention: (Q K^T) / sqrt(d_k)
        scaled_scores = scores / scale
        attn = F.softmax(scaled_scores, dim=-1)

        if head_mask is not None:
            attn = attn * head_mask.view(1, -1, 1, 1)

        # Weighted sum: softmax(scores) V
        context = torch.matmul(attn, v)
        merged = self._merge_heads(context)
        output = self.w_o(merged)

        details: dict[str, Any] = {
            "q": q,
            "k": k,
            "v": v,
            "scores": scores,
            "scaled_scores": scaled_scores,
            "attention_probs": attn,
            "context": context,
            "merged_context": merged,
            "head_output": output,
        }
        return output, details


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, activation: str = "gelu") -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.activation_name = activation

    def activate(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation_name == "relu":
            return F.relu(x)
        return F.gelu(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        pre_act = self.linear1(x)
        act = self.activate(pre_act)
        out = self.linear2(act)
        return out, {"ffn_pre_activation": pre_act, "ffn_activation": act, "ffn_output": out}


class TransformerBlock(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = SelfAttention(cfg.d_model, cfg.n_heads)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff, cfg.activation)

    def forward(self, x: torch.Tensor, head_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
        normed = self.ln1(x)
        attn_out, attn_details = self.attn(normed, head_mask=head_mask)
        resid_1 = x + attn_out

        normed_2 = self.ln2(resid_1)
        ffn_out, ffn_details = self.ffn(normed_2)
        resid_2 = resid_1 + ffn_out

        details = {
            "ln1": normed,
            "attn": attn_details,
            "residual_after_attn": resid_1,
            "ln2": normed_2,
            **ffn_details,
            "residual_after_ffn": resid_2,
        }
        return resid_2, details


class TinyTransformerXRay(nn.Module):
    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.position_embedding = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_ln = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Tie output projection to input embeddings for interpretable logit lens behavior.
        self.lm_head.weight = self.token_embedding.weight

    def forward_with_cache(
        self,
        token_ids: torch.Tensor,
        head_masks: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        device = next(self.parameters()).device
        token_ids = token_ids.to(device)

        bsz, seq_len = token_ids.shape
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)

        tok_emb = self.token_embedding(token_ids)
        pos_emb = self.position_embedding(positions)
        x = tok_emb + pos_emb

        cache: dict[str, Any] = {
            "token_ids": token_ids,
            "token_embedding": tok_emb,
            "positional_embedding": pos_emb,
            "embedding_plus_positional": x,
            "layers": [],
            "residual_stream": [x],
            "logit_lens": [],
        }

        if head_masks is None:
            head_masks = [[1.0] * self.cfg.n_heads for _ in range(self.cfg.n_layers)]

        for layer_idx, layer in enumerate(self.layers):
            mask = torch.tensor(head_masks[layer_idx], device=device, dtype=x.dtype)
            x, layer_details = layer(x, head_mask=mask)
            cache["layers"].append(layer_details)
            cache["residual_stream"].append(x)

            # Logit lens: apply final LN + unembedding at each intermediate layer.
            interim_logits = self.lm_head(self.final_ln(x))
            cache["logit_lens"].append(interim_logits)

        final_hidden = self.final_ln(x)
        logits = self.lm_head(final_hidden)
        cache["final_hidden"] = final_hidden
        cache["logits"] = logits
        return cache


def tensor_to_list(x: torch.Tensor, decimals: int = 4) -> Any:
    rounded = torch.round(x.detach().cpu() * (10**decimals)) / (10**decimals)
    return rounded.tolist()


def probs_entropy(probs: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    return -(probs * torch.log(probs + eps)).sum(dim=-1)
