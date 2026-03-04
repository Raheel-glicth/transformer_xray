from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA

from app.core.model import TinyTransformerXRay, TransformerConfig, probs_entropy, tensor_to_list
from app.core.tokenizer import SimpleTokenizer


class TransformerXRayService:
    def __init__(self) -> None:
        self.tokenizer = SimpleTokenizer()
        cfg = TransformerConfig(vocab_size=self.tokenizer.vocab_size)
        self.model = TinyTransformerXRay(cfg)
        self.model.eval()

    def _encode(self, text: str) -> dict[str, Any]:
        tokenized = self.tokenizer.encode(text)
        token_tensor = torch.tensor([tokenized.token_ids], dtype=torch.long)
        return {"tokenized": tokenized, "token_tensor": token_tensor}

    def _next_token_distribution(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> dict[str, Any]:
        temperature = max(0.05, float(temperature))
        next_token_logits = logits[0, -1] / temperature

        probs = torch.softmax(next_token_logits, dim=-1)

        if top_k > 0:
            top_k = min(top_k, probs.numel())
            values, indices = torch.topk(probs, top_k)
            mask = torch.zeros_like(probs)
            mask[indices] = values
            probs = mask / mask.sum()

        if top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=0)
            keep = cumsum <= top_p
            keep[0] = True
            filtered = torch.zeros_like(probs)
            filtered[sorted_indices[keep]] = probs[sorted_indices[keep]]
            probs = filtered / filtered.sum()

        entropy = probs_entropy(probs.unsqueeze(0)).item()
        top_values, top_indices = torch.topk(probs, k=min(10, probs.numel()))

        return {
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "entropy": round(float(entropy), 6),
            "top_distribution": [
                {
                    "token_id": int(idx.item()),
                    "token": self.tokenizer.decode_ids([int(idx.item())])[0],
                    "prob": round(float(val.item()), 6),
                }
                for idx, val in zip(top_indices, top_values)
            ],
        }

    def forward(
        self,
        text: str,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        head_masks: list[list[float]] | None = None,
    ) -> dict[str, Any]:
        encoded = self._encode(text)
        tokenized = encoded["tokenized"]

        with torch.no_grad():
            cache = self.model.forward_with_cache(encoded["token_tensor"], head_masks=head_masks)

        emb = cache["token_embedding"][0].cpu().numpy()
        pca = PCA(n_components=2)
        pca_points = pca.fit_transform(emb)

        sampling = self._next_token_distribution(cache["logits"], temperature=temperature, top_k=top_k, top_p=top_p)

        return {
            "input_text": text,
            "tokens": tokenized.tokens,
            "token_ids": tokenized.token_ids,
            "embeddings": tensor_to_list(cache["token_embedding"][0]),
            "positional_encoding": tensor_to_list(cache["positional_embedding"][0]),
            "embedding_plus_position": tensor_to_list(cache["embedding_plus_positional"][0]),
            "embedding_pca": [
                {"token": tok, "x": round(float(pt[0]), 5), "y": round(float(pt[1]), 5)}
                for tok, pt in zip(tokenized.tokens, pca_points)
            ],
            "sampling": sampling,
            "next_token_prediction": sampling["top_distribution"][0] if sampling["top_distribution"] else None,
        }

    def attention(self, text: str, head_masks: list[list[float]] | None = None) -> dict[str, Any]:
        encoded = self._encode(text)
        tokenized = encoded["tokenized"]

        with torch.no_grad():
            cache = self.model.forward_with_cache(encoded["token_tensor"], head_masks=head_masks)

        layers_payload = []
        for layer_idx, layer in enumerate(cache["layers"]):
            attn = layer["attn"]
            probs = attn["attention_probs"][0]
            head_ent = probs_entropy(probs)
            head_focus = torch.argmax(probs, dim=-1)

            layers_payload.append(
                {
                    "layer": layer_idx,
                    "q": tensor_to_list(attn["q"][0]),
                    "k": tensor_to_list(attn["k"][0]),
                    "v": tensor_to_list(attn["v"][0]),
                    "scores": tensor_to_list(attn["scores"][0]),
                    "scaled_scores": tensor_to_list(attn["scaled_scores"][0]),
                    "softmax": tensor_to_list(probs),
                    "weighted_sum": tensor_to_list(attn["context"][0]),
                    "head_entropy": [round(float(v.item()), 6) for v in head_ent],
                    "head_focus_token_indices": tensor_to_list(head_focus, decimals=0),
                    "induction_like_heads": [
                        int(i)
                        for i, v in enumerate(head_ent)
                        if float(v.item()) < 1.7
                    ],
                }
            )

        return {
            "tokens": tokenized.tokens,
            "token_ids": tokenized.token_ids,
            "layers": layers_payload,
        }

    def activations(self, text: str, head_masks: list[list[float]] | None = None) -> dict[str, Any]:
        encoded = self._encode(text)
        tokenized = encoded["tokenized"]

        with torch.no_grad():
            cache = self.model.forward_with_cache(encoded["token_tensor"], head_masks=head_masks)

        layer_data = []
        for i, layer in enumerate(cache["layers"]):
            layer_data.append(
                {
                    "layer": i,
                    "residual_after_attn": tensor_to_list(layer["residual_after_attn"][0]),
                    "ffn_linear1": tensor_to_list(layer["ffn_pre_activation"][0]),
                    "ffn_activation": tensor_to_list(layer["ffn_activation"][0]),
                    "ffn_linear2": tensor_to_list(layer["ffn_output"][0]),
                    "residual_after_ffn": tensor_to_list(layer["residual_after_ffn"][0]),
                }
            )

        return {
            "tokens": tokenized.tokens,
            "residual_stream": [tensor_to_list(r[0]) for r in cache["residual_stream"]],
            "layers": layer_data,
        }

    def logits(self, text: str) -> dict[str, Any]:
        encoded = self._encode(text)
        tokenized = encoded["tokenized"]

        with torch.no_grad():
            cache = self.model.forward_with_cache(encoded["token_tensor"])

        layer_predictions = []
        for i, logits in enumerate(cache["logit_lens"]):
            last = logits[0, -1]
            probs = torch.softmax(last, dim=-1)
            pred_id = int(torch.argmax(probs).item())
            pred_tok = self.tokenizer.decode_ids([pred_id])[0]
            layer_predictions.append(
                {
                    "layer": i,
                    "predicted_token_id": pred_id,
                    "predicted_token": pred_tok,
                    "confidence": round(float(probs[pred_id].item()), 6),
                }
            )

        final_dist = self._next_token_distribution(cache["logits"])
        return {
            "tokens": tokenized.tokens,
            "layerwise_predictions": layer_predictions,
            "final_distribution": final_dist,
        }

    def compare_models(self, text: str) -> dict[str, Any]:
        tiny = self.attention(text)
        comparison: dict[str, Any] = {
            "tiny_transformer": tiny,
            "gpt2": None,
            "note": "GPT-2 comparison unavailable unless transformers is installed and model download succeeds.",
        }

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained("distilgpt2")
            gpt2 = AutoModelForCausalLM.from_pretrained("distilgpt2", output_attentions=True)
            gpt2.eval()

            ids = tok.encode(text, return_tensors="pt")
            with torch.no_grad():
                out = gpt2(ids)

            gpt2_layers = []
            for i, attn in enumerate(out.attentions):
                # Shape: (batch, heads, seq, seq)
                head_ent = probs_entropy(attn[0])
                gpt2_layers.append(
                    {
                        "layer": i,
                        "attention": tensor_to_list(attn[0]),
                        "head_entropy": [round(float(v.item()), 6) for v in head_ent],
                    }
                )

            comparison["gpt2"] = {
                "tokens": tok.convert_ids_to_tokens(ids[0].tolist()),
                "layers": gpt2_layers,
            }
            comparison["note"] = "Tiny transformer and distilgpt2 attention are both available."
        except Exception as exc:
            comparison["error"] = str(exc)

        return comparison


service = TransformerXRayService()
