# API Reference

Base URL: `http://127.0.0.1:8000`

## POST /forward
Runs full forward pass and returns tokenization, embeddings, positional encoding, PCA, and sampling data.

Request:
```json
{
  "text": "Hello transformer world",
  "temperature": 1.0,
  "top_k": 0,
  "top_p": 1.0,
  "head_masks": [[1,1,1,1],[1,1,1,1]]
}
```

## POST /attention
Returns per-layer attention internals and per-head stats.

Request:
```json
{
  "text": "Hello transformer world",
  "head_masks": [[1,1,1,1],[1,1,1,1]]
}
```

## POST /activations
Returns residual stream + FFN internals.

## POST /logits
Returns layerwise logit lens predictions and final distribution.

## POST /compare
Returns tiny model attention and optional distilgpt2 comparison.

## GET /health
Health check.
