# Architecture

## Backend Flow
1. Text -> `SimpleTokenizer`
2. Token IDs -> embedding + positional embedding
3. Through each transformer layer:
   - LayerNorm -> Self Attention -> Residual add
   - LayerNorm -> FFN -> Residual add
4. Final LayerNorm + LM head -> logits
5. Cache all intermediate tensors and return via API

## Frontend Flow
1. User enters text and sampling controls
2. Frontend calls backend endpoints in parallel
3. Each visualization component renders one concept area
4. Step slider/autoplay reveals panels in educational order

## Interpretability Caches
- Q/K/V by head
- Raw and scaled attention scores
- Softmax attention maps
- Head entropies
- Residual stream snapshots
- FFN activations
- Layer-wise logit lens predictions
- Sampling probability and entropy
