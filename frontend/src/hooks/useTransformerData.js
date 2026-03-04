import { useCallback, useState } from "react";
import {
  postActivations,
  postAttention,
  postCompare,
  postForward,
  postLogits,
} from "../api/client";

const defaultMask = [
  [1, 1, 1, 1],
  [1, 1, 1, 1],
];

export function useTransformerData() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState({
    forward: null,
    attention: null,
    activations: null,
    logits: null,
    compare: null,
  });

  const runAll = useCallback(async (text, sampling, headMasks = defaultMask) => {
    setLoading(true);
    setError("");
    try {
      const payload = {
        text,
        temperature: sampling.temperature,
        top_k: sampling.topK,
        top_p: sampling.topP,
        head_masks: headMasks,
      };

      const [forward, attention, activations, logits] = await Promise.all([
        postForward(payload),
        postAttention({ text, head_masks: headMasks }),
        postActivations({ text, head_masks: headMasks }),
        postLogits({ text }),
      ]);

      // Render core visualizations first; comparison is optional and can be slower.
      setData({ forward, attention, activations, logits, compare: null });

      postCompare({ text })
        .then((compare) => {
          setData((prev) => ({ ...prev, compare }));
        })
        .catch(() => {
          setData((prev) => ({
            ...prev,
            compare: {
              tiny_transformer: prev.attention,
              gpt2: null,
              note: "Comparison unavailable right now.",
            },
          }));
        });
    } catch (e) {
      setError(e?.response?.data?.detail || e.message || "Failed to fetch model state.");
    } finally {
      setLoading(false);
    }
  }, []);

  return { data, loading, error, runAll };
}
