import { useMemo } from "react";
import Panel from "../shared/Panel";

export default function PositionalEncodingView({ forward }) {
  const waves = useMemo(() => {
    if (!forward) return [];
    return forward.positional_encoding.map((vec, idx) => ({ idx, sin: vec[0], cos: vec[1] }));
  }, [forward]);

  if (!forward) return null;

  return (
    <Panel
      title="3. Positional Encoding"
      tooltip="Model adds positional signal to token embeddings: x = token_embedding + position_embedding."
    >
      <div className="split-2">
        <div>
          <p className="mini-title">Position Wave Samples</p>
          {waves.map((w) => (
            <div className="wave-row" key={w.idx}>
              <span>Pos {w.idx}</span>
              <span>sin ~ {w.sin.toFixed(3)}</span>
              <span>cos ~ {w.cos.toFixed(3)}</span>
            </div>
          ))}
        </div>
        <div>
          <p className="mini-title">Embedding Delta (first token, first 8 dims)</p>
          <code>
            {forward.embedding_plus_position[0]
              .slice(0, 8)
              .map((v, i) => (v - forward.embeddings[0][i]).toFixed(3))
              .join(", ")}
          </code>
        </div>
      </div>
    </Panel>
  );
}
