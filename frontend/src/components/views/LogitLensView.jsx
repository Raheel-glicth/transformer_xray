import Panel from "../shared/Panel";

export default function LogitLensView({ logits }) {
  if (!logits) return null;

  return (
    <Panel
      title="8. Logit Lens"
      tooltip="Projects intermediate residual states to vocabulary space to inspect emergent predictions per layer."
    >
      <div className="timeline">
        {logits.layerwise_predictions.map((p) => (
          <div className="time-card" key={p.layer}>
            <strong>Layer {p.layer}</strong>
            <p>Token: <code>{p.predicted_token}</code></p>
            <p>Confidence: {(p.confidence * 100).toFixed(2)}%</p>
          </div>
        ))}
      </div>
    </Panel>
  );
}
