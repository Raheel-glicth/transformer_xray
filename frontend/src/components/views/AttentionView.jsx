import Heatmap from "../shared/Heatmap";
import Panel from "../shared/Panel";

function QKArrows({ layer }) {
  if (!layer) return null;
  const qVal = layer.q[0][0][0];
  const kVal = layer.k[0][0][0];
  return (
    <svg viewBox="0 0 300 140" className="vector-svg">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="10" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#0a9396" />
        </marker>
      </defs>
      <line x1="30" y1="100" x2={30 + 120 * Math.max(-1, Math.min(1, qVal))} y2="45" stroke="#ee9b00" strokeWidth="3" markerEnd="url(#arrow)" />
      <line x1="30" y1="100" x2={30 + 120 * Math.max(-1, Math.min(1, kVal))} y2="120" stroke="#0a9396" strokeWidth="3" markerEnd="url(#arrow)" />
      <text x="12" y="20">Q/K Geometry Sketch</text>
    </svg>
  );
}

export default function AttentionView({ attention, activeLayer }) {
  if (!attention) return null;
  const layer = attention.layers[activeLayer];

  return (
    <Panel
      title="4. Attention Visualization"
      tooltip="softmax((Q K^T)/sqrt(d_k)) computes attention weights, then weights V."
    >
      <div className="split-2">
        <Heatmap matrix={layer.scores[0]} title="Raw QK Dot Products (head 0)" />
        <Heatmap matrix={layer.scaled_scores[0]} title="Scaled by sqrt(d_k) (head 0)" />
      </div>
      <div className="split-2">
        <Heatmap matrix={layer.softmax[0]} title="Softmax Attention Weights (head 0)" />
        <QKArrows layer={layer} />
      </div>
    </Panel>
  );
}
