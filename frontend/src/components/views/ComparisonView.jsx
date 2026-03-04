import Panel from "../shared/Panel";

export default function ComparisonView({ compare }) {
  if (!compare) return null;

  return (
    <Panel
      title="11. Model Comparison Mode"
      tooltip="Compares tiny custom transformer behavior with distilgpt2 attention (if available)."
    >
      <p><strong>Status:</strong> {compare.note}</p>
      {compare.error && <p className="error">GPT-2 load error: {compare.error}</p>}

      <div className="split-2">
        <div>
          <p className="mini-title">Tiny Transformer</p>
          <p>Layers: {compare.tiny_transformer.layers.length}</p>
          <p>Heads/layer: {compare.tiny_transformer.layers[0]?.head_entropy?.length || 0}</p>
        </div>
        <div>
          <p className="mini-title">distilgpt2</p>
          <p>Available: {compare.gpt2 ? "Yes" : "No"}</p>
          <p>Layers: {compare.gpt2?.layers?.length || 0}</p>
        </div>
      </div>
    </Panel>
  );
}
