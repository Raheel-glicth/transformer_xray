import Panel from "../shared/Panel";

export default function HeadAnalyzerView({ attention, activeLayer }) {
  if (!attention) return null;
  const layer = attention.layers[activeLayer];

  return (
    <Panel
      title="10. Head Behavior Analyzer"
      tooltip="Low attention entropy can indicate focused or induction-like head behavior."
    >
      <div className="split-2">
        <div>
          <p className="mini-title">Attention Entropy by Head</p>
          {layer.head_entropy.map((v, i) => (
            <p key={i}>Head {i}: {v.toFixed(4)}</p>
          ))}
        </div>
        <div>
          <p className="mini-title">Induction-Like Candidates</p>
          <p>{layer.induction_like_heads.length ? layer.induction_like_heads.join(", ") : "None"}</p>
          <p className="mini-title">Dominant Focus Token Index (per query token)</p>
          <pre>{JSON.stringify(layer.head_focus_token_indices, null, 2)}</pre>
        </div>
      </div>
    </Panel>
  );
}
