import Panel from "../shared/Panel";
import Heatmap from "../shared/Heatmap";

export default function MultiHeadView({ attention, activeLayer, headEnabled, onToggle }) {
  if (!attention) return null;
  const layer = attention.layers[activeLayer];

  return (
    <Panel
      title="5. Multi-Head Attention"
      tooltip="Toggle heads on/off to inspect how each head contributes to output."
    >
      <div className="toggle-row">
        {headEnabled.map((on, h) => (
          <button key={h} className={`head-btn ${on ? "on" : "off"}`} onClick={() => onToggle(h)}>
            Head {h} {on ? "ON" : "OFF"}
          </button>
        ))}
      </div>
      <div className="split-2">
        {layer.softmax.map((m, h) => (
          <Heatmap key={h} matrix={m} title={`Head ${h} Attention`} />
        ))}
      </div>
    </Panel>
  );
}
