import Panel from "../shared/Panel";
import Heatmap from "../shared/Heatmap";

export default function FFNView({ activations, activeLayer }) {
  if (!activations) return null;
  const layer = activations.layers[activeLayer];

  return (
    <Panel
      title="7. Feed Forward Network"
      tooltip="FFN applies two linear transforms with activation: FFN(x)=W2*act(W1*x+b1)+b2."
    >
      <div className="split-2">
        <Heatmap matrix={layer.ffn_linear1} title="Linear 1 Output" />
        <Heatmap matrix={layer.ffn_activation} title="Activation (GELU/ReLU)" />
      </div>
      <Heatmap matrix={layer.ffn_linear2} title="Linear 2 Output" width={680} />
    </Panel>
  );
}
