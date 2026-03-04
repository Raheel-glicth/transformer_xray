import Panel from "../shared/Panel";
import BarChart from "../shared/BarChart";

export default function SamplingView({ forward, sampling, setSampling, onRerun }) {
  if (!forward) return null;

  return (
    <Panel
      title="9. Sampling Simulator"
      tooltip="Adjust temperature, top-k, and top-p to reshape the next-token probability distribution."
    >
      <div className="controls-grid">
        <label>
          Temperature
          <input
            type="range"
            min="0.1"
            max="2"
            step="0.05"
            value={sampling.temperature}
            onChange={(e) => setSampling((s) => ({ ...s, temperature: Number(e.target.value) }))}
          />
          <span>{sampling.temperature.toFixed(2)}</span>
        </label>
        <label>
          Top-k
          <input
            type="number"
            min="0"
            max="20"
            value={sampling.topK}
            onChange={(e) => setSampling((s) => ({ ...s, topK: Number(e.target.value) }))}
          />
        </label>
        <label>
          Top-p
          <input
            type="range"
            min="0.1"
            max="1"
            step="0.05"
            value={sampling.topP}
            onChange={(e) => setSampling((s) => ({ ...s, topP: Number(e.target.value) }))}
          />
          <span>{sampling.topP.toFixed(2)}</span>
        </label>
        <button onClick={onRerun}>Recompute Sampling</button>
      </div>
      <p><strong>Entropy:</strong> {forward.sampling.entropy.toFixed(4)}</p>
      <BarChart items={forward.sampling.top_distribution} />
    </Panel>
  );
}
