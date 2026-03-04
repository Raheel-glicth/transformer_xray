import { useEffect, useMemo, useState } from "react";
import { useTransformerData } from "./hooks/useTransformerData";
import TokenizationView from "./components/views/TokenizationView";
import EmbeddingView from "./components/views/EmbeddingView";
import PositionalEncodingView from "./components/views/PositionalEncodingView";
import AttentionView from "./components/views/AttentionView";
import MultiHeadView from "./components/views/MultiHeadView";
import ResidualView from "./components/views/ResidualView";
import FFNView from "./components/views/FFNView";
import LogitLensView from "./components/views/LogitLensView";
import SamplingView from "./components/views/SamplingView";
import HeadAnalyzerView from "./components/views/HeadAnalyzerView";
import ComparisonView from "./components/views/ComparisonView";
import PlaybackControls from "./components/views/PlaybackControls";

const TOTAL_STEPS = 11;

export default function App() {
  const [text, setText] = useState("Hello transformer world, attention learns patterns.");
  const [sampling, setSampling] = useState({ temperature: 1.0, topK: 0, topP: 1.0 });
  const [step, setStep] = useState(11);
  const [autoplay, setAutoplay] = useState(false);
  const [activeLayer, setActiveLayer] = useState(0);
  const [headEnabled, setHeadEnabled] = useState([true, true, true, true]);

  const { data, loading, error, runAll } = useTransformerData();

  const headMasks = useMemo(() => {
    const mask = headEnabled.map((v) => (v ? 1 : 0));
    return [mask, mask];
  }, [headEnabled]);

  useEffect(() => {
    runAll(text, sampling, headMasks);
  }, []); // Initial load only.

  useEffect(() => {
    if (!autoplay) return;
    const id = setInterval(() => {
      setStep((s) => (s >= TOTAL_STEPS ? 1 : s + 1));
    }, 1400);
    return () => clearInterval(id);
  }, [autoplay]);

  const handleRun = () => runAll(text, sampling, headMasks);

  const toggleHead = (idx) => {
    const next = headEnabled.map((v, i) => (i === idx ? !v : v));
    setHeadEnabled(next);
    const mask = next.map((v) => (v ? 1 : 0));
    runAll(text, sampling, [mask, mask]);
  };

  return (
    <main className="app">
      <header className="hero">
        <h1>Transformer X-Ray</h1>
        <p>Interactive interpretability lab for every core transformer operation.</p>
      </header>

      <section className="panel input-panel">
        <div className="panel-head">
          <h3>Input and Controls</h3>
        </div>
        <div className="controls-grid">
          <textarea value={text} onChange={(e) => setText(e.target.value)} rows={3} />
          <button onClick={handleRun} disabled={loading}>{loading ? "Running..." : "Run Forward Pass"}</button>
          <label>
            Layer
            <select value={activeLayer} onChange={(e) => setActiveLayer(Number(e.target.value))}>
              <option value={0}>Layer 0</option>
              <option value={1}>Layer 1</option>
            </select>
          </label>
        </div>
        {error && <p className="error">{error}</p>}
      </section>

      <PlaybackControls step={step} setStep={setStep} maxStep={TOTAL_STEPS} autoplay={autoplay} setAutoplay={setAutoplay} />

      {step >= 1 && <TokenizationView forward={data.forward} />}
      {step >= 2 && <EmbeddingView forward={data.forward} />}
      {step >= 3 && <PositionalEncodingView forward={data.forward} />}
      {step >= 4 && <AttentionView attention={data.attention} activeLayer={activeLayer} />}
      {step >= 5 && (
        <MultiHeadView
          attention={data.attention}
          activeLayer={activeLayer}
          headEnabled={headEnabled}
          onToggle={toggleHead}
        />
      )}
      {step >= 6 && <ResidualView activations={data.activations} />}
      {step >= 7 && <FFNView activations={data.activations} activeLayer={activeLayer} />}
      {step >= 8 && <LogitLensView logits={data.logits} />}
      {step >= 9 && (
        <SamplingView
          forward={data.forward}
          sampling={sampling}
          setSampling={setSampling}
          onRerun={handleRun}
        />
      )}
      {step >= 10 && <HeadAnalyzerView attention={data.attention} activeLayer={activeLayer} />}
      {step >= 11 && <ComparisonView compare={data.compare} />}
    </main>
  );
}
