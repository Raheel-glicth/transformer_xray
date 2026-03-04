import Panel from "../shared/Panel";

export default function PlaybackControls({ step, setStep, maxStep, autoplay, setAutoplay }) {
  return (
    <Panel
      title="Playback"
      tooltip="Step through the transformer pipeline manually or run autoplay mode."
      className="sticky-panel"
    >
      <div className="controls-grid">
        <label>
          Step
          <input type="range" min="1" max={maxStep} value={step} onChange={(e) => setStep(Number(e.target.value))} />
          <span>{step}/{maxStep}</span>
        </label>
        <button onClick={() => setAutoplay((v) => !v)}>{autoplay ? "Stop Autoplay" : "Start Autoplay"}</button>
      </div>
    </Panel>
  );
}
