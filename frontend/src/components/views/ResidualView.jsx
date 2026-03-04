import Panel from "../shared/Panel";

export default function ResidualView({ activations }) {
  if (!activations) return null;
  return (
    <Panel
      title="6. Residual Stream Monitor"
      tooltip="Residual stream carries cumulative information through layers: x <- x + sublayer(x)."
    >
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Step</th><th>Token 0 first 8 dims</th></tr>
          </thead>
          <tbody>
            {activations.residual_stream.map((r, i) => (
              <tr key={i}>
                <td>{i === 0 ? "Input Embedding+Pos" : `After Layer ${i}`}</td>
                <td>{r[0].slice(0, 8).map((v) => v.toFixed(3)).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}
