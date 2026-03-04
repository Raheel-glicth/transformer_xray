import Panel from "../shared/Panel";

export default function TokenizationView({ forward }) {
  if (!forward) return null;

  return (
    <Panel
      title="1. Tokenization View"
      tooltip="Tokenizer splits text and maps each token into an integer id."
    >
      <p><strong>Input:</strong> {forward.input_text}</p>
      <div className="token-row">
        {forward.tokens.map((tok, i) => (
          <span className="chip" key={`${tok}-${i}`}>
            {tok} <small>#{forward.token_ids[i]}</small>
          </span>
        ))}
      </div>
    </Panel>
  );
}
