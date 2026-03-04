import { useEffect, useRef } from "react";
import * as d3 from "d3";
import Panel from "../shared/Panel";
import { fmtNum } from "../../utils/format";

function Scatter({ points }) {
  const ref = useRef(null);

  useEffect(() => {
    if (!points?.length) return;
    const width = 500;
    const height = 240;
    const margin = 20;

    const svg = d3.select(ref.current);
    svg.selectAll("*").remove();
    svg.attr("viewBox", `0 0 ${width} ${height}`);

    const x = d3.scaleLinear().domain(d3.extent(points, (d) => d.x)).nice().range([margin, width - margin]);
    const y = d3.scaleLinear().domain(d3.extent(points, (d) => d.y)).nice().range([height - margin, margin]);

    svg
      .selectAll("circle")
      .data(points)
      .join("circle")
      .attr("cx", (d) => x(d.x))
      .attr("cy", (d) => y(d.y))
      .attr("r", 6)
      .attr("fill", "#ff7f50");

    svg
      .selectAll("text.label")
      .data(points)
      .join("text")
      .attr("class", "label")
      .attr("x", (d) => x(d.x) + 8)
      .attr("y", (d) => y(d.y) - 6)
      .text((d) => d.token)
      .style("font-size", "11px");
  }, [points]);

  return <svg ref={ref} className="scatter" />;
}

export default function EmbeddingView({ forward }) {
  if (!forward) return null;
  return (
    <Panel
      title="2. Embedding Visualization"
      tooltip="Each token is mapped to a dense vector. PCA projects vectors to 2D for plotting."
    >
      <div className="split-2">
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Token</th><th>Vector (first 8 dims)</th></tr>
            </thead>
            <tbody>
              {forward.tokens.map((tok, i) => (
                <tr key={`${tok}-${i}`}>
                  <td>{tok}</td>
                  <td>{forward.embeddings[i].slice(0, 8).map((v) => fmtNum(v, 2)).join(", ")}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <Scatter points={forward.embedding_pca} />
      </div>
    </Panel>
  );
}
