import { useEffect, useRef } from "react";
import * as d3 from "d3";
import { colorScale } from "../../utils/format";

export default function Heatmap({ matrix, title = "", width = 320, height = 220 }) {
  const ref = useRef(null);

  useEffect(() => {
    if (!matrix?.length || !matrix[0]?.length) return;

    const rows = matrix.length;
    const cols = matrix[0].length;
    const cellW = width / cols;
    const cellH = height / rows;

    const svg = d3.select(ref.current);
    svg.selectAll("*").remove();
    svg.attr("viewBox", `0 0 ${width} ${height}`);

    const flat = matrix.flat();
    const maxAbs = d3.max(flat, (d) => Math.abs(d)) || 1;

    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols; c += 1) {
        const v = matrix[r][c] / maxAbs;
        svg
          .append("rect")
          .attr("x", c * cellW)
          .attr("y", r * cellH)
          .attr("width", cellW - 1)
          .attr("height", cellH - 1)
          .attr("fill", colorScale(v));
      }
    }
  }, [matrix, width, height]);

  return (
    <div>
      {title && <p className="mini-title">{title}</p>}
      <svg ref={ref} className="heatmap" />
    </div>
  );
}
