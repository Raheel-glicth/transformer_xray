import { useEffect, useRef } from "react";
import * as d3 from "d3";

export default function BarChart({ items }) {
  const ref = useRef(null);

  useEffect(() => {
    if (!items?.length) return;

    const width = 540;
    const height = 220;
    const margin = { top: 10, right: 10, bottom: 60, left: 40 };

    const svg = d3.select(ref.current);
    svg.selectAll("*").remove();
    svg.attr("viewBox", `0 0 ${width} ${height}`);

    const x = d3
      .scaleBand()
      .domain(items.map((d) => d.token))
      .range([margin.left, width - margin.right])
      .padding(0.2);

    const y = d3
      .scaleLinear()
      .domain([0, d3.max(items, (d) => d.prob) || 1])
      .nice()
      .range([height - margin.bottom, margin.top]);

    svg
      .append("g")
      .selectAll("rect")
      .data(items)
      .join("rect")
      .attr("x", (d) => x(d.token))
      .attr("y", (d) => y(d.prob))
      .attr("height", (d) => y(0) - y(d.prob))
      .attr("width", x.bandwidth())
      .attr("fill", "#f15a24");

    svg
      .append("g")
      .attr("transform", `translate(0,${height - margin.bottom})`)
      .call(d3.axisBottom(x))
      .selectAll("text")
      .attr("transform", "rotate(-35)")
      .style("text-anchor", "end");

    svg.append("g").attr("transform", `translate(${margin.left},0)`).call(d3.axisLeft(y));
  }, [items]);

  return <svg ref={ref} className="bar-chart" />;
}
