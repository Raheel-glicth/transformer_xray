export const fmtNum = (n, d = 3) => (typeof n === "number" ? n.toFixed(d) : n);

export const colorScale = (v) => {
  const x = Math.max(-1, Math.min(1, v));
  if (x >= 0) {
    return `rgba(255, ${180 - x * 120}, ${120 - x * 90}, 0.9)`;
  }
  return `rgba(${120 + x * 90}, ${170 + x * 80}, 255, 0.9)`;
};
