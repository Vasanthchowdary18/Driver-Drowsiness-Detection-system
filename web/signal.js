function eyeRatio(points, indices, width, height) {
  const distance = (i, j) => {
    const a = points[indices[i]], b = points[indices[j]];
    return Math.hypot((a.x - b.x) * width, (a.y - b.y) * height);
  };
  return (distance(1, 5) + distance(2, 4)) / (2 * distance(0, 3));
}
function closureMonitor() {
  let since = null, last = null;
  return (ratio, now) => {
    if (last !== null && now - last > 1000) since = null;
    last = now;
    if (!Number.isFinite(ratio) || ratio >= 0.18) since = null;
    if (!Number.isFinite(ratio)) return "Face unavailable";
    if (ratio >= 0.18) return "Eyes open";
    since ??= now;
    return now - since >= 1500 ? "Alert: sustained eye closure" : "Eyes closing";
  };
}
if (typeof module !== "undefined") module.exports = {eyeRatio, closureMonitor};
