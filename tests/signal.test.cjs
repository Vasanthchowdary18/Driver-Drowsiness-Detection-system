const test = require('node:test');
const assert = require('node:assert/strict');
const {closureMonitor, eyeRatio} = require('../web/signal');
test('brief blink clears and continuous closure alerts at 1500 ms', () => {
  const observe = closureMonitor();
  assert.equal(observe(.1, 0), 'Eyes closing');
  assert.equal(observe(.25, 100), 'Eyes open');
  assert.equal(observe(.1, 200), 'Eyes closing');
  assert.equal(observe(.1, 1000), 'Eyes closing');
  assert.equal(observe(.1, 1700), 'Alert: sustained eye closure');
});
test('missing landmarks and dropped frames break continuity', () => {
  const observe = closureMonitor();
  observe(.1, 0); observe(.1, 800);
  assert.equal(observe(NaN, 1000), 'Face unavailable');
  assert.equal(observe(.1, 1600), 'Eyes closing');
  assert.equal(observe(.1, 4000), 'Eyes closing');
});
test('ratio accounts for rectangular pixels in normalized coordinates', () => {
  const face = [[0,.5],[.25,.4],[.75,.4],[1,.5],[.75,.6],[.25,.6]].map(([x,y])=>({x,y}));
  assert.ok(Math.abs(eyeRatio(face,[0,1,2,3,4,5],200,100)-.1)<1e-9);
});
