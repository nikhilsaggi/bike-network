// The router of bike_network/network.py and effect.py, in the browser, so
// Rider impact can route any trip today and with the plan. tests/test_viz.py
// runs this file under node against the Python router; change both together.
(function (root) {
  "use strict";

  const MIN_COST = 0.01; // network.MIN_COST
  const M_PER_DEG = 111320;
  const MAIN_NODES = 1000; // a piece of the network smaller than this is never snapped to
  const PLACE_SEARCH_M = 400; // effect.PLACE_SEARCH_M
  const KEY = 1 << 21; // above any quantized coordinate of the city

  // Number the segments' endpoints. The payload has no node ids, but a LION
  // segment ends exactly at its nodes, so equal endpoints are one node.
  function number(d) {
    const u = new Int32Array(d.n), v = new Int32Array(d.n), xs = [], ys = [], ids = new Map();
    const id = (x, y) => {
      const key = x * KEY + y;
      let i = ids.get(key);
      if (i === undefined) {
        i = ids.size;
        ids.set(key, i);
        xs.push((d.origin[0] + x) / d.quant);
        ys.push((d.origin[1] + y) / d.quant);
      }
      return i;
    };
    let ci = 0, px = 0, py = 0;
    for (let i = 0; i < d.n; i++) {
      let x = px + d.c[ci++], y = py + d.c[ci++];
      px = x; py = y;
      u[i] = id(x, y);
      for (let j = 1; j < d.nv[i]; j++) { x += d.c[ci++]; y += d.c[ci++]; }
      v[i] = id(x, y);
    }
    return { u, v, lng: Float64Array.from(xs), lat: Float64Array.from(ys) };
  }

  // Whether each node is on a piece of the network of at least minNodes.
  function mainNodes(count, from, to, minNodes) {
    const parent = Int32Array.from({ length: count }, (_, i) => i);
    const find = (i) => {
      while (parent[i] !== i) { parent[i] = parent[parent[i]]; i = parent[i]; }
      return i;
    };
    for (let e = 0; e < from.length; e++) parent[find(from[e])] = find(to[e]);
    const size = new Int32Array(count);
    for (let i = 0; i < count; i++) size[find(i)]++;
    return Uint8Array.from({ length: count }, (_, i) => (size[find(i)] >= minNodes ? 1 : 0));
  }

  // The network of a data.json payload under knobs k. An edge is named by its
  // code, 2 * segment + direction; newCodes holds those the plan protects,
  // which then cost their length (corridors.protect). Edges are grouped by the
  // node they leave: node i's are first[i] to first[i + 1].
  function build(d, cost, k, newCodes, minNodes = MAIN_NODES) {
    const nodes = number(d), count = nodes.lng.length;
    const from = [], to = [], today = [], plan = [], code = [];
    for (let i = 0; i < d.n; i++) {
      for (let dir = 0; dir < 2; dir++) {
        const e = cost.edge(d.p[i], d.speed[i], d.vf[i], d.vr[i], dir, k, d.room[i], d.pave[i]);
        if (e === null) continue;
        const c = Math.max(d.len[i] * e.factor, MIN_COST);
        from.push(dir ? nodes.v[i] : nodes.u[i]);
        to.push(dir ? nodes.u[i] : nodes.v[i]);
        today.push(c);
        plan.push(newCodes.has(2 * i + dir) ? Math.max(d.len[i], MIN_COST) : c);
        code.push(2 * i + dir);
      }
    }
    const m = from.length, first = new Int32Array(count + 1);
    for (const f of from) first[f + 1]++;
    for (let i = 0; i < count; i++) first[i + 1] += first[i];
    const next = first.slice();
    const net = {
      ...nodes, count, first, to: new Int32Array(m), code: new Int32Array(m),
      today: new Float64Array(m), plan: new Float64Array(m), main: mainNodes(count, from, to, minNodes),
    };
    for (let e = 0; e < m; e++) {
      const at = next[from[e]]++;
      net.to[at] = to[e]; net.code[at] = code[e]; net.today[at] = today[e]; net.plan[at] = plan[e];
    }
    return net;
  }

  // The node nearest a point, and how many meters off it is.
  function nearest(net, lng, lat) {
    const shrink = Math.cos(lat * Math.PI / 180);
    let node = -1, best = Infinity;
    for (let i = 0; i < net.count; i++) {
      if (!net.main[i]) continue;
      const dx = (net.lng[i] - lng) * shrink, dy = net.lat[i] - lat, q = dx * dx + dy * dy;
      if (q < best) { best = q; node = i; }
    }
    return { node, m: Math.sqrt(best) * M_PER_DEG };
  }

  // A binary heap of nodes by distance; a node may be in it more than once.
  class Heap {
    constructor() { this.keys = []; this.vals = []; }
    push(key, val) {
      const { keys, vals } = this;
      let i = keys.length;
      while (i > 0) {
        const up = (i - 1) >> 1;
        if (keys[up] <= key) break;
        keys[i] = keys[up]; vals[i] = vals[up]; i = up;
      }
      keys[i] = key; vals[i] = val;
    }
    pop() {
      const { keys, vals } = this, top = [keys[0], vals[0]], key = keys.pop(), val = vals.pop(), n = keys.length;
      if (n > 0) {
        let i = 0;
        for (;;) {
          let c = 2 * i + 1;
          if (c >= n) break;
          if (c + 1 < n && keys[c + 1] < keys[c]) c++;
          if (keys[c] >= key) break;
          keys[i] = keys[c]; vals[i] = vals[c]; i = c;
        }
        keys[i] = key; vals[i] = val;
      }
      return top;
    }
  }

  // The cheapest route between two nodes, "today" or with the "plan": its
  // cost and its edges' codes, origin first. Null when there is none.
  function route(net, when, start, end) {
    const weight = net[when], heap = new Heap();
    const dist = new Float64Array(net.count).fill(Infinity);
    const via = new Int32Array(net.count).fill(-1), prev = new Int32Array(net.count);
    dist[start] = 0;
    heap.push(0, start);
    while (heap.keys.length) {
      const [d, u] = heap.pop();
      if (d > dist[u]) continue;
      if (u === end) break;
      for (let e = net.first[u]; e < net.first[u + 1]; e++) {
        const v = net.to[e], through = d + weight[e];
        if (through < dist[v]) { dist[v] = through; via[v] = e; prev[v] = u; heap.push(through, v); }
      }
    }
    if (dist[end] === Infinity) return null;
    const codes = [];
    for (let u = end; u !== start; u = prev[u]) codes.push(net.code[via[u]]);
    return { cost: dist[end], codes: codes.reverse() };
  }

  const ABBREV = {
    EAST: "E", WEST: "W", NORTH: "N", SOUTH: "S", STREET: "St", AVENUE: "Ave", BOULEVARD: "Blvd", PLACE: "Pl",
    ROAD: "Rd", PARKWAY: "Pkwy", DRIVE: "Dr", BRIDGE: "Br", EXPRESSWAY: "Expy", SQUARE: "Sq", TERRACE: "Ter",
    COURT: "Ct", LANE: "Ln", HIGHWAY: "Hwy",
  };
  // corridors.short_name: EAST 49 STREET -> E 49 St.
  function shortName(street) {
    return street.split(/\s+/).filter(Boolean)
      .map((w) => ABBREV[w] || w.toLowerCase().replace(/[a-z]+/g, (x) => x[0].toUpperCase() + x.slice(1))).join(" ");
  }

  // effect.place_names, for one node: "5 Ave & W 49 St", or where one street
  // meets, "Greenwich Ave near Charles St".
  function place(net, d, node) {
    const touching = (i) => {
      const out = [];
      for (let s = 0; s < d.n; s++) if (net.u[s] === i || net.v[s] === i) out.push(s);
      return out;
    };
    const shortest = (segs) => [...new Set(segs.map((s) => d.names[d.name[s]]))]
      .sort((a, b) => a.length - b.length || (a < b ? -1 : a > b ? 1 : 0));
    const here = shortest(touching(node)).slice(0, 2);
    if (here.length === 2) return here.sort().map(shortName).join(" & ");
    const street = here[0], heap = new Heap(), seen = new Set();
    heap.push(0, node);
    while (heap.keys.length) {
      const [m, i] = heap.pop();
      if (seen.has(i) || m > PLACE_SEARCH_M) continue;
      seen.add(i);
      const segs = touching(i), others = shortest(segs).filter((x) => x !== street);
      if (others.length) return `${shortName(street)} near ${shortName(others[0])}`;
      for (const s of segs) heap.push(m + d.len[s], net.u[s] === i ? net.v[s] : net.u[s]);
    }
    return shortName(street);
  }

  const api = { build, nearest, route, place };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.BikeRoute = api;
})(this);
