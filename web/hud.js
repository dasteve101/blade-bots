// Low-resolution status bar with a built-in 5x7 bitmap font.
const G = {
  A: "0E11111F111111", B: "1E11111E11111E", C: "0E11101010110E", D: "1E11111111111E", E: "1F10101E10101F", F: "1F10101E101010",
  G: "0E11101711110F", H: "1111111F111111", I: "0E04040404040E", J: "0702020202120C", K: "11121418141211", L: "1010101010101F",
  M: "111B1515111111", N: "11191513111111", O: "0E11111111110E", P: "1E11111E101010", Q: "0E11111115120D", R: "1E11111E141211",
  S: "0F10100E01011E", T: "1F040404040404", U: "1111111111110E", V: "11111111110A04", W: "11111115151B11", X: "11110A040A1111",
  Y: "11110A04040404", Z: "1F01020408101F", 0: "0E11131519110E", 1: "040C040404040E", 2: "0E11010608101F", 3: "1F02040201110E",
  4: "02060A121F0202", 5: "1F101E0101110E", 6: "0608101E11110E", 7: "1F010204080808", 8: "0E11110E11110E", 9: "0E11110F01020C",
  "%": "18190204081303", ".": "00000000000C0C", ":": "000C0C000C0C00", "-": "0000001F000000", "!": "04040404040004", "/": "00010204081000",
};

export class Hud {
  constructor(canvas) { this.c = canvas; this.g = canvas.getContext("2d"); }
  size(w, h) { if (this.c.width !== w || this.c.height !== h) { this.c.width = w; this.c.height = h; } }
  width(s, k = 1) { return s.length * 6 * k - k; }
  text(s, x, y, color, k = 1, shadow = "#000") {
    s = String(s).toUpperCase(); x = Math.round(x); y = Math.round(y);
    for (const [dx, c] of [[k > 1 ? k / 2 : 1, shadow], [0, color]]) {
      for (let i = 0; i < s.length; i++) {
        const g = G[s[i]];
        if (!g) continue;
        for (let r = 0; r < 7; r++) {
          const bits = parseInt(g.substr(r * 2, 2), 16);
          this.g.fillStyle = Array.isArray(c) ? c[r] : c;
          for (let b = 0; b < 5; b++) if (bits & (16 >> b)) this.g.fillRect(x + (i * 6 + b) * k + dx, y + r * k + dx, k, k);
        }
      }
    }
  }
  center(s, y, color, k) { this.text(s, (this.c.width - this.width(s, k)) / 2, y, color, k); }
  panel(x, y, w, h) {
    const g = this.g;
    g.fillStyle = "#4a4038"; g.fillRect(x, y, w, h);
    for (let i = 0; i < (w * h) / 14; i++) {            // stable speckle
      const a = (i * 7919) % (w * h);
      g.fillStyle = i % 2 ? "#544a40" : "#403730";
      g.fillRect(x + (a % w), y + Math.floor(a / w), 1, 1);
    }
    g.fillStyle = "#7d6e5e"; g.fillRect(x, y, w, 1); g.fillRect(x, y, 1, h);
    g.fillStyle = "#1e1813"; g.fillRect(x, y + h - 1, w, 1); g.fillRect(x + w - 1, y, 1, h);
  }
  // Robot diagram, seen from behind so its left is on our left: team colour when whole,
  // hotter as a part is cut through, an empty outline once it is gone.
  doll(x, y, cut, rgb) {
    const g = this.g, off = (i) => cut[i] >= 1;
    const part = (wear, gone, px, py, w, h) => {
      g.fillStyle = "#17110d"; g.fillRect(x + px - 1, y + py - 1, w + 2, h + 2);
      if (gone) return;
      const k = Math.min(1, wear), mix = (a, b) => Math.round(a + (b - a) * k);
      g.fillStyle = `rgb(${mix(rgb[0], 255)},${mix(rgb[1], 190)},${mix(rgb[2], 40)})`;
      g.fillRect(x + px, y + py, w, h);
    };
    part(cut[0], off(0), 11, 0, 6, 6);
    part(cut[1], false, 9, 8, 10, 11);
    for (const [u, side] of [[2, -1], [4, 1]]) {
      const ax = side < 0 ? 4 : 21;
      part(cut[u], off(u), ax, 8, 3, 7); part(cut[u + 1], off(u) || off(u + 1), ax, 17, 3, 8);
    }
    for (const [u, lx] of [[6, 9], [8, 15]]) { part(cut[u], off(u), lx, 21, 4, 6); part(cut[u + 1], off(u) || off(u + 1), lx, 29, 4, 7); }
    if (off(1)) { g.fillStyle = "#17110d"; g.fillRect(x + 6, y + 13, 16, 2); }
  }
  draw(s) {
    const { g, c } = this, W = c.width, H = c.height, bh = 44, y = H - bh - s.lift;
    g.clearRect(0, 0, W, H);
    if (s.show) {
      const most = Math.max(...[...s.red, ...s.blue].map((l) => this.width(l))), tight = W * 0.38 < 46 + most;       // on a phone, six-digit generations need more room
      const side = tight ? Math.min(41 + most, Math.floor((W - 40) / 2)) : Math.floor(W * 0.38), at = tight ? 4 : 6, tx = tight ? 37 : 42;
      this.panel(0, y, side, bh); this.panel(side, y, W - 2 * side, bh); this.panel(W - side, y, side, bh);
      this.doll(at, y + 4, s.cuts[0], [216, 48, 32]); this.doll(W - 28 - at, y + 4, s.cuts[1], [72, 108, 232]);
      s.red.forEach((l, i) => this.text(l, tx, y + 11 + i * 14, i ? "#d8c8b0" : "#ff8068"));
      s.blue.forEach((l, i) => this.text(l, W - 1 - tx - this.width(l), y + 11 + i * 14, i ? "#d8c8b0" : "#90b0ff"));
      const t = s.time.toFixed(0);
      this.text(t, (W - this.width(t, 2)) / 2, y + 9, "#e8a030", 2);
      const tag = s.paused ? "PAUSED" : s.speed < 0.2 ? "SLOWER" : s.speed < 1 ? "SLOW" : "";
      if (tag) this.text(tag, (W - this.width(tag)) / 2, y + 30, "#d8c8b0");
    }
    if (s.big) {
      this.center(s.big, H * 0.16, s.bigColor, 3);
      if (s.sub) this.center(s.sub, H * 0.16 + 28, "#e0d0b8", 1);
    }
    s.count.forEach((n, r) => {                            // seconds left to get up
      if (n > 0) this.text(`DOWN ${n}`, r ? W - 6 - this.width(`DOWN ${n}`) : 6, y - 12, r ? "#90b0ff" : "#ff8068");
    });
    if (s.call) this.center(s.call.text, H * 0.16 + 6, s.call.color, W > 300 ? 2 : 1);
    if (s.hint) this.center(s.hint, s.hintLow ? y - 24 : 8, "#c8b8a0", 1);
  }
}
