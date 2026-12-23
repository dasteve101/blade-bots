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
  draw(s) {
    const { g, c } = this, W = c.width, H = c.height, bh = 34, y = H - bh;
    g.clearRect(0, 0, W, H);
    if (s.show) {
      const side = Math.floor(W * 0.38);
      this.panel(0, y, side, bh); this.panel(side, y, W - 2 * side, bh); this.panel(W - side, y, side, bh);
      const red = ["#ff9080", "#ff6048", "#f03020", "#d82018", "#b81410", "#980c0a", "#780806"];
      const blue = ["#b0c8ff", "#88a8ff", "#6088f8", "#4468e0", "#3450c0", "#28409c", "#1c3078"];
      const hp = s.hp.map((v) => `${Math.ceil(v)}%`);
      this.text(hp[0], 8, y + 5, red, 2);
      this.text(hp[1], W - 9 - this.width(hp[1], 2), y + 5, blue, 2);
      if (62 + this.width(s.red) < side - 4) {            // no room for names on a narrow phone
        this.text(s.red, 62, y + 5, "#d8c8b0"); this.text(s.blue, W - 63 - this.width(s.blue), y + 5, "#d8c8b0");
      }
      const bw = side - 12;
      for (const [i, x, col] of [[0, 6, "#d82018"], [1, W - 6 - bw, "#4468e0"]]) {
        g.fillStyle = "#140f0c"; g.fillRect(x, y + 24, bw, 5);
        const w = Math.round((bw * s.hp[i]) / 100);
        g.fillStyle = col; g.fillRect(i ? x + bw - w : x, y + 24, w, 5);
      }
      const t = s.time.toFixed(0);
      this.text(t, (W - this.width(t, 2)) / 2, y + 5, "#e8a030", 2);
      const tag = s.paused ? "PAUSED" : s.speed < 1 ? "SLOW" : "";
      if (tag) this.text(tag, (W - this.width(tag)) / 2, y + 23, "#d8c8b0");
    }
    if (s.big) {
      this.center(s.big, H * 0.16, s.bigColor, 3);
      if (s.sub) this.center(s.sub, H * 0.16 + 28, "#e0d0b8", 1);
    }
    if (s.hint) this.center(s.hint, s.hintLow ? y - 12 : 8, "#c8b8a0", 1);
  }
}
