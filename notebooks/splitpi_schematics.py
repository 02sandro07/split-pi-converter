"""
Schaltungsbilder für das Split-Pi-Lern-Notebook (schemdraw).

Alle Funktionen geben ein schemdraw.Drawing zurück, das im Notebook direkt
angezeigt wird. Elemente lassen sich über ihren Namen einfärben, um
Strompfade für einen bestimmten Schaltzustand hervorzuheben.

Elementnamen (für highlight / dim):
    Bauteile : UA, CA, LA, S1A, S2A, CM, S1B, S2B, LB, CB, UB
    Leitungen: w_A1, w_A2, w_A3, w_MA, w_MB, w_B1, w_B2, w_B3
"""
import schemdraw
import schemdraw.elements as elm

schemdraw.use("matplotlib")

COL_A = "#1f5fbf"     # Wandler A      (blau)
COL_B = "#c76d00"     # Wandler B      (orange)
COL_M = "#2e8b57"     # Zwischenkreis  (grün)
COL_HL = "#d62728"    # Strompfad 1    (rot)
COL_HL2 = "#9467bd"   # Strompfad 2    (violett)
COL_DIM = "#b5b5b5"   # inaktiv        (grau)
COL_PART = "#7a1010"  # Bauteilfarbe
COL_WIRE = "#2e8b57"  # Leitungen

Y_TOP, Y_MID, Y_GND = 4.5, 0.0, -3.5

# Vorgefertigte Strompfade -------------------------------------------------
PATH_A_S1 = {"UA", "w_A1", "w_A2", "LA", "w_A3", "S1A", "w_MA", "CM"}   # L_A -> C_M
PATH_A_S2 = {"UA", "w_A1", "w_A2", "LA", "w_A3", "S2A"}                  # L_A -> Masse
PATH_B_S1 = {"CM", "w_MB", "S1B", "w_B3", "LB", "w_B2", "w_B1", "UB"}    # C_M -> L_B -> B
PATH_B_S2 = {"S2B", "w_B3", "LB", "w_B2", "w_B1", "UB"}                  # Freilauf über S2B


class _Painter:
    """Kleiner Helfer: kennt Highlight/Dim und zeichnet Leitungen + Schalter."""

    def __init__(self, d, highlight, dim):
        self.d, self.hl, self.dim = d, list(highlight), set(dim)

    def col(self, name, default):
        for c, names in self.hl:
            if name in names:
                return c
        return COL_DIM if name in self.dim else default

    def lw(self, name):
        return 3.4 if any(name in n for _, n in self.hl) else 1.8

    def wire(self, name, p, q, default=COL_WIRE):
        self.d.add(elm.Line().at(p).to(q).color(self.col(name, default)).linewidth(self.lw(name)))

    def switch(self, name, x, y_a, y_b, closed, label, side="left", pwm=None):
        """Vertikaler Schalter zwischen (x,y_a) und (x,y_b), y_a > y_b.
        closed=1: gerade Verbindung, sonst schräg (offen)."""
        c, lw = self.col(name, COL_PART), self.lw(name)
        wc = self.col(name, COL_WIRE)
        k1, k2 = y_a - 0.7, y_b + 0.7           # Kontaktpunkte
        self.d.add(elm.Line().at((x, y_a)).to((x, k1)).color(wc).linewidth(lw))
        self.d.add(elm.Line().at((x, k2)).to((x, y_b)).color(wc).linewidth(lw))
        if closed:
            self.d.add(elm.Line().at((x, k2)).to((x, k1)).color(c).linewidth(lw))
        else:
            dx = 0.75 if side == "left" else -0.75
            self.d.add(elm.Line().at((x, k2)).to((x + dx, k1 - 0.1)).color(c).linewidth(lw))
        self.d.add(elm.Dot(radius=0.12).at((x, k1)).color(c))
        self.d.add(elm.Dot(radius=0.12).at((x, k2)).color(c))
        if label:
            off = -0.45 if side == "left" else 0.45
            ha = "right" if side == "left" else "left"
            ym = (k1 + k2) / 2
            self.d.add(elm.Label().at((x + off, ym + 0.3)).label(label, color=c, fontsize=14, halign=ha))
            if closed is not None:
                self.d.add(elm.Label().at((x + off, ym - 0.35))
                           .label("EIN" if closed else "AUS", color=c, fontsize=10, halign=ha))


def _frame(d, x0, x1, y0, y1, color):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
    for p, q in zip(pts[:-1], pts[1:]):
        d.add(elm.Line().at(p).to(q).color(color).linestyle("--").linewidth(1.2))


def splitpi(states=None, highlight=(), dim=(), parts=("A", "M", "B"),
            title=None, currents=False, frames=True, unit=2.6):
    """
    Zeichnet den Split-Pi-Wandler (oder Teile davon).

    states    : dict, z.B. {"S1A": 1, "S2A": 0, "S1B": 0, "S2B": 1}
                1 = EIN (geschlossen), 0 = AUS (offen), fehlt = offen ohne Text
    highlight : Liste von (Farbe, {Elementnamen}) -> farbige Strompfade
    dim       : Elementnamen, die grau gezeichnet werden
    parts     : Auswahl aus "A", "M", "B"
    currents  : Zählpfeile für i_LA, i_LB, i_M einzeichnen
    """
    states = states or {}
    d = schemdraw.Drawing(show=False)
    d.config(unit=unit, fontsize=13)
    P = _Painter(d, highlight, dim)

    xA, xCA, xLA0, xLA1, xSA = 0, 2, 3, 6.2, 7.5
    xCM = 10
    xSB, xLB0, xLB1, xCB, xB = 12.5, 13.8, 17, 18.5, 20.5

    # ------------------------------ Wandler A -----------------------------
    if "A" in parts:
        cA = COL_A
        d.add(elm.Dot(open=True).at((xA, Y_MID)).color(P.col("UA", cA)))
        d.add(elm.Dot(open=True).at((xA, Y_GND + 0.7)).color(P.col("UA", cA)))
        d.add(elm.Line().at((xA, Y_GND + 0.7)).to((xA, Y_GND)).color("black"))
        d.add(elm.Ground().at((xA, Y_GND)))
        d.add(elm.Arrow().at((xA - 0.6, Y_MID - 0.3)).to((xA - 0.6, Y_GND + 1.0))
              .color(cA).linewidth(2).label("$U_A$", loc="left", color=cA, fontsize=16))
        P.wire("w_A1", (xA, Y_MID), (xCA, Y_MID))
        d.add(elm.Dot().at((xCA, Y_MID)).color(P.col("w_A1", COL_WIRE)))
        d.add(elm.Capacitor().at((xCA, Y_MID)).to((xCA, Y_GND)).color(P.col("CA", COL_PART))
              .linewidth(P.lw("CA")).label("$C_A$", loc="bottom", fontsize=15))
        d.add(elm.Ground().at((xCA, Y_GND)))
        P.wire("w_A2", (xCA, Y_MID), (xLA0, Y_MID))
        d.add(elm.Inductor2(loops=3).at((xLA0, Y_MID)).to((xLA1, Y_MID)).color(P.col("LA", COL_PART))
              .linewidth(P.lw("LA")).label("$L_A$", loc="top", fontsize=15))
        if currents:
            d.add(elm.Arrow().at((xLA0 + 0.6, Y_MID - 0.7)).to((xLA1 - 0.6, Y_MID - 0.7))
                  .color(cA).linewidth(2).label("$i_{LA}$", loc="bottom", color=cA, fontsize=15))
        P.wire("w_A3", (xLA1, Y_MID), (xSA, Y_MID))
        d.add(elm.Dot().at((xSA, Y_MID)).color(P.col("w_A3", COL_WIRE)))
        d.add(elm.Label().at((xSA + 0.3, Y_MID + 0.35)).label("$sw_A$", color="#666", fontsize=11, halign="left"))
        P.switch("S1A", xSA, Y_TOP, Y_MID, states.get("S1A"), "$S_{1A}$", side="left")
        P.switch("S2A", xSA, Y_MID, Y_GND, states.get("S2A"), "$S_{2A}$", side="left")
        d.add(elm.Ground().at((xSA, Y_GND)))
        if frames:
            d.add(elm.Label().at((-1.3, Y_TOP + 0.9)).label("Synchronwandler A", color=cA, fontsize=13, halign="left"))
            _frame(d, -1.6, xSA + 1.0, Y_GND - 1.1, Y_TOP + 1.4, cA)

    # ---------------------------- Zwischenkreis ---------------------------
    if "M" in parts:
        x0 = xSA if "A" in parts else xCM - 1.8
        x1 = xSB if "B" in parts else xCM + 1.8
        P.wire("w_MA", (x0, Y_TOP), (xCM, Y_TOP))
        P.wire("w_MB", (xCM, Y_TOP), (x1, Y_TOP))
        d.add(elm.Dot().at((xCM, Y_TOP)).color(COL_WIRE))
        d.add(elm.Capacitor().at((xCM, Y_TOP)).to((xCM, Y_GND)).color(P.col("CM", COL_PART))
              .linewidth(P.lw("CM")).label("$C_M$", loc="bottom", fontsize=15))
        d.add(elm.Ground().at((xCM, Y_GND)))
        d.add(elm.Arrow().at((xCM + 0.9, Y_TOP - 1.2)).to((xCM + 0.9, Y_GND + 1.0)).color(COL_M)
              .linewidth(2).label("$U_M$", loc="right", color=COL_M, fontsize=16))
        if currents:
            d.add(elm.Arrow().at((xCM - 0.5, Y_TOP - 0.8)).to((xCM - 0.5, Y_TOP - 2.2)).color(COL_M)
                  .linewidth(2).label("$i_{CM}$", loc="left", color=COL_M, fontsize=13))
        if "A" not in parts:
            d.add(elm.Dot(open=True).at((x0, Y_TOP)))
        if "B" not in parts:
            d.add(elm.Dot(open=True).at((x1, Y_TOP)))

    # ------------------------------ Wandler B -----------------------------
    if "B" in parts:
        cB = COL_B
        P.switch("S1B", xSB, Y_TOP, Y_MID, states.get("S1B"), "$S_{1B}$", side="right")
        P.switch("S2B", xSB, Y_MID, Y_GND, states.get("S2B"), "$S_{2B}$", side="right")
        d.add(elm.Ground().at((xSB, Y_GND)))
        d.add(elm.Dot().at((xSB, Y_MID)).color(P.col("w_B3", COL_WIRE)))
        d.add(elm.Label().at((xSB + 0.3, Y_MID + 0.35)).label("$sw_B$", color="#666", fontsize=11, halign="left"))
        P.wire("w_B3", (xSB, Y_MID), (xLB0, Y_MID))
        d.add(elm.Inductor2(loops=3).at((xLB0, Y_MID)).to((xLB1, Y_MID)).color(P.col("LB", COL_PART))
              .linewidth(P.lw("LB")).label("$L_B$", loc="top", fontsize=15))
        if currents:
            d.add(elm.Arrow().at((xLB0 + 0.6, Y_MID - 0.7)).to((xLB1 - 0.6, Y_MID - 0.7))
                  .color(cB).linewidth(2).label("$i_{LB}$", loc="bottom", color=cB, fontsize=15))
        P.wire("w_B2", (xLB1, Y_MID), (xCB, Y_MID))
        d.add(elm.Dot().at((xCB, Y_MID)).color(P.col("w_B2", COL_WIRE)))
        d.add(elm.Capacitor().at((xCB, Y_MID)).to((xCB, Y_GND)).color(P.col("CB", COL_PART))
              .linewidth(P.lw("CB")).label("$C_B$", loc="bottom", fontsize=15))
        d.add(elm.Ground().at((xCB, Y_GND)))
        P.wire("w_B1", (xCB, Y_MID), (xB, Y_MID))
        d.add(elm.Dot(open=True).at((xB, Y_MID)).color(P.col("UB", cB)))
        d.add(elm.Dot(open=True).at((xB, Y_GND + 0.7)).color(P.col("UB", cB)))
        d.add(elm.Line().at((xB, Y_GND + 0.7)).to((xB, Y_GND)).color("black"))
        d.add(elm.Ground().at((xB, Y_GND)))
        d.add(elm.Arrow().at((xB + 0.6, Y_MID - 0.3)).to((xB + 0.6, Y_GND + 1.0))
              .color(cB).linewidth(2).label("$U_B$", loc="right", color=cB, fontsize=16))
        if frames:
            d.add(elm.Label().at((xB + 1.3, Y_TOP + 0.9)).label("Synchronwandler B", color=cB, fontsize=13, halign="right"))
            _frame(d, xSB - 1.0, xB + 1.6, Y_GND - 1.1, Y_TOP + 1.4, cB)

    if title:
        xs = {"A": (-1.6, xSA + 1.0), "M": (xCM - 2, xCM + 2), "B": (xSB - 1, xB + 1.6)}
        lo = min(xs[p][0] for p in parts)
        hi = max(xs[p][1] for p in parts)
        d.add(elm.Label().at(((lo + hi) / 2, Y_TOP + 2.2)).label(title, fontsize=15))
    return d


def halfbridge_concept(pos="up", title=None):
    """Halbbrücke als Umschalter: Schaltknoten liegt an U_M (pos='up') oder an 0 V."""
    d = schemdraw.Drawing(show=False)
    d.config(unit=2.5, fontsize=13)
    up = pos == "up"
    hl = [(COL_HL, {"S1", "top"} if up else {"S2", "bot"})]
    P = _Painter(d, hl, ())
    d.add(elm.Dot(open=True).at((0, 4)).label("$U_M$", loc="left", color=COL_M, fontsize=16))
    P.wire("top", (0, 4), (2, 4), "black")
    d.add(elm.Dot(open=True).at((0, -2)).label("0 V", loc="left", fontsize=14))
    P.wire("bot", (0, -2), (2, -2), "black")
    P.switch("S1", 2, 4, 1, 1 if up else 0, "$S_1$", side="right")
    P.switch("S2", 2, 1, -2, 0 if up else 1, "$S_2$", side="right")
    d.add(elm.Dot().at((2, 1)))
    d.add(elm.Line().at((2, 1)).to((4.5, 1)).color(COL_HL).linewidth(3))
    d.add(elm.Dot(open=True).at((4.5, 1)).label("$u_{sw}$ = " + ("$U_M$" if up else "0 V"),
                                                loc="right", fontsize=15, color=COL_HL))
    if title:
        d.add(elm.Label().at((2, 5.2)).label(title, fontsize=14))
    return d


def lc_cell():
    """Einfachste Zelle: konstante Spannung an einer Spule."""
    d = schemdraw.Drawing(show=False)
    d.config(unit=3, fontsize=14)
    V = d.add(elm.SourceV().up().label("$u_L$", fontsize=16))
    d.add(elm.Line().right())
    L = d.add(elm.Inductor2(loops=3).down().label("$L$", loc="bottom", fontsize=16))
    d.add(elm.Line().left().tox(V.start))
    d.add(elm.Arrow().at((2.3, 2.3)).to((2.3, 0.7)).color(COL_HL).linewidth(2)
          .label("$i_L$", loc="left", color=COL_HL, fontsize=16))
    return d
