"""
splitpi_design.py – Rechenmodelle für Auslegung, Verluste und EMV des Split-Pi.

Bewusst einfach gehalten (Größenordnungsmodelle für die Lehre):
jede Formel steht so im Code, wie sie im Notebook erklärt wird.
Wird von 01_split_pi_verstehen.ipynb (Kap. 10/11) und 02_dimensionierung.ipynb benutzt.
"""
import numpy as np
from scipy.linalg import expm

# =============================================================================
# Bauteil-Bibliotheken (typische Datenblattwerte, KEINE konkreten Bauteile)
# =============================================================================
# Rds   : Durchlasswiderstand bei 100 °C [Ohm]     Qg  : Gate-Ladung [C] bei Ugs
# Qoss  : Ausgangsladung bei ~U_M [C]               Qrr : Sperrverzugsladung Body-Diode [C]
# tr/tf : effektive Strom-Spannungs-Überlappzeit beim Ein-/Ausschalten [s]
# Vsd   : Spannung beim Rückwärtsleiten in der Totzeit [V]
# Vds   : Nennsperrspannung [V]                     Rth : Sperrschicht -> Umgebung [K/W]
# pkg   : Gehäuse.  Ugs = 15 V bei Si: Der Treiber der Lehrplattform (UCC5350 + CRE1S0515) liefert 0/15 V.
MOSFETS = {
    "Si 60 V":  dict(Vds=60,  Rds=4.0e-3,  Qg=35e-9, Ugs=15, Qoss=35e-9, Qrr=40e-9, tr=10e-9, tf=8e-9,  Vsd=0.8, Rth=40, pkg="D2PAK"),
    "Si 80 V":  dict(Vds=80,  Rds=5.0e-3,  Qg=40e-9, Ugs=15, Qoss=45e-9, Qrr=60e-9, tr=12e-9, tf=10e-9, Vsd=0.8, Rth=40, pkg="D2PAK"),
    "Si 100 V": dict(Vds=100, Rds=7.0e-3,  Qg=45e-9, Ugs=15, Qoss=55e-9, Qrr=80e-9, tr=14e-9, tf=12e-9, Vsd=0.8, Rth=40, pkg="D2PAK"),
    "GaN 100 V": dict(Vds=100, Rds=7.0e-3, Qg=6e-9,  Ugs=5,  Qoss=25e-9, Qrr=0.0,   tr=2e-9,  tf=2e-9,  Vsd=2.0, Rth=30, pkg="LGA"),
}

# =============================================================================
# Lehrplattform MCI ("Modular Power Converter Teaching Platform", Rev. 2.0, Schaltpläne 2026-12)
# =============================================================================
# Split-Pi laut Handbuch Tab. 6.1:  In -> P -> Sw -> P -> Sw -> P -> Out
#   P (Passiv-Modul): 1 Spule WE-PD, 1 Elko WCAP-ASLI, 6 MLCC WCAP-CSGP, Hall-Stromsensor, Spannungsmessung
#   Sw (Halbbrücke): 2 MOSFET D2PAK, isolierter Treiber UCC5350, 15 V aus CRE1S0515 (kein Bootstrap)
PLATFORM = dict(
    P_max=100.0,            # W   maximale Leistung (Handbuch)
    I_port_max=5.0,         # A   maximaler Eingangsstrom (Handbuch)
    U_port=(10.0, 50.0),    # V   Spannungsbereich (Handbuch)
    pkg="D2PAK",            # Gehäuse für MOSFETs und Dioden auf dem Sw-Modul
    I_sense=10.0,           # A   Hall-Sensor 0,2 V/A um 2,5 V -> ±12,5 A rechnerisch; ±10 A nutzbar (?)
    n_mlcc=6,               # MLCC-Plätze pro P-Modul (C_MLCC1…6)
    mlcc_size="1210",       # größte erlaubte MLCC-Größe (WCAP-CSGP 0805 … 1210)
    C_mlcc_max=10e-6,       # F   größter 1210-X7R-Wert bei 50 V (typisch, im Würth-Katalog prüfen (?))
    I_elko_max=0.25,        # A   Rippelstrom WCAP-ASLI 35/50 V bis 8 mm: 0,05 … 0,23 A (Würth-Katalog)
    passive_other="0805",   # alle übrigen R und C
)
# WE-PD-Baugrößen, die auf das P-Modul passen (Würth-Katalog): Name -> Volumen [cm³]
WE_PD_SIZES = {
    "6033": 0.59 * 0.62 * 0.33, "6050": 0.59 * 0.62 * 0.50, "7332": 0.73 * 0.73 * 0.32,
    "7345": 0.73 * 0.73 * 0.45, "1030": 1.0 * 1.0 * 0.30,   "1050": 1.0 * 1.0 * 0.50,
    "1245": 1.2 * 1.2 * 0.45,   "1260": 1.2 * 1.2 * 0.60,   "1280": 1.2 * 1.2 * 0.80,
    "1210": 1.2 * 1.2 * 1.00,   "1510": 1.5 * 1.5 * 1.00,
}


def we_pd_size(V):
    """Kleinste WE-PD-Baugröße mit mindestens dem Volumen V [cm³]; None, wenn keine reicht."""
    fits = [(v, n) for n, v in WE_PD_SIZES.items() if v >= V]
    return min(fits)[1] if fits else None


# WE-PD-Katalog (Würth-Webseite, gelesen 2026-12-15; vor der Bestellung im Datenblatt prüfen (?))
# (Bestellnummer, Baugröße, L [H], I_R [A] (40 K Erwärmung), I_sat [A], DCR max [Ohm])
WE_PD = [dict(code=c, size=sz, L=L * 1e-6, IR=ir, Isat=isat, DCR=r * 1e-3) for c, sz, L, ir, isat, r in [
    ("7447706100", "1260", 10, 5.8, 7.8, 20),    ("7447707100", "1280", 10, 5.6, 11, 21),
    ("7447706150", "1260", 15, 4.7, 6.4, 28),    ("7447707150", "1280", 15, 4.7, 9, 26.5),
    ("7447706220", "1260", 22, 3.7, 5.2, 41),    ("7447707220", "1280", 22, 4, 7.4, 36),
    ("7447706330", "1260", 33, 3, 4.2, 60),      ("7447707330", "1280", 33, 3.15, 6.1, 53),
    ("7447706470", "1260", 47, 2.7, 3.6, 72),    ("7447707470", "1280", 47, 2.9, 5.1, 63),
    ("7447706680", "1260", 68, 2.3, 3, 97),      ("7447707680", "1280", 68, 2.45, 4.2, 90),
    ("7447706101", "1260", 100, 1.9, 2.5, 140),  ("7447707101", "1280", 100, 2.1, 3.5, 120),
    ("7447706151", "1260", 150, 1.55, 2, 200),   ("7447707151", "1280", 150, 1.65, 2.8, 190),
    ("7447706221", "1260", 220, 1.25, 1.7, 310), ("7447707221", "1280", 220, 1.35, 2.35, 265),
    ("7447706331", "1260", 330, 1.05, 1.4, 450), ("7447707331", "1280", 330, 1.08, 1.9, 410),
    ("7447706471", "1260", 470, 0.86, 1.15, 610), ("7447707471", "1280", 470, 0.93, 1.6, 540),
    ("7447709471", "1210", 470, 1.4, 1.5, 560),  ("7447704471", "1510", 470, 1.3, 1.7, 500),
    ("7447706102", "1260", 1000, 0.6, 0.8, 1250),
]]
for _p in WE_PD:
    _p["V"] = WE_PD_SIZES[_p["size"]]


def pick_we_pd(L_min, Isat_min, Irms):
    """
    WE-PD mit dem kleinsten DCR, für das gilt: L >= L_min, I_sat >= Isat_min(L), I_R >= Irms.
    Isat_min ist eine Funktion von L (der Rippel und damit der Spitzenstrom hängen von L ab).
    None, wenn kein Teil passt.
    """
    ok = [p for p in WE_PD if p["L"] >= L_min * (1 - 1e-9) and p["Isat"] >= Isat_min(p["L"]) and p["IR"] >= Irms]
    return min(ok, key=lambda p: (p["DCR"], p["V"])) if ok else None

# Spulen-Größenmodell: Volumen aus gespeicherter Energie, DCR skaliert mit der Baugröße
IND_MODEL = dict(
    e_v=0.5e-3,     # speicherbare Energiedichte [J/cm³]  (geschirmte Speicherdrossel, Ferrit/Pulver)
    V_ref=1.44,     # Referenzvolumen [cm³]  (≈ 12 x 12 x 10 mm)
    DCR_ref=20e-3,  # DCR der Referenzspule [Ohm]
    I_ref=6.0,      # Nennstrom der Referenzspule [A]
    Pv_ref=0.05,    # Kernverlustdichte [W/cm³] bei f_ref und r_ref
    f_ref=100e3, r_ref=0.4,
    alpha=1.4, beta=2.5,   # Steinmetz-Exponenten  P_v ~ f^alpha * B^beta
)

E6 = np.array([1.0, 1.5, 2.2, 3.3, 4.7, 6.8])
E12 = np.array([1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2])


def next_std(x, series=E12):
    """Nächstgrößerer Normwert (E-Reihe)."""
    dec = 10 ** np.floor(np.log10(x))
    for m in np.concatenate([series, [10.0]]):
        if m * dec >= x * (1 - 1e-9):
            return m * dec
    return 10 * dec


# =============================================================================
# Grundformeln
# =============================================================================
def ripple(UM, D, L, fs):
    """Spitze-Spitze-Stromrippel einer Halbbrücke: ΔI = U_M·D·(1−D)/(L·f_s)."""
    return UM * D * (1 - D) / (L * fs)


def L_for_ripple(UM, D, I, r, fs):
    """Benötigte Induktivität für einen Rippelanteil r = ΔI/I."""
    return UM * D * (1 - D) / (r * abs(I) * fs)


def inductor(L, I, dI, fs, m=IND_MODEL, part=None):
    """Größenmodell einer Speicherdrossel -> Volumen, DCR, Verluste.
    part: Katalogteil (dict mit DCR, V) -> dann echter DCR und echtes Volumen statt Modell."""
    Ipk = abs(I) + dI / 2
    Irms = np.sqrt(I**2 + dI**2 / 12)
    if part is not None:
        V, DCR = part["V"], part["DCR"]
    else:
        V = 0.5 * L * Ipk**2 / m["e_v"]                          # cm³
        # DCR: gleiche Bauform, Strombelastbarkeit ~ Größe^(1/3)-Skalierung
        DCR = m["DCR_ref"] * (m["V_ref"] / V) ** (1 / 3) if V > 0 else 0.0
    r_flux = (dI / 2) / max(Ipk, 1e-12)                      # Wechselfluss / Spitzenfluss
    r_flux_ref = (m["r_ref"] / 2) / (1 + m["r_ref"] / 2)
    Pcore = m["Pv_ref"] * (fs / m["f_ref"]) ** m["alpha"] * (r_flux / r_flux_ref) ** m["beta"] * V
    Pcu = Irms**2 * DCR
    return dict(L=L, Ipk=Ipk, Irms=Irms, V=V, DCR=DCR, Pcu=Pcu, Pcore=Pcore, P=Pcu + Pcore)


def halfbridge_losses(UM, I, dI, D, fs, mos, t_dt=30e-9):
    """
    Verluste einer synchronen Halbbrücke (beide Schalter zusammen).

    I  : Mittelwert des Spulenstroms (Vorzeichen egal)   dI : Rippel (pp)
    Der 'aktive' Schalter schaltet beim Strom-Minimum ein (I_lo) und beim Maximum aus (I_hi).
    Ist I_lo < 0 und groß genug, wird der Schaltknoten in der Totzeit umgeladen -> ZVS.
    """
    I = abs(I)
    I_hi, I_lo = I + dI / 2, I - dI / 2
    Irms2 = I**2 + dI**2 / 12
    out = dict(cond=Irms2 * mos["Rds"], sw_on=0.0, sw_off=0.0, oss=0.0, rr=0.0, gate=0.0, dead=0.0, zvs=False)
    if D >= 0.999 or D <= 0.001:          # Seite taktet nicht: Schalter dauerhaft EIN
        out["P"] = out["cond"]
        return out
    # ZVS-Bedingung: negativer Strom lädt beide C_oss in der Totzeit um
    zvs = (I_lo < 0) and (abs(I_lo) * t_dt >= 2 * mos["Qoss"])
    out["zvs"] = bool(zvs)
    out["sw_off"] = 0.5 * UM * I_hi * mos["tf"] * fs
    if not zvs:
        out["sw_on"] = 0.5 * UM * max(I_lo, 0) * mos["tr"] * fs
        out["oss"] = mos["Qoss"] * UM * fs                  # C_oss beim harten Einschalten
        out["rr"] = mos["Qrr"] * UM * fs if I_lo > 0 else 0  # Body-Diode war leitend
    out["gate"] = 2 * mos["Qg"] * mos["Ugs"] * fs
    out["dead"] = mos["Vsd"] * (I_hi + max(I_lo, 0)) * t_dt * fs
    out["P"] = sum(out[k] for k in ("cond", "sw_on", "sw_off", "oss", "rr", "gate", "dead"))
    return out


# =============================================================================
# Zwischenkreisstrom
# =============================================================================
def icm_wave(DA, DB, IA, IB, dIA, dIB, phi_deg=0.0, n=4000):
    """
    Idealisierter Zwischenkreisstrom über eine Periode:
    i_CM = s_A·i_LA − s_B·i_LB  mit dreieckförmigen Spulenströmen.
    IA > 0 : Leistung fließt von A in den Zwischenkreis, IB > 0 : von C_M nach B.
    """
    th = (np.arange(n) + 0.5) / n
    def tri(theta, D, I, dI):
        # Strom steigt während s=0 für Seite A (Boost-Sicht) ... allgemein: Dreieck um I
        th_ = theta % 1.0
        up = th_ < D
        y = np.where(up, -dI / 2 + dI * th_ / max(D, 1e-9),
                     dI / 2 - dI * (th_ - D) / max(1 - D, 1e-9))
        return I + y
    sA = (th % 1.0) < DA
    thB = (th - phi_deg / 360) % 1.0
    sB = thB < DB
    # Seite A: während s_A=1 liegt u_A − U_M < 0 an L_A -> Strom fällt; daher Vorzeichen getauscht
    iLA = IA - (tri(th, DA, 0, dIA))
    iLB = tri(thB, DB, IB, dIB)
    return th, sA * iLA - sB * iLB


def icm_rms(*args, **kw):
    th, i = icm_wave(*args, **kw)
    return np.sqrt(np.mean(i**2))


def dUM_pp(DA, DB, IA, IB, dIA, dIB, CM, fs, phi_deg=0.0):
    """Spitze-Spitze-Spannungsrippel an C_M aus dem Integral von i_CM."""
    th, i = icm_wave(DA, DB, IA, IB, dIA, dIB, phi_deg)
    q = np.cumsum(i - i.mean()) / (len(i) * fs)
    return (q.max() - q.min()) / CM


def best_phase(DA, DB, IA, IB, dIA, dIB, n=73):
    phis = np.linspace(0, 360, n)
    r = np.array([icm_rms(DA, DB, IA, IB, dIA, dIB, p) for p in phis])
    return phis[np.argmin(r)], r.min(), phis, r


# =============================================================================
# Arbeitspunkt-Verluste des gesamten Wandlers
# =============================================================================
def operating_point(UA, UB, P, UM, fs, LA, LB, mos, CM_ESR=5e-3, C_ESR=5e-3, t_dt=30e-9, phi_deg=0.0,
                    with_breakdown=False, partA=None, partB=None):
    """
    Verluste und Wirkungsgrad für Leistungsfluss A -> B (P > 0) oder B -> A (P < 0).
    Iterativ: Eingangsleistung = P_out + Verluste.
    partA, partB: Katalogspulen (WE_PD); ohne Angabe gilt das Größenmodell.
    """
    Pout = abs(P)
    DA, DB = UA / UM, UB / UM
    loss = 0.0
    for _ in range(4):
        if P >= 0:
            IA, IB = (Pout + loss) / UA, Pout / UB
        else:
            IA, IB = Pout / UA, (Pout + loss) / UB
        dIA, dIB = ripple(UM, DA, LA, fs), ripple(UM, DB, LB, fs)
        hbA = halfbridge_losses(UM, IA, dIA, DA, fs, mos, t_dt)
        hbB = halfbridge_losses(UM, IB, dIB, DB, fs, mos, t_dt)
        indA, indB = inductor(LA, IA, dIA, fs, part=partA), inductor(LB, IB, dIB, fs, part=partB)
        sgn = 1 if P >= 0 else -1
        Icm = icm_rms(DA, DB, sgn * IA, sgn * IB, dIA, dIB, phi_deg)
        Pcap = Icm**2 * CM_ESR + (dIA**2 / 12 + dIB**2 / 12) * C_ESR
        loss = hbA["P"] + hbB["P"] + indA["P"] + indB["P"] + Pcap
    eta = Pout / (Pout + loss) if Pout > 0 else 0.0
    res = dict(eta=eta, Ploss=loss, IA=IA, IB=IB, dIA=dIA, dIB=dIB, DA=DA, DB=DB, Icm=Icm,
               hbA=hbA, hbB=hbB, indA=indA, indB=indB, Pcap=Pcap)
    if with_breakdown:
        res["breakdown"] = {
            "MOSFET Leiten": hbA["cond"] + hbB["cond"],
            "MOSFET Schalten": sum(h[k] for h in (hbA, hbB) for k in ("sw_on", "sw_off")),
            "C_oss + Q_rr": sum(h[k] for h in (hbA, hbB) for k in ("oss", "rr")),
            "Totzeit + Gate": sum(h[k] for h in (hbA, hbB) for k in ("dead", "gate")),
            "Spule Kupfer": indA["Pcu"] + indB["Pcu"],
            "Spule Kern": indA["Pcore"] + indB["Pcore"],
            "Kondensator-ESR": Pcap,
        }
    return res


# =============================================================================
# EMV: Spektrum eines Trapezsignals
# =============================================================================
def trapezoid_harmonics(U, D, fs, tr, n_max=20000):
    """Amplituden der Harmonischen eines Trapezsignals (Anstieg = Abfall = tr)."""
    n = np.arange(1, n_max + 1)
    T = 1 / fs
    c = 2 * U * D * np.abs(np.sinc(n * D)) * np.abs(np.sinc(n * tr / T))
    return n * fs, c


def trapezoid_envelope(f, U, D, fs, tr):
    """Hüllkurve: flach -> −20 dB/Dek ab 1/(πτ) -> −40 dB/Dek ab 1/(π·tr)."""
    tau = D / fs
    A0 = 2 * U * D
    f1, f2 = 1 / (np.pi * tau), 1 / (np.pi * tr)
    env = A0 * np.minimum(1, f1 / f) * np.minimum(1, f2 / f)
    return env, f1, f2


def dBuV(v):
    return 20 * np.log10(np.maximum(v, 1e-12) / 1e-6)


# =============================================================================
# Interleaving (Parallelschaltung von N Phasen)
# =============================================================================
def interleaved_ripple_factor(D, N):
    """Summenrippel von N versetzten Phasen relativ zum Rippel einer Phase bei gleichem L."""
    D = np.asarray(D, float)
    k = np.floor(N * D)
    num = (N * D - k) * (k + 1 - N * D)
    den = N * D * (1 - D)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, 0.0) * 1.0


# =============================================================================
# Geschaltete Simulation (gleiches Modell wie Notebook 01, Kap. 6)
# =============================================================================
def _matrices(sA, sB, p, G_last, G_iB):
    LA, LB, RL, CA, CM, CB = p["LA"], p["LB"], p["RL"], p["CA"], p["CM"], p["CB"]
    G_iA = 1 / p["RiA"]
    A = np.array([
        [-RL/LA, 0,       1/LA,     -sA/LA, 0],
        [0,      -RL/LB,  0,         sB/LB, -1/LB],
        [-1/CA,  0,      -G_iA/CA,   0,      0],
        [sA/CM, -sB/CM,   0,         0,      0],
        [0,      1/CB,    0,         0,     -(G_last + G_iB)/CB]])
    B = np.array([[0, 0], [0, 0], [G_iA/CA, 0], [0, 0], [0, G_iB/CB]])
    return A, B


def _disc(A, B, dt):
    n, m = B.shape
    M = np.zeros((n+m, n+m)); M[:n, :n] = A; M[:n, n:] = B
    E = expm(M * dt)
    return E[:n, :n], E[:n, n:]


def simulate(t_end, dA, dB, p, R_last=lambda t: 3.0, UqB=0.0, RiB=np.inf,
             x0=None, phase_B=0.0, steps_per_period=200):
    """Zustände x = [i_LA, i_LB, u_CA, u_M, u_CB]; dA/dB/R_last: Funktionen der Zeit."""
    Ts = 1 / p["fs"]; dt = Ts / steps_per_period
    N = int(round(t_end / dt))
    t = np.arange(N) * dt
    x = np.zeros(5) if x0 is None else np.array(x0, float)
    u = np.array([p["UqA"], UqB])
    G_iB = 0.0 if np.isinf(RiB) else 1 / RiB
    cache = {}
    X = np.empty((N, 5)); SA = np.empty(N); SB = np.empty(N)
    n_per = int(np.ceil(N / steps_per_period)) + 1
    tp = np.arange(n_per) * Ts
    dA_p = np.array([dA(tt) for tt in tp]); dB_p = np.array([dB(tt) for tt in tp])
    R_p = np.array([R_last(tt) for tt in tp])
    for n in range(N):
        k = n // steps_per_period
        ph = (n % steps_per_period + 0.5) / steps_per_period
        sA = 1 if ph < dA_p[k] else 0
        sB = 1 if ((ph - phase_B) % 1.0) < dB_p[k] else 0
        G = 0.0 if np.isinf(R_p[k]) else 1 / R_p[k]
        key = (sA, sB, G)
        if key not in cache:
            cache[key] = _disc(*_matrices(sA, sB, p, G, G_iB), dt)
        Ad, Bd = cache[key]
        X[n] = x; SA[n] = sA; SB[n] = sB
        x = Ad @ x + Bd @ u
    return dict(t=t, iLA=X[:, 0], iLB=X[:, 1], uCA=X[:, 2], uM=X[:, 3], uCB=X[:, 4],
                sA=SA, sB=SB, dt=dt, Ts=Ts, x_end=x)
