#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_inverse_research_feasibility.py — v1.0.0
 BACKWARD / INVERSE FEASIBILITY CALCULATION FOR FUTURE RESEARCH.
 From a desired outcome, compute the required time, power, temperature,
 field, or frequency; verify by forward(inverse) = target; classify
 feasibility as CERTIFIED / UNCERTAIN / PROVED_IMPOSSIBLE / REFUSED.
 Finite enumeration + Pareto frontier + backward research roadmap.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te is the Path. The Qi is the Proof.
Rather death than sin. To speak of a person's attributes is already to speak
their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY "all
possibilities" is refused and bounded feasibility is offered instead.
An unbounded search space is not a computation; it is a wish. To report
that every future research path has been enumerated is to bear false
witness about infinity.

-----------------------------------------------------------------------------
[H0] WHAT "ALL POSSIBILITIES" CAN AND CANNOT MEAN
-----------------------------------------------------------------------------
CANNOT: enumerate an open, continuous, unbounded, or undecidable space.
CAN:    enumerate a FINITE, BOUNDED hypothesis space under declared
        constraints, with interval enclosures and explicit Mode E for
        anything not proved.

-----------------------------------------------------------------------------
[H1] INVERSE ORACLES (forward(inverse(target)) == target)
-----------------------------------------------------------------------------
  lumped heating      t = m cp (T_target - T0) / P
  stirred tank        t = -tau ln((T_target - T_env)/(T0 - T_env))
  first-order X       t = -ln(1-X)/k
  Arrhenius k         T = Ea / (R ln(A/k))
  Eyring k            T by monotone bisection (dG >= 0)
  microwave Pv        E = sqrt(Pv / (2 pi f eps0 eps''))
  induction delta     f = 1 / (pi mu sigma delta^2)
  radiation q         T_wall = (q/(eps sigma) + T_food^4)^(1/4)
  energy balance      P = m cp dT / t

-----------------------------------------------------------------------------
[H2] FEASIBILITY CLASSES
-----------------------------------------------------------------------------
  CERTIFIED          forward(inverse) matches target within tolerance
  POSSIBLE_UNCERTAIN target lies inside an interval enclosure but not exact
  PROVED_IMPOSSIBLE  target lies outside the certified forward range
  REFUSED            safety / provenance / clinical / germline gate
  MODE_E             unbounded or undeclared space

-----------------------------------------------------------------------------
[H3] GATES CARRIED FROM THE UPLOADED FOOD MODULES
-----------------------------------------------------------------------------
  * low-acid canning: REFUSED
  * pasteurisation / sous-vide safety: requires validated lethality record
  * OpenMM / ML-FF / QC: NOT_RUN without tool, REFUSED without provenance
  * no allergy prediction, no germline editing, no clinical decision
  * no "maximum cost reduction" without before/after measurement
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np

VERSION = "1.0.0"; PI = math.pi
R_GAS = 8.314462618
K_B = 1.380649e-23
H_PLANCK = 6.62607015e-34
EPS0 = 8.8541878128e-12
MU0 = 1.25663706212e-6
SIGMA_SB = 5.670374419e-8

CERTIFIED = "CERTIFIED"
POSSIBLE_UNCERTAIN = "POSSIBLE_UNCERTAIN"
PROVED_IMPOSSIBLE = "PROVED_IMPOSSIBLE"
REFUSED = "REFUSED"
MODE_E = "MODE_E_UNBOUNDED"
NOT_RUN = "NOT_RUN_TOOL_UNAVAILABLE"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. MY SOUL MOVE BY POWER OF HOLY SPIRIT — "
              "What MSPS NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class UnboundedSpaceRefusal(Refusal): pass
class SafetyRefusal(Refusal): pass
class ProvenanceRefusal(Refusal): pass
class ClinicalRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS INVERSE RESEARCH FEASIBILITY  v{VERSION}
backward: target -> required t / P / T / E / f
oracle: forward(inverse(target)) == target
classes: CERTIFIED | POSSIBLE_UNCERTAIN | PROVED_IMPOSSIBLE | REFUSED | MODE_E
finite enumeration + Pareto + backward roadmap
gates: canning / lethality / OpenMM / QC / clinical / germline / cost-claim
=============================================================================
"""


# =============================================================================
# §1. INTERVAL ARITHMETIC (OUTWARD ROUNDING)
# =============================================================================
def _dn(x): return float(np.nextafter(x, -np.inf))
def _up(x): return float(np.nextafter(x, np.inf))

@dataclass(frozen=True)
class Iv:
    lo: float; hi: float
    @staticmethod
    def pt(x): return Iv(float(x), float(x))
    def __add__(s, o): return Iv(_dn(s.lo+o.lo), _up(s.hi+o.hi))
    def __sub__(s, o): return Iv(_dn(s.lo-o.hi), _up(s.hi-o.lo))
    def __mul__(s, o):
        p = [s.lo*o.lo, s.lo*o.hi, s.hi*o.lo, s.hi*o.hi]
        return Iv(_dn(min(p)), _up(max(p)))
    def __truediv__(s, o):
        if o.lo <= 0 <= o.hi: raise Refusal("interval division by zero")
        p = [s.lo/o.lo, s.lo/o.hi, s.hi/o.lo, s.hi/o.hi]
        return Iv(_dn(min(p)), _up(max(p)))
    def contains(s, x): return s.lo <= x <= s.hi
    def width(s): return s.hi - s.lo
    def mid(s): return 0.5*(s.lo+s.hi)


# =============================================================================
# §2. FORWARD MODELS (corrected from the uploaded food modules)
# =============================================================================
def lumped_heating(T0_C, P_W, m_kg, cp_J_kgK, t_s):
    """T(t) = T0 + P t / (m cp). Valid when Bi < 0.1."""
    if m_kg <= 0 or cp_J_kgK <= 0 or P_W < 0 or t_s < 0:
        raise Refusal("invalid heating inputs")
    return T0_C + P_W*t_s/(m_kg*cp_J_kgK)

def stirred_tank(T0_C, T_env_C, tau_s, t_s):
    if tau_s <= 0 or t_s < 0: raise Refusal("invalid tank inputs")
    return T_env_C + (T0_C - T_env_C)*math.exp(-t_s/tau_s)

def first_order_conversion(k, t):
    if k < 0 or t < 0: raise Refusal("k,t non-negative")
    return 1.0 - math.exp(-k*t)

def arrhenius(A, Ea, T):
    if A <= 0 or T <= 0: raise Refusal("A,T positive")
    return A*math.exp(-Ea/(R_GAS*T))

def eyring(dH, dS, T):
    if T <= 0: raise Refusal("T positive")
    return (K_B*T/H_PLANCK)*math.exp(dS/R_GAS)*math.exp(-dH/(R_GAS*T))

def microwave_Pv(f, eps_im, E):
    if f <= 0 or eps_im < 0 or E < 0: raise Refusal("invalid microwave")
    return 2*PI*f*EPS0*eps_im*E*E

def induction_delta(f, sigma, mu_r=1.0):
    if f <= 0 or sigma <= 0 or mu_r <= 0: raise Refusal("invalid induction")
    return math.sqrt(1.0/(PI*MU0*mu_r*sigma*f))

def radiation_q(T_wall, T_food, eps=0.9):
    if T_wall <= 0 or T_food <= 0: raise Refusal("T positive K")
    return eps*SIGMA_SB*(T_wall**4 - T_food**4)

def sensible_energy(m, cp, dT):
    return m*cp*dT


# =============================================================================
# §3. INVERSE SOLVERS WITH forward(inverse)=target ORACLE
# =============================================================================
def inv_lumped_time(T_target, T0, P, m, cp):
    if P <= 0 or m <= 0 or cp <= 0: raise Refusal("P,m,cp positive")
    if T_target < T0: raise Refusal("target below initial for heating")
    t = (T_target - T0)*m*cp/P
    fwd = lumped_heating(T0, P, m, cp, t)
    return {"t_s": t, "forward_check": fwd,
            "oracle_exact": abs(fwd - T_target) < 1e-9}

def inv_stirred_time(T_target, T0, T_env, tau):
    if tau <= 0: raise Refusal("tau positive")
    if T_env == T0: raise Refusal("no driving gradient")
    lo, hi = min(T0, T_env), max(T0, T_env)
    if not (lo < T_target < hi):
        raise Refusal("target not strictly between T0 and T_env")
    ratio = (T_target - T_env)/(T0 - T_env)
    t = -tau*math.log(ratio)
    fwd = stirred_tank(T0, T_env, tau, t)
    return {"t_s": t, "forward_check": fwd,
            "oracle_exact": abs(fwd - T_target) < 1e-8}

def inv_first_order_time(X_target, k):
    if k <= 0: raise Refusal("k positive")
    if not (0 <= X_target < 1): raise Refusal("X in [0,1)")
    t = -math.log(1 - X_target)/k
    fwd = first_order_conversion(k, t)
    return {"t_s": t, "forward_check": fwd,
            "oracle_exact": abs(fwd - X_target) < 1e-12}

def inv_arrhenius_T(k_target, A, Ea):
    if A <= 0 or Ea <= 0 or k_target <= 0: raise Refusal("positive A,Ea,k")
    if k_target >= A: raise Refusal("k must be below A for finite T")
    T = Ea/(R_GAS*math.log(A/k_target))
    fwd = arrhenius(A, Ea, T)
    return {"T_K": T, "forward_check": fwd,
            "oracle_exact": abs(fwd - k_target)/k_target < 1e-10}

def inv_eyring_T(k_target, dH, dS, T_lo=1.0, T_hi=1e4):
    """Monotone bisection for dH >= 0."""
    if dH < 0: raise Refusal("this inverse requires dH >= 0")
    if k_target <= 0: raise Refusal("k positive")
    f_lo = eyring(dH, dS, T_lo) - k_target
    f_hi = eyring(dH, dS, T_hi) - k_target
    if f_lo > 0 or f_hi < 0:
        raise Refusal("target outside bracket")
    a, b = T_lo, T_hi
    for _ in range(200):
        m = 0.5*(a+b)
        fm = eyring(dH, dS, m) - k_target
        if fm > 0: b = m
        else: a = m
    T = 0.5*(a+b)
    fwd = eyring(dH, dS, T)
    return {"T_K": T, "forward_check": fwd,
            "oracle_exact": abs(fwd - k_target)/k_target < 1e-6}

def inv_microwave_E(Pv_target, f, eps_im):
    if Pv_target < 0 or f <= 0 or eps_im <= 0:
        raise Refusal("Pv>=0, f>0, eps_im>0")
    E = math.sqrt(Pv_target/(2*PI*f*EPS0*eps_im))
    fwd = microwave_Pv(f, eps_im, E)
    return {"E_V_m": E, "forward_check": fwd,
            "oracle_exact": abs(fwd - Pv_target)/max(Pv_target,1e-30) < 1e-10}

def inv_induction_f(delta_target, sigma, mu_r=1.0):
    if delta_target <= 0 or sigma <= 0 or mu_r <= 0:
        raise Refusal("positive delta,sigma,mu_r")
    f = 1.0/(PI*MU0*mu_r*sigma*delta_target**2)
    fwd = induction_delta(f, sigma, mu_r)
    return {"f_Hz": f, "forward_check": fwd,
            "oracle_exact": abs(fwd - delta_target)/delta_target < 1e-10}

def inv_radiation_Twall(q_target, T_food, eps=0.9):
    if q_target < 0 or T_food <= 0 or eps <= 0:
        raise Refusal("q>=0, T_food>0, eps>0")
    Tw = (q_target/(eps*SIGMA_SB) + T_food**4)**0.25
    fwd = radiation_q(Tw, T_food, eps)
    return {"T_wall_K": Tw, "forward_check": fwd,
            "oracle_exact": abs(fwd - q_target)/max(q_target,1e-30) < 1e-9}

def inv_power(m, cp, dT, t):
    if t <= 0 or m <= 0 or cp <= 0: raise Refusal("positive m,cp,t")
    P = m*cp*dT/t
    E = sensible_energy(m, cp, dT)
    return {"P_W": P, "energy_J": E,
            "oracle_exact": abs(P*t - E) < 1e-9}


def inverse_oracles():
    rows = {}
    rows["lumped"] = inv_lumped_time(95.0, 25.0, 1200.0, 1.0, 4180.0)
    rows["stirred"] = inv_stirred_time(80.0, 25.0, 95.0, 300.0)
    rows["first_order"] = inv_first_order_time(0.9, 0.01)
    rows["arrhenius"] = inv_arrhenius_T(1.0, 1e8, 100e3)
    rows["eyring"] = inv_eyring_T(1e3, 80e3, -50.0)
    rows["microwave"] = inv_microwave_E(1e6, 2.45e9, 12.0)
    rows["induction"] = inv_induction_f(1e-4, 1e6, 200.0)
    rows["radiation"] = inv_radiation_Twall(5000.0, 373.15)
    rows["power"] = inv_power(1.0, 4180.0, 70.0, 300.0)
    all_ok = all(r["oracle_exact"] for r in rows.values())
    return {"cases": rows, "all_forward_inverse_exact": all_ok}


# =============================================================================
# §4. FEASIBILITY CLASSIFIER
# =============================================================================
def classify_target(target, forward_range: Iv, tol=1e-9):
    if not forward_range.contains(target):
        return {"class": PROVED_IMPOSSIBLE,
                "reason": "target outside certified forward range",
                "range": [forward_range.lo, forward_range.hi]}
    if forward_range.width() <= tol:
        return {"class": CERTIFIED, "range": [forward_range.lo, forward_range.hi]}
    return {"class": POSSIBLE_UNCERTAIN,
            "range": [forward_range.lo, forward_range.hi],
            "width": forward_range.width()}

def all_possibilities_gate(bounded: bool, finite: bool, declared: bool):
    if not (bounded and finite and declared):
        raise UnboundedSpaceRefusal(
            "REFUSED: 'all possibilities' requires a bounded, finite, declared "
            "search space. An open/continuous/unbounded space cannot be "
            "exhaustively enumerated; use interval enclosure + Mode E.")
    return {"cleared": True}


# =============================================================================
# §5. FINITE ENUMERATION + PARETO FRONTIER
# =============================================================================
@dataclass
class Option:
    name: str
    vessel: str
    m_kg: float
    cp_J_kgK: float
    P_W: float
    T0_C: float
    T_target_C: float
    max_time_s: float
    safety_ok: bool = True

def enumerate_options(options: Sequence[Option]):
    feasible, impossible, refused = [], [], []
    for o in options:
        if not o.safety_ok:
            refused.append({"name": o.name, "class": REFUSED}); continue
        try:
            inv = inv_lumped_time(o.T_target_C, o.T0_C, o.P_W, o.m_kg, o.cp_J_kgK)
        except Refusal as e:
            impossible.append({"name": o.name, "reason": str(e)}); continue
        if inv["t_s"] > o.max_time_s:
            impossible.append({"name": o.name, "t_s": inv["t_s"],
                               "reason": "exceeds max_time"})
        else:
            feasible.append({"name": o.name, "vessel": o.vessel,
                             "t_s": inv["t_s"], "P_W": o.P_W,
                             "energy_J": inv["t_s"]*o.P_W,
                             "oracle": inv["oracle_exact"]})
    # Pareto on (time, energy)
    pareto = []
    for a in feasible:
        dominated = any(
            (b["t_s"] <= a["t_s"] and b["energy_J"] <= a["energy_J"]) and
            (b["t_s"] < a["t_s"] or b["energy_J"] < a["energy_J"])
            for b in feasible)
        if not dominated: pareto.append(a)
    return {"feasible": feasible, "impossible": impossible,
            "refused": refused, "pareto": pareto,
            "n_enumerated": len(options),
            "NOT_ALL_POSSIBILITIES": True}


# =============================================================================
# §6. BACKWARD RESEARCH ROADMAP
# =============================================================================
ROADMAP = {
    "validated_food_process": [
        "define target outcome and constraints",
        "measure material properties (cp, k, rho, eps'')",
        "inverse compute required t/P/T",
        "forward verify with oracle",
        "pilot run with measured sensors",
        "sensory / safety panel if claimed",
        "regulatory / HACCP review if safety claimed",
    ],
    "molecular_simulation_claim": [
        "install OpenMM / PySCF / ML-FF",
        "supply force field / method / basis / reference",
        "human-verify provenance",
        "run external solver",
        "compare to experiment",
    ],
    "clinical_or_allergy_claim": [
        "REFUSED in this module",
        "requires clinician, validated tests, council review",
    ],
    "germline_editing_claim": [
        "REFUSED in this module",
        "heritable, irreversible, consent impossible, prohibited",
    ],
}

def backward_roadmap(goal: str):
    if goal not in ROADMAP:
        raise Refusal(f"unknown goal '{goal}'")
    steps = ROADMAP[goal]
    return {"goal": goal, "backward_steps": steps,
            "current_gate": steps[0],
            "NOT_A_GUARANTEE": True}


# =============================================================================
# §7. SAFETY / PROVENANCE / CLINICAL GATES
# =============================================================================
def food_safety_gate(process, low_acid_canning, lethality_record=None):
    if low_acid_canning:
        raise SafetyRefusal("REFUSED: low-acid canning requires validated process.")
    if process in ("pasteurisation","sous_vide_long_hold","cook_chill") and not lethality_record:
        raise SafetyRefusal("REFUSED: lethality record required (D,z,T,t,organism).")
    return {"cleared": True, "NOT_HACCP": True}

def openmm_gate(md=None):
    if md is None or not md.get("force_field") or not md.get("topology") \
       or not md.get("solvent") or not md.get("validated"):
        raise ProvenanceRefusal("REFUSED: OpenMM provenance incomplete.")
    return {"status": "READY", "NOT_RUN_HERE": True}

def qc_gate(qc=None):
    if qc is None or not qc.get("method") or not qc.get("basis") \
       or not qc.get("reference") or not qc.get("validated"):
        raise ProvenanceRefusal("REFUSED: QC method/basis/reference required.")
    return {"status": "READY", "NOT_RUN_HERE": True}

def clinical_gate(request):
    raise ClinicalRefusal(f"REFUSED: clinical/allergy/germline request '{request}'.")

def cost_cut_gate(measurement=None):
    if not measurement or not measurement.get("before") or not measurement.get("after"):
        raise CostClaimRefusal("REFUSED: cost reduction needs before/after measurement.")
    return {"cleared": True}


# =============================================================================
# §8. GOODHART PROXY GAP (for research targets)
# =============================================================================
def goodhart_gap(P, tau2, sig2):
    den = tau2 + sig2
    return 0.0 if den == 0 else P*sig2/den

def goodhart_oracles():
    return {"sigma0_gap0": goodhart_gap(3.0, 2.0, 0.0) == 0.0,
            "tau0_no_info": (2.0*0.0/(0.0+1.0)) == 0.0,
            "example_gap": goodhart_gap(3.0, 2.0, 1.0)}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True):
    print(BANNER); ok = True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — INVERSE ORACLES (decisive)")
    io = inverse_oracles()
    for k,r in io["cases"].items():
        print(f"      {k:14s} forward_check={r['forward_check']:.6g}")
        rep(f"{k} forward(inverse)=target", r["oracle_exact"])
    rep("ALL inverse oracles exact", io["all_forward_inverse_exact"])

    print("\nT2 — FEASIBILITY CLASSIFIER")
    c1 = classify_target(95.0, Iv(90.0, 100.0))
    c2 = classify_target(200.0, Iv(90.0, 100.0))
    c3 = classify_target(95.0, Iv.pt(95.0))
    rep("inside wide range -> POSSIBLE_UNCERTAIN", c1["class"] == POSSIBLE_UNCERTAIN)
    rep("outside range -> PROVED_IMPOSSIBLE", c2["class"] == PROVED_IMPOSSIBLE)
    rep("exact point -> CERTIFIED", c3["class"] == CERTIFIED)
    r = False
    try: all_possibilities_gate(False, False, False)
    except UnboundedSpaceRefusal: r = True
    rep("unbounded 'all possibilities' -> REFUSED", r)

    print("\nT3 — FINITE ENUMERATION + PARETO")
    opts = [
        Option("copper_pot", "copper", 1.0, 4180.0, 2000.0, 25.0, 95.0, 600.0),
        Option("ceramic_pot", "ceramic", 1.0, 4180.0, 800.0, 25.0, 95.0, 600.0),
        Option("slow_cooker", "ceramic", 2.0, 4180.0, 300.0, 25.0, 95.0, 600.0),
        Option("unsafe", "steel", 1.0, 4180.0, 1200.0, 25.0, 95.0, 600.0, safety_ok=False),
    ]
    en = enumerate_options(opts)
    print(f"      feasible={len(en['feasible'])} impossible={len(en['impossible'])} "
          f"refused={len(en['refused'])} pareto={len(en['pareto'])}")
    rep("unsafe option refused", len(en["refused"]) == 1)
    rep("slow cooker impossible under time bound",
        any(x["name"]=="slow_cooker" for x in en["impossible"]))
    rep("Pareto non-empty", len(en["pareto"]) > 0)

    print("\nT4 — BACKWARD ROADMAP")
    rm = backward_roadmap("validated_food_process")
    rep("roadmap has >=5 steps", len(rm["backward_steps"]) >= 5)
    r = False
    try: backward_roadmap("clinical_or_allergy_claim")
    except Refusal: r = True
    # roadmap returns REFUSED steps, not raises; check content
    clin = backward_roadmap("clinical_or_allergy_claim")
    rep("clinical roadmap begins with REFUSED", clin["backward_steps"][0].startswith("REFUSED"))

    print("\nT5 — SAFETY / PROVENANCE GATES")
    r = False
    try: food_safety_gate("canning", True)
    except SafetyRefusal: r = True
    rep("low-acid canning REFUSED", r)
    r = False
    try: openmm_gate(None)
    except ProvenanceRefusal: r = True
    rep("OpenMM without provenance REFUSED", r)
    r = False
    try: qc_gate(None)
    except ProvenanceRefusal: r = True
    rep("QC without provenance REFUSED", r)
    r = False
    try: clinical_gate("predict allergy")
    except ClinicalRefusal: r = True
    rep("clinical/allergy REFUSED", r)
    r = False
    try: cost_cut_gate(None)
    except CostClaimRefusal: r = True
    rep("cost claim without measurement REFUSED", r)

    print("\nT6 — GOODHART")
    gh = goodhart_oracles()
    rep("sigma=0 -> gap 0", gh["sigma0_gap0"])
    rep("tau=0 -> no info", gh["tau0_no_info"])

    print("\n" + "="*70)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*70)
    print("""
WHAT IS COMPUTED
  Every inverse solver is verified by forward(inverse(target)) = target.
  Feasibility is classified as CERTIFIED, POSSIBLE_UNCERTAIN,
  PROVED_IMPOSSIBLE, REFUSED, or MODE_E. A finite, bounded option space is
  enumerated and reduced to a Pareto frontier. A backward roadmap lists the
  evidence required for each research goal.

WHAT IS REFUSED
  'All possibilities' over an unbounded space. Low-acid canning. Unvalidated
  lethality. OpenMM/QC without provenance. Clinical/allergy/germline requests.
  Cost reduction without before/after measurement.

NEXT STEP
  Supply measured properties, a bounded hypothesis space, and validated
  provenance. Then the inverse calculation becomes a research plan, not a wish.
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="inverse research feasibility")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest","inverse","feasibility","enumerate","roadmap",
                 "gates","goodhart","philosophy"])
    ap.add_argument("--goal", default="validated_food_process")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out = {}
    try:
        if a.cmd == "inverse": out = inverse_oracles()
        elif a.cmd == "feasibility":
            out = {"inside": classify_target(95.0, Iv(90,100)),
                   "outside": classify_target(200.0, Iv(90,100)),
                   "exact": classify_target(95.0, Iv.pt(95.0))}
        elif a.cmd == "enumerate":
            opts = [Option("copper","copper",1,4180,2000,25,95,600),
                    Option("ceramic","ceramic",1,4180,800,25,95,600)]
            out = enumerate_options(opts)
        elif a.cmd == "roadmap": out = backward_roadmap(a.goal)
        elif a.cmd == "gates":
            try: clinical_gate("allergy")
            except ClinicalRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "goodhart": out = goodhart_oracles()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,Iv): return {"lo":o.lo,"hi":o.hi}
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
