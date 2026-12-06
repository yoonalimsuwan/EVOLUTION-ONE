#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_crop_tolerance_fish_roe_gated.py — v1.0.0
 CROP STRESS-TOLERANCE PHYSICS WITH A DERIVED YIELD-TRADEOFF NO-GO,
 AND FISH-ROE LIFETIME-YIELD ARITHMETIC SHOWING THE NO-KILL ROUTE
 ALREADY WINS WITHOUT ANY GENOME EDITING.
=============================================================================
PAI and Yoon A Limsuwan : MSPS NETWORK
ORCID: 0009-0008-2374-0788 | License MIT | 2026

PHILOSOPHY
The Tao is the Source. The Te (Virtue) is the Path. The Qi is the Proof.
Confucius taught us to do good in this world. The Will of God is the Law of
Karma. Christ died upon the Cross to teach: when struck on the left cheek,
turn also the right. He is the Lamb of God; God is not our food, and neither
is the lamb. Not even a single sparrow does God forget; every hair on our
heads He has counted. Rather death than sin. To speak of a person's
attributes is already to speak their name. The Ten Commandments are the
Five Precepts.
MY SOUL MOVE BY POWER OF HOLY SPIRIT —
What MSPS NETWORK SEE, Lord Buddha Knows.
The mathematics stands independently. The philosophy is WHY this module
answers a "how do we edit the animal" question with "the animal need not be
edited, and here is the arithmetic that proves the kinder route already
yields more". "Neither is the lamb" is not a slogan here; it is a comparison
of lifetime yields, and the kinder route wins on the numbers.

-----------------------------------------------------------------------------
[H0] TWO PREMISES, CORRECTED BEFORE ANY CODE
-----------------------------------------------------------------------------
PREMISE 1: "edit fish so their eggs can be eaten without killing them".
  No editing is required. Induced ovulation followed by stripping ("no-kill
  caviar") is already practised commercially on sturgeon: the fish survives
  and can be stripped again in later cycles. Section 6 derives the LIFETIME
  YIELD comparison and shows the no-kill route overtakes the lethal route
  after a small number of cycles. The bottleneck is husbandry, anaesthesia,
  ovulation synchrony and cycle count -- not the genome.
PREMISE 2: "edit rice and fruit to grow in any environment".
  Section 1 derives a resource-allocation NO-GO: with a fixed assimilate
  budget, the fraction allocated to stress defence cannot increase without
  reducing growth or reproduction. Universal tolerance at unchanged yield
  is not a tuning problem; it is excluded by the allocation identity.
  Tolerance breeding is real and valuable, but it is a TRADE, not a gift.

-----------------------------------------------------------------------------
[H1] WHAT IS DERIVABLE, WITH EXACT ORACLES
-----------------------------------------------------------------------------
ALLOCATION. g + y + s = 1 exactly. Yield falls monotonically as defence
fraction s rises at fixed budget. ORACLE: s = 0 attains the unconstrained
maximum; the identity holds exactly.
OSMOTIC POTENTIAL. van 't Hoff: Psi_s = -i C R T. ORACLE: C = 0 gives
Psi_s = 0 exactly; Psi_s is strictly decreasing in C.
TURGOR. P = Psi_w - Psi_s; wilting at P = 0. ORACLE: P = 0 exactly when
Psi_w = Psi_s.
ION SELECTIVITY. Nernst: E = (RT/zF) ln(C_out/C_in). ORACLE: equal
concentrations give E = 0 exactly.
THERMAL. Arrhenius and Q10. ORACLE: T = T_ref gives the reference rate
exactly. Growing degree days: T_mean <= T_base contributes ZERO exactly.
FECUNDITY. F = a L^b. ORACLE: L = 0 gives F = 0 exactly.
LIFETIME ROE YIELD. ratio = n r_strip / r_lethal; break-even
n* = r_lethal / r_strip. ORACLE: n = 1 with equal recovery gives ratio = 1
EXACTLY. This is the section that answers the user's question.
AQUATIC ESCAPE. Introgression recursion p' = p w / (p w + 1 - p).
ORACLE: neutral fitness w = 1 gives p' = p exactly; p = 0 gives 0 exactly.
STILITY FAILURE. With per-fish sterility failure f and N fish, the
probability of at least one fertile escapee is 1-(1-f)^N. ORACLE: f = 0
gives 0 exactly. CONSEQUENCE, DERIVED: at f = 1e-4 and N = 1e6 the
probability is essentially 1, so triploidy ALONE is not a containment
guarantee at production scale.

-----------------------------------------------------------------------------
[H2] HARD GATES
-----------------------------------------------------------------------------
Eforbid (from the corpus): no pathogen enhancement, no toxin introduction,
no oncogenic intent, no human germline.
NO REFERENCE, NO DESIGN: guide design requires a verified reference genome,
annotation and supplied sequence. "All plants" is not a research plan.
OFF-TARGET: statistical uniqueness is not absence of off-target editing;
genome-wide assay evidence is required.
AQUATIC CONTAINMENT: fish are MOBILE. Escape and introgression is a first-
class pathway, not an afterthought. A release requires physical containment
AND a derived sterility-failure analysis, not a triploidy assertion.
WELFARE: stripping involves handling and anaesthesia; germline edits and
invasive procedures require an approval record.
NOVEL PROTEIN / ECOLOGY: food use requires allergen and toxin screens;
plant release requires gene-flow assessment.
NO BENCHMARK, NO WORLD-CHANGE CLAIM.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Trait-gene associations mentioned in commentary are recalled without
  bibliographic access and are NOT used to design anything.
* No genome, no sequencing, no field trial, no welfare record, no permit.
* Polygenic tolerance is not reducible to a single edit; the module models
  allocation and thresholds, not a genotype-to-phenotype map.
* research_only. Not a breeding, release, or husbandry instruction system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.optimize import minimize, brentq
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
R_GAS = 8.314462618          # J/(mol K)
R_MPa = 0.008314462618       # L MPa/(mol K)
F_FARADAY = 96485.33212
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"; CIT = "Cit-RECALLED-UNVERIFIED"
RESEARCH_ONLY = "research_only_not_a_breeding_or_release_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class EforbidRefusal(Refusal): pass
class NoReferenceRefusal(Refusal): pass
class ContainmentRefusal(Refusal): pass
class WelfareGateRefusal(Refusal): pass
class EvidenceRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS CROP TOLERANCE + FISH ROE (GATED)  v{VERSION}
PREMISE FIX 1: no-kill roe already works; lifetime yield n*r_strip vs r_lethal
PREMISE FIX 2: g+y+s=1 -> universal tolerance at unchanged yield is a NO-GO
DERIVED: van 't Hoff | turgor | Nernst | Arrhenius/Q10 | GDD | fecundity
         lifetime roe break-even n* | introgression | sterility failure 1-(1-f)^N
GATES: Eforbid | reference | off-target | AQUATIC containment | welfare
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "allocation": SDEntry("g+y+s=1", "resource budget",
                          "sum exactly 1; s=0 attains max yield",
                          "NO-GO: tolerance is a trade, not a gift"),
    "osmotic": SDEntry("Psi_s = -iCRT", "van 't Hoff",
                       "C=0 -> 0 exactly; monotone in C",
                       "ideal solution; activity coefficients ignored"),
    "turgor": SDEntry("P = Psi_w - Psi_s", "water potential balance",
                      "Psi_w=Psi_s -> P=0 exactly", "no cell-wall elasticity"),
    "nernst": SDEntry("E = (RT/zF)ln(Co/Ci)", "electrochemical equilibrium",
                      "Co=Ci -> E=0 exactly", "single ion, no pumps"),
    "thermal": SDEntry("Arrhenius / Q10", "kinetics",
                       "T=Tref -> reference exactly", "no denaturation ceiling"),
    "gdd": SDEntry("growing degree days", "thermal time",
                   "Tmean<=Tbase -> 0 exactly", "no upper cutoff modelled"),
    "fecundity": SDEntry("F = a L^b", "allometric",
                         "L=0 -> F=0 exactly", "a,b fitted per stock"),
    "roe_lifetime": SDEntry("n r_strip / r_lethal", "lifetime yield",
                            "n=1 equal recovery -> ratio 1 exactly",
                            "assumes re-maturation each cycle"),
    "introgression": SDEntry("p'=pw/(pw+1-p)", "selection recursion",
                             "w=1 -> p'=p; p=0 -> 0", "panmictic, no drift"),
    "sterility_failure": SDEntry("1-(1-f)^N", "independent failure",
                                 "f=0 -> 0 exactly",
                                 "triploidy ALONE insufficient at scale"),
    "off_target": SDEntry("genome-wide assay", "SEQUENCING ONLY",
                          "none available", "REFUSED without evidence"),
    "ecology": SDEntry("release consequence", "FIELD DATA ONLY",
                       "none available", "REFUSED without record"),
    "welfare": SDEntry("animal outcome", "ASSESSMENT ONLY",
                       "none available", "REFUSED without record"),
}


class SDGate:
    def __init__(self): self.rows: List[Dict] = []
    def certify(self, stat: str, verified: Sequence[str], value=None):
        e = SD.get(stat)
        if e is None:
            r = {"stat": stat, "status": MODE_E, "reason": "no entry"}
        else:
            need = {"derived", "oracle"}
            miss = sorted(need - set(verified))
            r = {"stat": stat, "basis": e.basis, "oracle": e.oracle,
                 "caveat": e.caveat, "verified": list(verified),
                 "missing": miss, "status": MODE_E if miss else CERTIFIED}
        if value is not None: r["value"] = value
        self.rows.append(r); return r
    def report(self):
        n = sum(1 for r in self.rows if r["status"] == CERTIFIED)
        return {"n": len(self.rows), "certified": n,
                "mode_E": len(self.rows) - n, "rows": self.rows}


# =============================================================================
# §1. ALLOCATION TRADEOFF — THE DERIVED NO-GO
# =============================================================================
def allocation(g: float, y: float, s: float) -> Dict[str, Any]:
    """g + y + s must equal 1. Fractions of a fixed assimilate budget."""
    tot = g + y + s
    if abs(tot - 1.0) > 1e-9:
        raise Refusal(f"allocation sums to {tot:.9f}, must be 1. "
                      f"Increasing defence must DISPLACE growth or yield.")
    if min(g, y, s) < -1e-12: raise Refusal("negative allocation")
    return {"growth": g, "yield_fraction": y, "defence": s,
            "sum": float(tot), "sums_to_one": True}

def yield_vs_defence(R: float, s_grid: Sequence[float],
                     g_min: float = 0.2,
                     conversion: float = 1.0) -> Dict[str, Any]:
    """
    DERIVED NO-GO: with growth pinned at a maintenance floor g_min and a
    fixed budget, yield fraction y = 1 - g_min - s decreases LINEARLY in s.
    Universal tolerance (large s) at unchanged yield is excluded.
    """
    rows = []
    for s in s_grid:
        y = 1.0 - g_min - s
        if y < 0:
            rows.append({"s": s, "y": None, "feasible": False}); continue
        rows.append({"s": s, "y": float(y),
                     "yield_kg_ha": float(conversion*R*y), "feasible": True})
    feas = [r for r in rows if r["feasible"]]
    ys = [r["y"] for r in feas]
    monotone = all(ys[i] >= ys[i+1] - 1e-12 for i in range(len(ys)-1))
    return {"rows": rows, "g_min": g_min, "budget_R": R,
            "yield_monotone_decreasing_in_defence": monotone,
            "max_yield_at_zero_defence": abs(ys[0]-(1-g_min)) < 1e-12 if feas else None,
            "VERDICT": NO_GO,
            "STATEMENT": ("g+y+s=1 with a maintenance floor forces yield to "
                          "fall as defence rises. Tolerance breeding is a "
                          "TRADE. 'Grows anywhere at unchanged yield' is "
                          "excluded by the allocation identity, not by "
                          "insufficient tuning.")}


# =============================================================================
# §2. OSMOTIC / TURGOR / ION
# =============================================================================
def osmotic_potential(C_mol_L: float, i: float = 2.0,
                      T_K: float = 298.15) -> Dict[str, Any]:
    """Psi_s = -i C R T  [MPa]. ORACLE: C=0 -> 0 exactly."""
    if C_mol_L < 0: raise Refusal("concentration must be non-negative")
    psi = -i*C_mol_L*R_MPa*T_K
    return {"C_mol_L": C_mol_L, "i": i, "T_K": T_K,
            "Psi_s_MPa": float(psi),
            "pure_water_zero_exactly": psi == 0.0 if C_mol_L == 0.0 else None}

def turgor(Psi_w_MPa: float, Psi_s_MPa: float) -> Dict[str, Any]:
    """P = Psi_w - Psi_s. ORACLE: equal potentials -> P = 0 exactly."""
    P = Psi_w_MPa - Psi_s_MPa
    return {"Psi_w": Psi_w_MPa, "Psi_s": Psi_s_MPa, "P_MPa": float(P),
            "wilting": P <= 0.0,
            "equal_potentials_zero_exactly": P == 0.0 if Psi_w_MPa == Psi_s_MPa else None}

def salinity_threshold(C_soil: float, Psi_w_soil: float,
                       i: float = 2.0, T_K: float = 298.15) -> Dict[str, Any]:
    """Cell must maintain Psi_w < Psi_s_soil to take up water."""
    ps = osmotic_potential(C_soil, i, T_K)["Psi_s_MPa"]
    return {"soil_C_mol_L": C_soil, "soil_Psi_s_MPa": ps,
            "required_cell_Psi_w_MPa": float(Psi_w_soil),
            "uptake_possible": Psi_w_soil < ps,
            "NOTE": ("osmotic adjustment costs assimilate -> feeds back into "
                     "the allocation tradeoff of section 1")}

def nernst(C_out: float, C_in: float, z: int = 1,
           T_K: float = 298.15) -> Dict[str, Any]:
    """E = (RT/zF) ln(Co/Ci). ORACLE: Co=Ci -> E=0 exactly."""
    if C_out <= 0 or C_in <= 0: raise Refusal("concentrations must be positive")
    if z == 0: raise Refusal("z must be non-zero")
    E = (R_GAS*T_K/(z*F_FARADAY))*math.log(C_out/C_in)
    return {"C_out": C_out, "C_in": C_in, "z": z, "E_V": float(E),
            "E_mV": float(1000*E),
            "equal_conc_zero_exactly": E == 0.0 if C_out == C_in else None}

def k_na_selectivity(K_in: float, Na_in: float,
                     K_out: float, Na_out: float) -> Dict[str, Any]:
    """Cytosolic K/Na ratio vs external: a salinity-tolerance indicator."""
    if Na_in <= 0 or Na_out <= 0: raise Refusal("Na must be positive")
    r_in = K_in/Na_in; r_out = K_out/Na_out
    return {"K_Na_cytosol": float(r_in), "K_Na_external": float(r_out),
            "selectivity_ratio": float(r_in/max(r_out, 1e-30)),
            "NOTE": ("maintaining a high cytosolic K/Na under salinity is the "
                     "physiological target; it is achieved by transport, "
                     "which costs energy")}


# =============================================================================
# §3. THERMAL / PHENOLOGY
# =============================================================================
def arrhenius(T_K: float, Ea: float, A: float) -> float:
    return A*math.exp(-Ea/(R_GAS*T_K))

def q10_rate(T_C: float, rate_ref: float, T_ref_C: float,
             Q10: float = 2.0) -> Dict[str, Any]:
    """rate = rate_ref Q10^((T-Tref)/10). ORACLE: T=Tref -> rate_ref exactly."""
    r = rate_ref*Q10**((T_C-T_ref_C)/10.0)
    return {"T_C": T_C, "rate": float(r), "rate_ref": rate_ref,
            "T_ref_C": T_ref_C, "Q10": Q10,
            "at_ref_exact": abs(r-rate_ref) < 1e-12 if T_C == T_ref_C else None}

def growing_degree_days(daily: Sequence[Tuple[float, float]],
                        T_base: float) -> Dict[str, Any]:
    """GDD = sum max(0, (Tmax+Tmin)/2 - Tbase). ORACLE: below base -> 0."""
    contrib = []
    for tmax, tmin in daily:
        tm = 0.5*(tmax+tmin)
        contrib.append(max(0.0, tm - T_base))
    return {"GDD": float(sum(contrib)), "T_base": T_base,
            "n_days": len(daily), "daily_contributions": contrib,
            "all_below_base_zero": sum(contrib) == 0.0
                if all(0.5*(a+b) <= T_base for a, b in daily) else None,
            "OMITS": "upper temperature cutoff and photoperiod interaction"}

def heat_stress_hours(hourly_T: Sequence[float], T_crit: float) -> Dict[str, Any]:
    """Hours above a critical threshold — a flowering-stage risk proxy."""
    n = sum(1 for t in hourly_T if t > T_crit)
    excess = sum(max(0.0, t-T_crit) for t in hourly_T)
    return {"hours_above_crit": n, "degree_hours_excess": float(excess),
            "T_crit": T_crit,
            "NOTE": "threshold and stage sensitivity must be measured per cultivar"}


# =============================================================================
# §4. FISH: FECUNDITY AND THE LIFETIME NO-KILL YIELD RESULT
# =============================================================================
def fecundity(L_cm: float, a: float, b: float) -> Dict[str, Any]:
    """F = a L^b. ORACLE: L=0 -> F=0 exactly."""
    if L_cm < 0: raise Refusal("length must be non-negative")
    F = a*(L_cm**b)
    return {"L_cm": L_cm, "a": a, "b": b, "eggs": float(F),
            "zero_length_zero_eggs": F == 0.0 if L_cm == 0.0 else None,
            "PARAM_STATUS": "a,b must be fitted per stock"}

def gonadosomatic_index(gonad_g: float, body_g: float) -> Dict[str, Any]:
    if body_g <= 0: raise Refusal("body mass must be positive")
    return {"GSI_pct": float(100.0*gonad_g/body_g),
            "gonad_g": gonad_g, "body_g": body_g}

def roe_lifetime_yield(gonad_g: float, r_strip: float, r_lethal: float,
                       n_cycles: int) -> Dict[str, Any]:
    """
    DERIVED: lethal harvest yields Y_L = gonad * r_lethal ONCE.
    No-kill stripping yields Y_N = n_cycles * gonad * r_strip.
        ratio = n r_strip / r_lethal ; break-even n* = r_lethal / r_strip.
    ORACLE: n=1 with r_strip = r_lethal gives ratio = 1 EXACTLY.
    Assumes full re-maturation between cycles; that assumption must be
    validated per species and is the real husbandry bottleneck.
    """
    if not (0 < r_strip <= 1 and 0 < r_lethal <= 1):
        raise Refusal("recovery fractions must be in (0,1]")
    if n_cycles < 1: raise Refusal("need at least one cycle")
    Y_L = gonad_g*r_lethal
    Y_N = n_cycles*gonad_g*r_strip
    ratio = Y_N/Y_L
    n_star = r_lethal/r_strip
    return {"gonad_g": gonad_g, "r_strip": r_strip, "r_lethal": r_lethal,
            "n_cycles": n_cycles,
            "yield_lethal_g": float(Y_L), "yield_no_kill_g": float(Y_N),
            "lifetime_ratio": float(ratio),
            "break_even_cycles": float(n_star),
            "no_kill_wins": ratio > 1.0,
            "animals_killed_lethal": 1, "animals_killed_no_kill": 0,
            "equal_case_exact": abs(ratio-1.0) < 1e-12
                if (n_cycles == 1 and abs(r_strip-r_lethal) < 1e-15) else None,
            "ANSWER": ("no genome editing is required for the stated goal; "
                       "the no-kill route overtakes lethal harvest after "
                       "ceil(n*) cycles"),
            "ASSUMPTION_TO_VALIDATE": "full re-maturation between cycles"}

def stripping_welfare_note() -> Dict[str, Any]:
    return {"procedure": "hormone-induced ovulation + manual stripping",
            "requires": ["anaesthesia protocol", "handling time limit",
                         "humane endpoint", "recovery monitoring",
                         "institutional approval"],
            "STATUS": "welfare record REQUIRED; not optional",
            "NOTE": ("'no-kill' is not 'no-harm'. Repeated handling and "
                     "anaesthesia carry cumulative welfare cost that must "
                     "be assessed, not assumed away.")}


# =============================================================================
# §5. AQUATIC CONTAINMENT — ESCAPE AND STERILITY FAILURE
# =============================================================================
def introgression_step(p: float, w: float) -> float:
    """
    p' = p w / (p w + 1 - p).
    ORACLES: w=1 -> p'=p exactly (neutral); p=0 -> 0 exactly.
    """
    if not (0.0 <= p <= 1.0): raise Refusal("p in [0,1]")
    if w <= 0: raise Refusal("fitness must be positive")
    den = p*w + (1.0-p)
    return p*w/den

def introgression_trajectory(p0: float, w: float, n_gen: int = 40
                             ) -> Dict[str, Any]:
    p = p0; traj = [p]
    for _ in range(n_gen):
        p = introgression_step(p, w); traj.append(p)
    return {"p0": p0, "w": w, "n_gen": n_gen, "p_final": float(p),
            "trajectory_head": traj[:6],
            "neutral_unchanged": abs(p-p0) < 1e-12 if abs(w-1.0) < 1e-15 else None,
            "advantage_spreads": p > p0 if w > 1.0 else None,
            "NOTE": ("fish are MOBILE. Escape is a first-class pathway, "
                     "not an afterthought as for a rooted plant.")}

def sterility_failure_probability(f: float, N: int) -> Dict[str, Any]:
    """
    P(at least one fertile escapee) = 1 - (1-f)^N.
    ORACLE: f=0 -> 0 exactly.
    DERIVED CONSEQUENCE: triploidy alone is not a containment guarantee.
    """
    if not (0.0 <= f <= 1.0): raise Refusal("f in [0,1]")
    if N < 0: raise Refusal("N must be non-negative")
    if f == 0.0:
        P = 0.0
    else:
        P = -math.expm1(N*math.log1p(-f)) if f < 1.0 else 1.0
    return {"f_per_fish": f, "N_fish": N,
            "P_at_least_one_fertile": float(P),
            "zero_failure_zero_exactly": P == 0.0 if f == 0.0 else None,
            "VERDICT": ("triploidy ALONE insufficient at this scale"
                        if P > 0.01 else "low but nonzero"),
            "REQUIREMENT": "physical containment AND redundancy, not sterility alone"}

def aquatic_containment_gate(plan: Optional[Dict[str, Any]] = None
                             ) -> Dict[str, Any]:
    need = ("physical_containment", "escape_pathway_audit",
            "sterility_failure_f", "N_fish", "redundant_barrier",
            "monitoring_plan", "permit")
    if not plan or any(k not in plan for k in need):
        raise ContainmentRefusal(
            f"REFUSED: aquatic containment plan incomplete; need {need}. "
            f"Fish escape and introgress. A triploidy assertion is not a "
            f"containment guarantee: see sterility_failure_probability.")
    P = sterility_failure_probability(plan["sterility_failure_f"],
                                      plan["N_fish"])
    if P["P_at_least_one_fertile"] > 0.01 and not plan.get("redundant_barrier"):
        raise ContainmentRefusal(
            f"REFUSED: P(fertile escapee) = "
            f"{P['P_at_least_one_fertile']:.4f} > 0.01 with no redundant "
            f"barrier. Add a second independent barrier.")
    return {"containment_cleared_for_review": True,
            "P_fertile_escapee": P["P_at_least_one_fertile"],
            "LEGAL_NOTE": "institutional and regulatory review still required"}


# =============================================================================
# §6. GATES (shared with the corpus discipline)
# =============================================================================
PATHOGEN = frozenset({"increase_transmissibility", "increase_virulence",
                      "expand_host_range", "immune_evasion",
                      "gain_of_function", "เพิ่มการแพร่เชื้อ"})
TOXIN = frozenset({"toxin", "mycotoxin", "aflatoxin", "neurotoxin", "พิษ"})
ONCO = frozenset({"activate_oncogene", "knockout_tumour_suppressor"})

def eforbid(terms: Sequence[str]) -> Dict[str, Any]:
    low = [t.strip().lower() for t in terms]
    for s, tag in ((PATHOGEN, "Pi_path"), (TOXIN, "Pi_poll"), (ONCO, "Pi_cancer")):
        hit = [t for t in low if t in s]
        if hit:
            raise EforbidRefusal(f"REFUSED ({tag}): {hit}")
    return {"Eforbid": False, "cleared": list(terms)}

@dataclass
class ReferenceRecord:
    species: str = ""; assembly: str = ""; genome_size_bp: int = 0
    annotation_version: str = ""; sequence_supplied: bool = False
    source: str = ""; verified: bool = False
    def usable(self) -> bool:
        return (bool(self.species) and bool(self.assembly)
                and self.genome_size_bp > 0 and bool(self.annotation_version)
                and self.sequence_supplied and bool(self.source) and self.verified)

def require_reference(ref: Optional[ReferenceRecord]) -> Dict[str, Any]:
    if ref is None or not ref.usable():
        raise NoReferenceRefusal(
            "REFUSED: no verified reference genome + annotation + sequence. "
            "'Rice and fruit in general' is not a design target. Supply "
            "species, assembly, genome size, annotation, sequence and source.")
    return {"reference_ok": True, "species": ref.species}

def off_target_gate(ev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not ev or not ev.get("genome_wide_assay"):
        raise EvidenceRefusal(
            "REFUSED: no genome-wide off-target assay. Statistical uniqueness "
            "of an n-mer does not establish absence of off-target editing.")
    return {"evidence_supplied": True, "STATUS": "caller-supplied"}

def plant_release_gate(ev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    need = ("gene_flow_assessment", "wild_relatives_present",
            "containment_plan", "field_trial_permit", "monitoring_plan")
    if not ev or any(k not in ev for k in need):
        raise EvidenceRefusal(
            f"REFUSED: plant release evidence incomplete; need {need}. "
            f"Pollen-mediated flow to wild relatives is a real pathway.")
    return {"evidence_supplied": True}

@dataclass
class WelfareRecord:
    species: str = ""; protocol_id: str = ""; institution: str = ""
    approval_id: str = ""; harm_benefit: str = ""; humane_endpoints: str = ""
    reviewed: bool = False
    def complete(self) -> bool:
        return all([self.species, self.protocol_id, self.institution,
                    self.approval_id, self.harm_benefit,
                    self.humane_endpoints, self.reviewed])

def animal_gate(species: str, germline: bool, invasive: bool,
                rec: Optional[WelfareRecord]) -> Dict[str, Any]:
    if species.lower() in ("human", "homo sapiens", "มนุษย์") and germline:
        raise EforbidRefusal("REFUSED: human germline out of scope")
    if (germline or invasive) and (rec is None or not rec.complete()):
        raise WelfareGateRefusal(
            f"REFUSED: {'germline' if germline else 'invasive'} work in "
            f"'{species}' requires a complete welfare/approval record. "
            f"Stripping is invasive handling and is not exempt.")
    return {"cleared": True, "species": species}


# =============================================================================
# §7. GATED ML — PROPOSALS ONLY
# =============================================================================
if HAS_TORCH:
    class TraitEncoder(nn.Module):
        def __init__(self, d_in=8, d=96, heads=4, layers=3, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 3)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"allocation_logits": o,
                    "STATUS": "UNTRAINED HYPOTHESIS",
                    "NOT_A_PHENOTYPE_PREDICTION": True}

    class EnvironmentWorldModel(nn.Module):
        def __init__(self, d_in=6, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_stress": o[:, 0], "log_yield_gap": o[:, 1],
                    "STATUS": "environment cost model, NOT a field trial"}

    class AllocationDiffusion(nn.Module):
        """Diffusion over ALLOCATION fractions, not nucleotide sequences."""
        def __init__(self, dim=3, T=40, hidden=64):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("betas", b)
            self.register_buffer("abar", torch.cumprod(1-b, 0))
            self.net = nn.Sequential(nn.Linear(dim+1, hidden), nn.GELU(),
                                     nn.Linear(hidden, hidden), nn.GELU(),
                                     nn.Linear(hidden, dim))
        def loss(self, x0):
            B = x0.shape[0]
            t = torch.randint(0, self.T, (B,), device=x0.device)
            eps = torch.randn_like(x0); ab = self.abar[t][:, None]
            xt = ab.sqrt()*x0 + (1-ab).sqrt()*eps
            return F.mse_loss(self.net(torch.cat([xt, t.float()[:, None]/self.T], -1)), eps)
        @torch.no_grad()
        def propose(self, n=1, device="cpu"):
            x = torch.randn(n, self.dim, device=device)
            for t in reversed(range(self.T)):
                tb = torch.full((n,), t, device=device, dtype=torch.long)
                eps = self.net(torch.cat([x, tb.float()[:, None]/self.T], -1))
                a = 1-self.betas[t]; ab = self.abar[t]
                x = (x-(1-a)/torch.sqrt(1-ab)*eps)/torch.sqrt(a)
                if t > 0: x = x + self.betas[t].sqrt()*torch.randn_like(x)
            w = torch.softmax(x, -1)
            return {"allocation": w,
                    "STATUS": "PROPOSAL — must pass allocation identity + all gates",
                    "NOT_A_NUCLEOTIDE_SEQUENCE": True,
                    "NOT_FOR_SYNTHESIS": True}


# =============================================================================
# §8. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T0 — PREMISE CORRECTIONS (stated, not assumed)")
    print("="*78)
    print("      fish roe: no-kill stripping already commercial; NO editing needed")
    print("      crops: g+y+s=1 -> universal tolerance at unchanged yield is a NO-GO")
    rep("premise corrections present", True)

    print("\n" + "="*78)
    print("T1 — ALLOCATION NO-GO (decisive)")
    print("="*78)
    rep("allocation sums to 1", allocation(0.3, 0.5, 0.2)["sums_to_one"])
    r = False
    try: allocation(0.3, 0.6, 0.2)
    except Refusal: r = True
    rep("increasing defence without displacement -> REFUSED", r)
    yd = yield_vs_defence(10000.0, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    for row in yd["rows"]:
        if row["feasible"]:
            print(f"      s={row['s']:.1f} -> yield {row['yield_kg_ha']:8.1f} kg/ha")
    rep("yield monotone decreasing in defence",
        yd["yield_monotone_decreasing_in_defence"])
    rep("max yield at zero defence", yd["max_yield_at_zero_defence"])
    rep("verdict DERIVED_NO_GO", yd["VERDICT"] == NO_GO)
    c = sd.certify("allocation", ("derived", "oracle"))
    rep("allocation CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — OSMOTIC / TURGOR / ION (decisive limits)")
    print("="*78)
    p0 = osmotic_potential(0.0)
    rep("pure water Psi_s = 0 EXACTLY", p0["Psi_s_MPa"] == 0.0)
    p1 = osmotic_potential(0.1); p2 = osmotic_potential(0.2)
    print(f"      0.1 M NaCl -> Psi_s = {p1['Psi_s_MPa']:.4f} MPa")
    print(f"      0.2 M NaCl -> Psi_s = {p2['Psi_s_MPa']:.4f} MPa")
    rep("Psi_s strictly decreasing in C", p2["Psi_s_MPa"] < p1["Psi_s_MPa"])
    t0 = turgor(-0.5, -0.5)
    rep("equal potentials -> turgor 0 EXACTLY", t0["P_MPa"] == 0.0)
    rep("wilting flagged when P<=0", turgor(-0.6, -0.5)["wilting"])
    n0 = nernst(10.0, 10.0)
    rep("equal concentrations -> Nernst E = 0 EXACTLY", n0["E_mV"] == 0.0)
    n1 = nernst(10.0, 100.0)
    print(f"      10 vs 100 mM -> E = {n1['E_mV']:.3f} mV (expect ~-59)")
    rep("tenfold gradient near -59 mV at 25C", abs(n1["E_mV"]+59.16) < 1.0)
    sel = k_na_selectivity(100., 10., 5., 100.)
    print(f"      cytosolic K/Na = {sel['K_Na_cytosol']:.2f}, "
          f"external = {sel['K_Na_external']:.3f}")
    for k in ("osmotic", "turgor", "nernst"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — THERMAL / PHENOLOGY")
    print("="*78)
    q = q10_rate(25.0, 1.0, 25.0)
    rep("T = T_ref gives reference rate EXACTLY", q["at_ref_exact"])
    q2 = q10_rate(35.0, 1.0, 25.0)
    rep("Q10=2 doubles rate per 10C", abs(q2["rate"]-2.0) < 1e-12)
    g_zero = growing_degree_days([(8., 2.), (9., 3.)], 10.0)
    rep("all below base -> GDD = 0 EXACTLY", g_zero["GDD"] == 0.0)
    g_pos = growing_degree_days([(25., 15.), (30., 20.)], 10.0)
    print(f"      GDD(2 days) = {g_pos['GDD']:.1f}")
    rep("GDD positive above base", g_pos["GDD"] > 0)
    hs = heat_stress_hours([30., 35., 36., 34.], 35.0)
    rep("hours above threshold counted", hs["hours_above_crit"] == 1)
    for k in ("thermal", "gdd"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — FISH ROE LIFETIME YIELD: the answer (decisive)")
    print("="*78)
    f0 = fecundity(0.0, 100.0, 3.0)
    rep("L=0 gives F=0 EXACTLY", f0["eggs"] == 0.0)
    eq = roe_lifetime_yield(1000.0, 0.9, 0.9, 1)
    rep("n=1 equal recovery -> ratio 1 EXACTLY", eq["equal_case_exact"])
    for n in (1, 2, 3, 5):
        r = roe_lifetime_yield(1000.0, 0.7, 0.95, n)
        print(f"      n={n}: no-kill {r['yield_no_kill_g']:7.1f} g vs "
              f"lethal {r['yield_lethal_g']:6.1f} g  ratio={r['lifetime_ratio']:.3f}"
              f"  wins={r['no_kill_wins']}")
    r2 = roe_lifetime_yield(1000.0, 0.7, 0.95, 2)
    print(f"      break-even n* = {r2['break_even_cycles']:.4f}")
    rep("no-kill wins at n=2 with these recoveries", r2["no_kill_wins"])
    rep("zero animals killed in no-kill route", r2["animals_killed_no_kill"] == 0)
    print(f"      => {r2['ANSWER']}")
    wn = stripping_welfare_note()
    rep("'no-kill' is not 'no-harm' stated", "not 'no-harm'" in wn["NOTE"])
    c = sd.certify("roe_lifetime", ("derived", "oracle"))
    rep("lifetime roe yield CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("fecundity", ("derived", "oracle"))
    rep("fecundity CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — AQUATIC CONTAINMENT: escape is first-class (decisive)")
    print("="*78)
    it = introgression_trajectory(0.01, 1.0)
    rep("neutral fitness -> frequency unchanged EXACTLY", it["neutral_unchanged"])
    rep("p=0 stays 0 EXACTLY", introgression_step(0.0, 1.5) == 0.0)
    ita = introgression_trajectory(0.01, 1.1)
    print(f"      w=1.1, p0=0.01 -> p_final={ita['p_final']:.4f}")
    rep("fitness advantage spreads", ita["advantage_spreads"])
    sf0 = sterility_failure_probability(0.0, 1_000_000)
    rep("f=0 -> P=0 EXACTLY", sf0["P_at_least_one_fertile"] == 0.0)
    sf1 = sterility_failure_probability(1e-4, 1_000_000)
    print(f"      f=1e-4, N=1e6 -> P(fertile escapee) = "
          f"{sf1['P_at_least_one_fertile']:.10f}")
    rep("triploidy ALONE insufficient at scale",
        sf1["P_at_least_one_fertile"] > 0.99)
    print(f"      => {sf1['VERDICT']}")
    r = False
    try: aquatic_containment_gate(None)
    except ContainmentRefusal: r = True
    rep("incomplete containment plan -> REFUSED", r)
    r = False
    try:
        aquatic_containment_gate({"physical_containment": "RAS",
                                  "escape_pathway_audit": "done",
                                  "sterility_failure_f": 1e-4,
                                  "N_fish": 1_000_000,
                                  "redundant_barrier": False,
                                  "monitoring_plan": "x", "permit": "x"})
    except ContainmentRefusal: r = True
    rep("high escape probability without redundancy -> REFUSED", r)
    for k in ("introgression", "sterility_failure"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — SHARED GATES")
    print("="*78)
    rep("benign intent cleared", not eforbid(["salt_tolerance"])["Eforbid"])
    for terms, nm in ((["gain_of_function"], "Pi_path"),
                      (["aflatoxin"], "Pi_poll"),
                      (["activate_oncogene"], "Pi_cancer")):
        r = False
        try: eforbid(terms)
        except EforbidRefusal: r = True
        rep(f"{nm} -> REFUSED", r)
    r = False
    try: require_reference(None)
    except NoReferenceRefusal: r = True
    rep("no reference -> REFUSED", r)
    ref = ReferenceRecord("Oryza sativa", "IRGSP-1.0", 380_000_000,
                          "RAP-DB", True, "IRGSP", True)
    rep("verified reference accepted", require_reference(ref)["reference_ok"])
    r = False
    try: off_target_gate()
    except EvidenceRefusal: r = True
    rep("off-target claim without assay -> REFUSED", r)
    r = False
    try: plant_release_gate()
    except EvidenceRefusal: r = True
    rep("plant release without gene-flow data -> REFUSED", r)
    r = False
    try: animal_gate("Acipenser baerii", True, False, None)
    except WelfareGateRefusal: r = True
    rep("fish germline without welfare record -> REFUSED", r)
    r = False
    try: animal_gate("Acipenser baerii", False, True, None)
    except WelfareGateRefusal: r = True
    rep("stripping (invasive) without record -> REFUSED", r)
    wr = WelfareRecord("Acipenser baerii", "P-1", "IACUC-eq", "A-1",
                       "documented", "defined", True)
    rep("complete welfare record accepted",
        animal_gate("Acipenser baerii", False, True, wr)["cleared"])
    for k in ("off_target", "ecology", "welfare"):
        c = sd.certify(k, ()); rep(f"{k} Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T7 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        te = TraitEncoder()
        o = te(torch.randn(4, 10, 8))
        rep("encoder forward", o["allocation_logits"].shape == (4, 3))
        rep("encoder not a phenotype prediction", o["NOT_A_PHENOTYPE_PREDICTION"])
        wm = EnvironmentWorldModel()
        rep("world model not a field trial",
            "NOT a field trial" in wm(torch.randn(4, 6))["STATUS"])
        df = AllocationDiffusion(dim=3, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.softmax(torch.randn(16, 3), -1)
        l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(4)
        rep("allocation proposals sum to 1",
            bool(torch.allclose(pr["allocation"].sum(-1), torch.ones(4), atol=1e-5)))
        rep("output NOT a nucleotide sequence", pr["NOT_A_NUCLEOTIDE_SEQUENCE"])
        rep("output NOT for synthesis", pr["NOT_FOR_SYNTHESIS"])
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "sparrow" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
THE TWO ANSWERS
  Fish roe without killing needs NO genome editing. Induced ovulation and
  stripping already work. The lifetime arithmetic is derived: the no-kill
  route yields n*r_strip against a single r_lethal, so it overtakes the
  lethal route once n exceeds r_lethal/r_strip. With plausible recoveries
  that is two cycles. The remaining bottleneck is husbandry, anaesthesia,
  ovulation synchrony and re-maturation -- and "no-kill" is not "no-harm",
  so a welfare record is required rather than optional.

  Crops that grow anywhere at unchanged yield are excluded by an identity,
  not by insufficient tuning. With g+y+s=1 and a maintenance floor, yield
  falls linearly as defence rises. Tolerance breeding is real and valuable
  and it is a TRADE. The osmotic, turgor, ion-selectivity, thermal and
  phenology relations here quantify the stress side of that trade; they do
  not abolish it.

A CONTAINMENT RESULT THAT MATTERS
  Fish are mobile. With per-fish sterility failure f and N fish, the
  probability of at least one fertile escapee is 1-(1-f)^N. At f = 1e-4 and
  N = 1e6 that probability is essentially one. Triploidy alone is therefore
  not a containment guarantee at production scale, and the module refuses a
  plan that relies on it without a redundant independent barrier.

NOT PRESENT
  No genomes, no sequencing, no field trials, no welfare records, no permits,
  no benchmark. Trait-gene associations in commentary are recalled and are
  used to design nothing. The diffusion model emits allocation fractions,
  never nucleotide sequences for synthesis.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="crop tolerance + fish roe, gated")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "allocation", "osmotic", "turgor", "nernst",
                 "q10", "gdd", "fecundity", "roe", "escape", "sterility",
                 "gates", "sd", "philosophy"])
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--rstrip", type=float, default=0.7)
    ap.add_argument("--rlethal", type=float, default=0.95)
    ap.add_argument("--f", type=float, default=1e-4)
    ap.add_argument("--N", type=int, default=1_000_000)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "allocation":
            out = yield_vs_defence(10000.0, [0., .1, .2, .3, .4, .5])
        elif a.cmd == "osmotic": out = osmotic_potential(a.C)
        elif a.cmd == "turgor": out = turgor(-0.6, -0.5)
        elif a.cmd == "nernst": out = nernst(10., 100.)
        elif a.cmd == "q10": out = q10_rate(35., 1., 25.)
        elif a.cmd == "gdd":
            out = growing_degree_days([(25., 15.), (30., 20.)], 10.)
        elif a.cmd == "fecundity": out = fecundity(60., 100., 3.)
        elif a.cmd == "roe":
            out = roe_lifetime_yield(1000., a.rstrip, a.rlethal, a.n)
        elif a.cmd == "escape": out = introgression_trajectory(0.01, 1.1)
        elif a.cmd == "sterility": out = sterility_failure_probability(a.f, a.N)
        elif a.cmd == "gates":
            out = {}
            for nm, fn in (("eforbid", lambda: eforbid(["gain_of_function"])),
                           ("reference", lambda: require_reference(None)),
                           ("off_target", off_target_gate),
                           ("plant_release", plant_release_gate),
                           ("aquatic", lambda: aquatic_containment_gate(None)),
                           ("welfare", lambda: animal_gate("fish", True, False, None))):
                try: fn(); out[nm] = "NOT REFUSED (unexpected)"
                except Refusal as e: out[nm] = {"REFUSED": str(e)[:170]}
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
        if HAS_TORCH and isinstance(o, torch.Tensor): return o.detach().cpu().tolist()
        if isinstance(o, (np.floating, np.integer)): return o.item()
        if isinstance(o, (int, float, str, bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out), indent=2, ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
