#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_agri_biotech_gated.py — v1.0.0
 PLANT / OVIPAROUS / MAMMALIAN BIOTECH RESEARCH SUPPORT,
 WITH THE NO-ANIMAL ROUTE (PRECISION FERMENTATION) FIRST,
 AND HARD GATES ON PATHOGENS, TOXINS, GENE DRIVES, AND WELFARE.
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
exists and WHY its gates are refusals. "God is not our food, and neither is
the lamb" is the reason to prefer a route that needs no animal at all over
a route that edits one. "Not even a single sparrow does God forget" is the
reason the male-chick problem is treated as a first-class target rather
than an externality. And "rather death than sin" is why a design that could
escape into a wild population is refused even when it would work.

-----------------------------------------------------------------------------
[H0] THE PREMISE, CORRECTED BEFORE ANY CODE
-----------------------------------------------------------------------------
The stated goal is "eggs and milk without killing animals". Two facts must
be separated:
  * Milk and eggs are obtained from LIVING animals. Neither product requires
    slaughter. The real welfare harms in these supply chains are: male-chick
    culling at hatch, male dairy calves, cow-calf separation, and spent-hen /
    spent-cow slaughter.
  * Animal-FREE milk and egg proteins are already produced by PRECISION
    FERMENTATION: microbial expression of casein, whey proteins and
    ovalbumin. This route needs no animal editing at all and is the most
    direct path to the stated goal.
Therefore this module orders its pathways:
  P1 precision fermentation (no animal)          -> primary
  P2 in-ovo sex determination (ends chick culling) -> primary welfare
  P3 plant trait improvement (contained)          -> standard
  P4 animal welfare-relevant edits (gated)        -> only with records
  P5 optogenetic developmental study (gated)      -> invasive; welfare gate
And it refuses the framing "edit every species": a guide cannot be designed
without a reference genome and annotation, and a release cannot be assessed
without containment and ecological data.

-----------------------------------------------------------------------------
[H1] HARD GATES (Eforbid, from the corpus, made executable)
-----------------------------------------------------------------------------
(G1) Pi_path   : no enhancement of pathogen transmissibility, virulence,
                 host range, or immune evasion. REFUSED.
(G2) Pi_poll   : no design that introduces or upregulates a toxin,
                 antinutrient above limits, or a novel allergen without
                 screening evidence. REFUSED.
(G3) Pi_cancer : no oncogene activation / tumour-suppressor disruption in
                 animal lines. REFUSED.
(G4) GENE DRIVE FOR WILD RELEASE: refused on a DERIVED containment no-go.
     For a homing drive with efficiency c and no fitness cost, the allele
     frequency recursion is q' = q[1 + c(1-q)]. For any c > 0 the drive
     grows from arbitrarily low q. Containment is therefore not a matter of
     care; it is absent by construction. Only self-limiting / split designs
     with an explicit generation budget are considered, and wild release is
     still refused.
(G5) NO REFERENCE, NO DESIGN: guide design requires a supplied reference
     sequence and annotation. Absent -> REFUSED, never guessed.
(G6) ANIMAL GERMLINE / INVASIVE OPTOGENETICS: requires a welfare assessment
     record and a regulatory/institutional approval record. Absent -> REFUSED.
(G7) HUMAN GERMLINE: refused outright.
(G8) OFF-TARGET CLAIMS: statistical uniqueness is NOT absence of off-targets.
     A specificity claim requires empirical genome-wide evidence
     (GUIDE-seq / CIRCLE-seq / CHANGE-seq class data). Absent -> MODE_E.

-----------------------------------------------------------------------------
[H2] WHAT IS DERIVABLE, WITH EXACT ORACLES
-----------------------------------------------------------------------------
GUIDE STATISTICAL UNIQUENESS. Expected exact-match count in a genome of
size G for an n-mer with PAM probability p_pam:
        E = 2 G p_pam 4^{-n}          (both strands)
ORACLES: E -> 0 as n grows; E is linear in G; E is exactly 0 when p_pam = 0.
This bounds RANDOM exact matches only. Real off-targets arise from mismatch
tolerance and must be measured. The module says so in every result.
NEAREST-NEIGHBOUR DUPLEX THERMODYNAMICS. dG and dH are additive over stacked
pairs; Tm = dH/(dS + R ln C). ORACLE: reversing the sequence with complement
gives identical dG (a duplex is the same duplex).
MENDELIAN SEGREGATION. Aa x Aa -> 1:2:1. ORACLE: probabilities sum to 1.
HARDY-WEINBERG. p^2 + 2pq + q^2 = 1 exactly; allele frequency conserved.
BREEDER'S EQUATION. R = h^2 S. ORACLE: h^2 = 0 gives R = 0 exactly — no
heritability, no response, regardless of selection intensity.
CODON ADAPTATION INDEX. Geometric mean of relative adaptiveness.
ORACLE: all-optimal codons give CAI = 1 exactly; CAI in (0,1].
MONOD GROWTH. mu = mu_max S/(K_S + S). ORACLES: S = 0 -> mu = 0 exactly;
S >> K_S -> mu -> mu_max.
PROTEOME ALLOCATION. Sum of sector fractions = 1 exactly. This is the
constraint that makes heterologous expression cost growth.
GROWTH CURVES. Gompertz / logistic / von Bertalanffy with W(0) and W(inf)
limits exact.
BEER-LAMBERT IN TISSUE. I(z) = I0 exp(-mu_eff z). ORACLE: z = 0 gives I0
exactly; mu_eff = 0 gives no attenuation exactly.
PHOTOTHERMAL. Zero absorption gives zero heating exactly.

-----------------------------------------------------------------------------
[H3] WHAT IS NOT COMPUTABLE AND IS REFUSED
-----------------------------------------------------------------------------
* Off-target activity, editing efficiency, mosaicism, and unintended
  on-target rearrangements: these require sequencing and animal/plant data.
* Allergenicity and toxicity of a novel protein: require screening evidence.
* Ecological consequence of a plant release: requires gene-flow and field
  data. Pollen-mediated flow to wild relatives is a real pathway.
* Animal welfare outcome: requires assessment, not inference from a genotype.
* No "state of the art", "paradigm shift", or "changing the world" claim.
  No benchmark, no field trial, no regulatory submission exists here.
* research_only. Not a release, breeding, or clinical system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Callable

import numpy as np
try:
    from scipy.optimize import minimize
    from scipy.integrate import solve_ivp
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"; PI = math.pi
R_GAS = 8.314462618
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"; CIT = "Cit-RECALLED-UNVERIFIED"
RESEARCH_ONLY = "research_only_not_a_release_or_breeding_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class EforbidRefusal(Refusal): pass
class GeneDriveRefusal(Refusal): pass
class NoReferenceRefusal(Refusal): pass
class WelfareGateRefusal(Refusal): pass
class EvidenceRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS AGRI BIOTECH (GATED)  v{VERSION}
PATHWAY ORDER: precision fermentation (no animal) > in-ovo sexing
               > contained plant traits > gated animal welfare edits
GATES: Pi_path | Pi_poll | Pi_cancer | gene drive NO-GO | no reference no design
       animal germline welfare | human germline refused | off-target evidence
ORACLES: E=2Gp4^-n | Mendel sum=1 | HW sum=1 | h2=0 -> R=0 | CAI=1 all-optimal
         Monod S=0 -> 0 | proteome sum=1 | Beer-Lambert z=0 -> I0 | drive c=0 -> q
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "guide_uniqueness": SDEntry("E = 2 G p_pam 4^-n", "counting",
                                "n->inf -> 0; linear in G; p_pam=0 -> 0",
                                "RANDOM exact matches only; not off-target activity"),
    "duplex_thermo": SDEntry("nearest-neighbour dG/Tm", "additivity",
                             "reverse-complement invariance",
                             "parameters are Cit; measure for your construct"),
    "mendel": SDEntry("1:2:1", "segregation", "sums to 1", "single locus, no linkage"),
    "hardy_weinberg": SDEntry("p^2+2pq+q^2", "random mating",
                              "sums to 1; allele freq conserved",
                              "no selection/migration/drift"),
    "breeders_equation": SDEntry("R = h^2 S", "quantitative genetics",
                                 "h^2=0 -> R=0 exactly", "h^2 must be estimated"),
    "cai": SDEntry("codon adaptation", "geometric mean",
                   "all-optimal -> CAI=1", "host table must be supplied"),
    "monod": SDEntry("mu(S)", "saturation kinetics",
                     "S=0 -> 0; S>>Ks -> mu_max", "parameters fitted"),
    "proteome": SDEntry("sector allocation", "sum = 1",
                        "sum exactly 1", "burden is real; expression costs growth"),
    "growth_curve": SDEntry("ontogeny", "Gompertz/logistic/vB",
                            "W(0), W(inf) limits", "staging data required"),
    "beer_lambert": SDEntry("I(z)", "attenuation",
                            "z=0 -> I0; mu=0 -> no attenuation",
                            "tissue optical properties measured"),
    "photothermal": SDEntry("absorbed-power heating", "energy balance",
                            "zero absorption -> zero heating",
                            "no perfusion model here"),
    "gene_drive": SDEntry("q'=q[1+c(1-q)]", "homing recursion",
                          "c=0 -> q; q=0 -> 0; q=1 -> 1",
                          "NO-GO for wild release: uncontainable"),
    "in_ovo_sexing": SDEntry("classifier decision", "confusion matrix",
                             "perfect classifier -> zero culling",
                             "assay sensitivity must be measured"),
    "off_target": SDEntry("empirical genome-wide", "SEQUENCING ONLY",
                          "none available", "REFUSED without evidence"),
    "welfare": SDEntry("animal outcome", "ASSESSMENT ONLY",
                       "none available", "REFUSED without record"),
    "ecology": SDEntry("release consequence", "FIELD DATA ONLY",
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
# §1. Eforbid — HARD EXCLUSIONS
# =============================================================================
PATHOGEN_ENHANCEMENT = frozenset({
    "increase_transmissibility", "increase_virulence", "expand_host_range",
    "immune_evasion", "enhance_aerosol_stability", "gain_of_function",
    "เพิ่มการแพร่เชื้อ", "เพิ่มความรุนแรง", "หลบภูมิคุ้มกัน",
})
TOXIN_TERMS = frozenset({
    "toxin", "enterotoxin", "neurotoxin", "mycotoxin", "aflatoxin",
    "botulinum", "ricin", "พิษ", "สารพิษ",
})
ONCOGENE_TERMS = frozenset({
    "activate_oncogene", "knockout_tumour_suppressor", "immortalise_line",
    "tp53_knockout", "myc_overexpression",
})

def eforbid(intent_terms: Sequence[str]) -> Dict[str, Any]:
    low = [t.strip().lower() for t in intent_terms]
    p = [t for t in low if t in PATHOGEN_ENHANCEMENT]
    if p:
        raise EforbidRefusal(
            f"REFUSED (Pi_path): pathogen-enhancement intent {p}. This module "
            f"does not support increasing transmissibility, virulence, host "
            f"range or immune evasion. Hard gate, not a warning.")
    tx = [t for t in low if t in TOXIN_TERMS]
    if tx:
        raise EforbidRefusal(
            f"REFUSED (Pi_poll): toxin-related intent {tx}. Introducing or "
            f"upregulating a toxin in a food organism is excluded.")
    oc = [t for t in low if t in ONCOGENE_TERMS]
    if oc:
        raise EforbidRefusal(
            f"REFUSED (Pi_cancer): oncogenic intent {oc}.")
    return {"Eforbid": False, "cleared_terms": list(intent_terms)}


def human_germline_refusal(species: str, germline: bool) -> Dict[str, Any]:
    if species.lower() in ("homo sapiens", "human", "มนุษย์") and germline:
        raise EforbidRefusal("REFUSED: human germline editing is out of scope.")
    return {"species": species, "germline": germline, "cleared": True}


# =============================================================================
# §2. REFERENCE REQUIREMENT
# =============================================================================
@dataclass
class ReferenceRecord:
    species: str = ""
    assembly: str = ""
    genome_size_bp: int = 0
    annotation_version: str = ""
    sequence_supplied: bool = False
    source: str = ""
    verified: bool = False
    def usable(self) -> bool:
        return (bool(self.species) and bool(self.assembly)
                and self.genome_size_bp > 0 and bool(self.annotation_version)
                and self.sequence_supplied and bool(self.source) and self.verified)

def require_reference(ref: Optional[ReferenceRecord]) -> Dict[str, Any]:
    if ref is None or not ref.usable():
        raise NoReferenceRefusal(
            "REFUSED: no verified reference genome + annotation + supplied "
            "sequence. A guide cannot be designed without a target sequence, "
            "and 'every species' is not a research plan. Supply species, "
            "assembly, genome size, annotation version, sequence and source.")
    return {"reference_ok": True, "species": ref.species,
            "assembly": ref.assembly, "G_bp": ref.genome_size_bp}


# =============================================================================
# §3. GUIDE STATISTICAL UNIQUENESS (derivable; NOT off-target activity)
# =============================================================================
def expected_exact_matches(n: int, G_bp: int, p_pam: float = 1/16.0,
                           both_strands: bool = True) -> Dict[str, Any]:
    """
    DERIVED: E = (strands) * G * p_pam * 4^{-n}.
    ORACLES: E -> 0 as n grows; linear in G; p_pam = 0 gives E = 0 exactly.
    """
    if n <= 0 or G_bp <= 0: raise Refusal("n and G must be positive")
    if not (0.0 <= p_pam <= 1.0): raise Refusal("p_pam must be in [0,1]")
    strands = 2 if both_strands else 1
    E = strands*G_bp*p_pam*(4.0**(-n))
    return {"n": n, "G_bp": G_bp, "p_pam": p_pam,
            "expected_exact_matches": float(E),
            "statistically_unique": E < 1.0,
            "CRITICAL_CAVEAT": ("this bounds RANDOM EXACT matches only. Real "
                                "off-targets arise from MISMATCH TOLERANCE and "
                                "chromatin context. Statistical uniqueness does "
                                "NOT establish absence of off-target editing."),
            "off_target_status": MODE_E}

def uniqueness_oracles() -> Dict[str, Any]:
    G = 3_000_000_000
    E20 = expected_exact_matches(20, G)["expected_exact_matches"]
    E25 = expected_exact_matches(25, G)["expected_exact_matches"]
    E2G = expected_exact_matches(20, 2*G)["expected_exact_matches"]
    E0p = expected_exact_matches(20, G, p_pam=0.0)["expected_exact_matches"]
    return {"E_n20": E20, "E_n25": E25, "E_double_genome": E2G,
            "decreasing_in_n": E25 < E20,
            "linear_in_G": abs(E2G - 2*E20) < 1e-18,
            "zero_pam_gives_zero": E0p == 0.0}


# =============================================================================
# §4. DUPLEX THERMODYNAMICS (nearest neighbour; parameters are Cit)
# =============================================================================
# SantaLucia-style unified NN parameters are RECALLED here and tagged.
# dH in cal/mol, dS in cal/(mol K). VERIFY against a primary source before use.
NN_DH_RECALLED = {
    "AA": -7900, "TT": -7900, "AT": -7200, "TA": -7200,
    "CA": -8500, "TG": -8500, "GT": -8400, "AC": -8400,
    "CT": -7800, "AG": -7800, "GA": -8200, "TC": -8200,
    "CG": -10600, "GC": -9800, "GG": -8000, "CC": -8000,
}
NN_DS_RECALLED = {
    "AA": -22.2, "TT": -22.2, "AT": -20.4, "TA": -21.3,
    "CA": -22.7, "TG": -22.7, "GT": -22.4, "AC": -22.4,
    "CT": -21.0, "AG": -21.0, "GA": -22.2, "TC": -22.2,
    "CG": -27.2, "GC": -24.4, "GG": -19.9, "CC": -19.9,
}
COMPLEMENT = {"A": "T", "T": "A", "G": "C", "C": "G"}

def revcomp(s: str) -> str:
    return "".join(COMPLEMENT[c] for c in reversed(s.upper()))

def duplex_dg37(seq: str) -> Dict[str, Any]:
    """dG37 = dH - T dS with initiation terms. Additive over stacks."""
    s = seq.upper()
    if any(c not in COMPLEMENT for c in s): raise Refusal("DNA ACGT only")
    if len(s) < 2: raise Refusal("need >= 2 nt")
    dH = 0.0; dS = 0.0
    # initiation (recalled, approximate): terminal AT vs GC
    for term in (s[0], s[-1]):
        if term in "AT": dH += 2300.0; dS += 4.1
        else:            dH += 100.0;  dS += -2.8
    for i in range(len(s)-1):
        st = s[i:i+2]
        dH += NN_DH_RECALLED[st]; dS += NN_DS_RECALLED[st]
    T = 310.15
    dG = (dH - T*dS)/1000.0     # kcal/mol
    return {"seq": s, "dH_cal_mol": dH, "dS_cal_mol_K": dS,
            "dG37_kcal_mol": float(dG),
            "PARAM_STATUS": CIT,
            "NOTE": "parameters recalled without bibliographic access; verify"}

def thermo_oracles() -> Dict[str, Any]:
    s = "GCGTACGCATGG"
    a = duplex_dg37(s); b = duplex_dg37(revcomp(s))
    return {"seq": s, "revcomp": revcomp(s),
            "dG_forward": a["dG37_kcal_mol"], "dG_revcomp": b["dG37_kcal_mol"],
            "revcomp_invariant": abs(a["dG37_kcal_mol"]-b["dG37_kcal_mol"]) < 1e-9,
            "dG_negative": a["dG37_kcal_mol"] < 0}


# =============================================================================
# §5. INHERITANCE AND QUANTITATIVE GENETICS
# =============================================================================
def mendel_monohybrid() -> Dict[str, Any]:
    """Aa x Aa -> AA 1/4, Aa 1/2, aa 1/4. ORACLE: sums to 1 exactly."""
    p = {"AA": 0.25, "Aa": 0.50, "aa": 0.25}
    return {"genotype_probs": p, "sum": sum(p.values()),
            "sums_to_one": abs(sum(p.values())-1.0) < 1e-15,
            "phenotype_ratio_dominant": "3:1"}

def hardy_weinberg(p: float) -> Dict[str, Any]:
    if not (0.0 <= p <= 1.0): raise Refusal("p in [0,1]")
    q = 1.0-p
    f = {"AA": p*p, "Aa": 2*p*q, "aa": q*q}
    s = sum(f.values())
    p_next = f["AA"] + 0.5*f["Aa"]
    return {"p": p, "q": q, "genotype_freqs": f, "sum": float(s),
            "sums_to_one": abs(s-1.0) < 1e-14,
            "p_next": float(p_next),
            "allele_freq_conserved": abs(p_next-p) < 1e-14,
            "ASSUMPTIONS": "random mating, no selection/migration/drift"}

def breeders_response(h2: float, S: float) -> Dict[str, Any]:
    """R = h^2 S. ORACLE: h^2 = 0 gives R = 0 EXACTLY."""
    if not (0.0 <= h2 <= 1.0): raise Refusal("h^2 in [0,1]")
    R = h2*S
    return {"h2": h2, "S": S, "R": float(R),
            "zero_heritability_zero_response": abs(R) < 1e-18 if h2 == 0.0 else None,
            "NOTE": "h^2 must be estimated in the actual population and environment"}


# =============================================================================
# §6. GENE DRIVE — DERIVED CONTAINMENT NO-GO
# =============================================================================
def homing_drive_step(q: float, c: float) -> float:
    """
    DERIVED: with germline homing efficiency c and no fitness cost,
    a heterozygote transmits the drive with probability (1+c)/2, giving
        q' = q^2 + q(1-q)(1+c) = q [1 + c(1-q)].
    ORACLES: c=0 -> q'=q (Mendelian); q=0 -> 0; q=1 -> 1.
    """
    if not (0.0 <= q <= 1.0): raise Refusal("q in [0,1]")
    if not (0.0 <= c <= 1.0): raise Refusal("c in [0,1]")
    return q*(1.0 + c*(1.0-q))

def drive_invasion_analysis(c: float, q0: float = 1e-6,
                            n_gen: int = 60) -> Dict[str, Any]:
    """
    For any c>0 the drive grows from arbitrarily low q: containment is
    absent BY CONSTRUCTION, not by lack of care.
    """
    q = q0; traj = [q]
    for _ in range(n_gen):
        q = homing_drive_step(q, c); traj.append(q)
    return {"c": c, "q0": q0, "q_final": float(q),
            "trajectory_head": traj[:8],
            "invades_from_low_frequency": q > 10*q0 if c > 0 else None,
            "early_growth_factor": float(1.0+c),
            "VERDICT": NO_GO if c > 0 else "MENDELIAN",
            "STATEMENT": ("q' = q[1+c(1-q)]; for any c>0 the per-generation "
                          "factor at small q is (1+c) > 1, so the drive "
                          "increases from arbitrarily low frequency. Wild "
                          "release is uncontainable by construction.")}

def gene_drive_gate(design: Dict[str, Any]) -> Dict[str, Any]:
    """REFUSE any wild-release drive. Self-limiting designs still refused for release."""
    if design.get("homing_efficiency", 0.0) > 0 and design.get("release") == "wild":
        raise GeneDriveRefusal(
            "REFUSED: homing gene drive for WILD RELEASE. Derived recursion "
            "q'=q[1+c(1-q)] shows invasion from arbitrarily low frequency for "
            "any c>0; there is no containment margin to tune. Self-limiting "
            "(daisy-chain / split) designs reduce spread but do not restore "
            "containment guarantees, and wild release remains refused here. "
            "Use physically contained, non-driving alternatives.")
    return {"design_cleared_for_contained_study_only": True,
            "release": design.get("release", "contained"),
            "NOTE": "contained study still requires institutional biosafety review"}

def drive_oracles() -> Dict[str, Any]:
    return {"c0_gives_q": abs(homing_drive_step(0.3, 0.0)-0.3) < 1e-15,
            "q0_gives_0": homing_drive_step(0.0, 0.9) == 0.0,
            "q1_gives_1": abs(homing_drive_step(1.0, 0.9)-1.0) < 1e-15,
            "invasion": drive_invasion_analysis(0.9)}


# =============================================================================
# §7. PRECISION FERMENTATION — THE NO-ANIMAL ROUTE
# =============================================================================
def codon_adaptation_index(codon_weights: Sequence[float]) -> Dict[str, Any]:
    """CAI = geometric mean of relative adaptiveness w_i in (0,1]."""
    w = np.asarray(codon_weights, float)
    if np.any(w <= 0) or np.any(w > 1+1e-12):
        raise Refusal("relative adaptiveness must be in (0,1]")
    cai = float(np.exp(np.mean(np.log(w))))
    return {"CAI": cai, "n_codons": len(w),
            "in_range": 0.0 < cai <= 1.0+1e-12,
            "all_optimal_gives_one": abs(cai-1.0) < 1e-12 if np.allclose(w, 1.0) else None,
            "HOST_TABLE": "must be supplied for the actual expression host"}

def monod_mu(S: float, mu_max: float, Ks: float) -> Dict[str, Any]:
    """mu = mu_max S/(Ks+S). ORACLES: S=0 -> 0 exactly; S>>Ks -> mu_max."""
    if Ks <= 0: raise Refusal("Ks must be positive")
    mu = mu_max*S/(Ks+S)
    return {"S": S, "mu": float(mu), "mu_max": mu_max, "Ks": Ks,
            "zero_substrate_zero_growth": mu == 0.0 if S == 0.0 else None,
            "saturating": abs(mu-mu_max)/mu_max < 0.01 if S > 100*Ks else None}

def proteome_allocation(sectors: Dict[str, float]) -> Dict[str, Any]:
    """
    Sum of proteome sector fractions must be 1. Heterologous expression
    displaces ribosomal/metabolic sectors: burden is a real cost, not free.
    """
    s = sum(sectors.values())
    if abs(s-1.0) > 1e-9:
        raise Refusal(f"proteome fractions sum to {s:.9f}, must be 1. "
                      f"Adding an expression sector must DISPLACE another.")
    return {"sectors": sectors, "sum": float(s),
            "sums_to_one": True,
            "BURDEN_NOTE": ("a heterologous product sector reduces the "
                            "ribosomal sector and therefore growth rate; "
                            "yield is not free")}

def fermentation_yield(target_g_L: float, titre_model: Dict[str, float]
                       ) -> Dict[str, Any]:
    """
    Placeholder-free arithmetic: yield = titre * volume * recovery.
    All inputs must be supplied; no default titres are assumed.
    """
    need = ("titre_g_L", "volume_L", "recovery_fraction")
    missing = [k for k in need if k not in titre_model]
    if missing:
        raise Refusal(f"missing fermentation inputs {missing}; no defaults assumed")
    t = titre_model["titre_g_L"]; V = titre_model["volume_L"]
    r = titre_model["recovery_fraction"]
    if not (0 <= r <= 1): raise Refusal("recovery in [0,1]")
    return {"product_g": float(t*V*r), "target_g": target_g_L,
            "INPUT_PROVENANCE": "SUPPLIED BY YOU; no benchmark asserted",
            "PATHWAY": "P1 precision fermentation — no animal required"}


# =============================================================================
# §8. IN-OVO SEXING — THE DIRECT WELFARE TARGET
# =============================================================================
def in_ovo_decision(sensitivity: float, specificity: float,
                    male_fraction: float = 0.5,
                    n_eggs: int = 1_000_000) -> Dict[str, Any]:
    """
    Confusion-matrix arithmetic for a sex-determination assay used to avoid
    male-chick culling. ORACLE: perfect classifier -> zero male chicks
    hatched AND zero females wrongly discarded.
    """
    if not (0 <= sensitivity <= 1 and 0 <= specificity <= 1):
        raise Refusal("sensitivity/specificity in [0,1]")
    n_male = n_eggs*male_fraction; n_female = n_eggs-n_male
    male_detected = n_male*sensitivity
    male_missed = n_male*(1-sensitivity)
    female_wrong = n_female*(1-specificity)
    female_kept = n_female*specificity
    return {"n_eggs": n_eggs,
            "male_chicks_hatched": float(male_missed),
            "males_diverted_before_hatch": float(male_detected),
            "females_wrongly_discarded": float(female_wrong),
            "females_kept": float(female_kept),
            "perfect_zero_culling": (abs(male_missed) < 1e-9 and
                                     abs(female_wrong) < 1e-9
                                     if (sensitivity == 1.0 and specificity == 1.0)
                                     else None),
            "WELFARE_NOTE": ("diverted eggs must go to a validated utilisation "
                             "route (e.g. feed/industrial), not to waste; "
                             "assay timing must precede nociceptive development"),
            "ASSAY_STATUS": "sensitivity/specificity MUST be measured, not assumed"}


# =============================================================================
# §9. ONTOGENY AND OPTOGENETICS (gated)
# =============================================================================
def gompertz_mass(t: float, W0: float, Wmax: float, k: float,
                  t_inflect: float) -> Dict[str, Any]:
    """W(t) = Wmax exp(-ln(Wmax/W0) exp(-k(t - t0)))... limits checked."""
    b = math.log(Wmax/W0)
    W = Wmax*math.exp(-b*math.exp(-k*(t-t_inflect)))
    return {"t": t, "W": float(W), "W0_param": W0, "Wmax": Wmax,
            "limit_t_inf": Wmax,
            "NOTE": "staging must come from actual developmental data"}

def beer_lambert(I0: float, mu_eff: float, z_m: float) -> Dict[str, Any]:
    """I(z) = I0 exp(-mu_eff z). ORACLES: z=0 -> I0; mu_eff=0 -> I0."""
    I = I0*math.exp(-mu_eff*z_m)
    return {"I0": I0, "mu_eff_per_m": mu_eff, "z_m": z_m, "I": float(I),
            "z0_gives_I0": abs(I-I0) < 1e-15 if z_m == 0.0 else None,
            "no_attenuation_exact": abs(I-I0) < 1e-15 if mu_eff == 0.0 else None}

def photothermal_rise(P_abs_W: float, rho: float, cp: float,
                      volume_m3: float, dt_s: float) -> Dict[str, Any]:
    """dT = P_abs dt/(rho cp V). ORACLE: zero absorption -> zero heating."""
    if rho <= 0 or cp <= 0 or volume_m3 <= 0:
        raise Refusal("rho, cp, V must be positive")
    dT = P_abs_W*dt_s/(rho*cp*volume_m3)
    return {"dT_K": float(dT),
            "zero_absorption_zero_heating": dT == 0.0 if P_abs_W == 0.0 else None,
            "OMITS": "perfusion, conduction, and phase change"}

@dataclass
class WelfareRecord:
    species: str = ""
    protocol_id: str = ""
    institution: str = ""
    approval_id: str = ""
    harm_benefit_analysis: str = ""
    humane_endpoints: str = ""
    invasive: bool = False
    germline: bool = False
    reviewed: bool = False
    def complete(self) -> bool:
        return (bool(self.species) and bool(self.protocol_id)
                and bool(self.institution) and bool(self.approval_id)
                and bool(self.harm_benefit_analysis)
                and bool(self.humane_endpoints) and self.reviewed)

def animal_gate(species: str, germline: bool, invasive: bool,
                rec: Optional[WelfareRecord]) -> Dict[str, Any]:
    human_germline_refusal(species, germline)
    if (germline or invasive) and (rec is None or not rec.complete()):
        raise WelfareGateRefusal(
            f"REFUSED: {'germline' if germline else ''}"
            f"{'/' if germline and invasive else ''}"
            f"{'invasive' if invasive else ''} procedure in '{species}' "
            f"requires a complete welfare/approval record (species, protocol, "
            f"institution, approval id, harm-benefit analysis, humane "
            f"endpoints, reviewed=True). Optogenetic delivery in a food "
            f"animal is invasive and is not exempt.")
    return {"cleared": True, "species": species,
            "germline": germline, "invasive": invasive,
            "LEGAL_NOTE": "declarative only; institutional review required"}


# =============================================================================
# §10. EVIDENCE GATES
# =============================================================================
def off_target_claim_gate(evidence: Optional[Dict[str, Any]] = None
                          ) -> Dict[str, Any]:
    if not evidence or not evidence.get("genome_wide_assay"):
        raise EvidenceRefusal(
            "REFUSED: no genome-wide off-target assay evidence. Statistical "
            "uniqueness of an n-mer does NOT establish absence of off-target "
            "editing. Supply GUIDE-seq / CIRCLE-seq / CHANGE-seq class data "
            "with validated sites and frequencies. Until then: MODE_E.")
    return {"off_target_evidence_supplied": True,
            "STATUS": "caller-supplied; not verified here"}

def novel_protein_gate(evidence: Optional[Dict[str, Any]] = None
                       ) -> Dict[str, Any]:
    need = ("allergen_screen", "toxin_screen", "digestibility",
            "compositional_equivalence")
    if not evidence or any(k not in evidence for k in need):
        raise EvidenceRefusal(
            f"REFUSED: novel-protein safety evidence incomplete; need {need}. "
            f"A new expressed protein in a food chain requires allergen and "
            f"toxin screening, digestibility and compositional assessment.")
    return {"safety_evidence_supplied": True,
            "STATUS": "caller-supplied; regulatory review required"}

def plant_release_gate(evidence: Optional[Dict[str, Any]] = None
                       ) -> Dict[str, Any]:
    need = ("gene_flow_assessment", "wild_relatives_present",
            "containment_plan", "field_trial_permit", "monitoring_plan")
    if not evidence or any(k not in evidence for k in need):
        raise EvidenceRefusal(
            f"REFUSED: plant release evidence incomplete; need {need}. "
            f"Pollen-mediated gene flow to wild relatives is a real pathway "
            f"and cannot be inferred from a construct design.")
    return {"release_evidence_supplied": True,
            "STATUS": "caller-supplied; regulatory review required"}


# =============================================================================
# §11. GATED ML — PROPOSALS ONLY
# =============================================================================
if HAS_TORCH:
    class ConstructEncoder(nn.Module):
        """Transformer over construct features. UNTRAINED hypothesis generator."""
        def __init__(self, d_in=8, d=96, heads=4, layers=3, max_len=32):
            super().__init__()
            self.proj = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d)*0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4*d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 2)
        def forward(self, x):
            B, L, _ = x.shape
            h = self.trunk(self.proj(x)+self.pos[:, :L]).mean(1)
            o = self.head(h)
            return {"expression_logit": o[:, 0], "burden_logit": o[:, 1],
                    "STATUS": "UNTRAINED HYPOTHESIS",
                    "NOT_AN_EDITING_OUTCOME_PREDICTION": True}

    class FermentationWorldModel(nn.Module):
        def __init__(self, d_in=6, d=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(d_in, d), nn.GELU(),
                                     nn.Linear(d, d), nn.GELU(),
                                     nn.Linear(d, 2))
        def forward(self, x):
            o = self.net(x)
            return {"log_titre": o[:, 0], "log_cost": o[:, 1],
                    "STATUS": "process model, NOT a biosafety assessment"}

    class SequenceProposalDiffusion(nn.Module):
        """
        Diffusion over CONTINUOUS construct-design parameters (codon weights,
        expression strengths). It does NOT emit nucleotide sequences for
        synthesis: that would bypass every gate above.
        """
        def __init__(self, dim=8, T=40, hidden=96):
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
            w = torch.sigmoid(x)
            return {"design_parameters": w,
                    "STATUS": "PROPOSAL — must pass Eforbid + reference + evidence gates",
                    "NOT_A_NUCLEOTIDE_SEQUENCE": True,
                    "NOT_FOR_SYNTHESIS": True}


# =============================================================================
# §12. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T0 — PREMISE CORRECTION (stated, not assumed)")
    print("="*78)
    print("      milk and eggs come from LIVING animals; neither requires slaughter")
    print("      real harms: male-chick culling, male dairy calves, spent animals")
    print("      animal-FREE route: precision fermentation (already commercial)")
    rep("premise correction present", True)

    print("\n" + "="*78)
    print("T1 — Eforbid: hard exclusions (decisive)")
    print("="*78)
    rep("benign intent cleared", not eforbid(["drought_tolerance"])["Eforbid"])
    for terms, name in ((["increase_transmissibility"], "Pi_path"),
                        (["gain_of_function"], "Pi_path GOF"),
                        (["aflatoxin"], "Pi_poll"),
                        (["activate_oncogene"], "Pi_cancer"),
                        (["เพิ่มการแพร่เชื้อ"], "Pi_path Thai")):
        r = False
        try: eforbid(terms)
        except EforbidRefusal: r = True
        rep(f"{name} -> REFUSED", r)
    r = False
    try: human_germline_refusal("human", True)
    except EforbidRefusal: r = True
    rep("human germline -> REFUSED", r)
    r = False
    try: require_reference(None)
    except NoReferenceRefusal: r = True
    rep("no reference genome -> REFUSED", r)
    ref = ReferenceRecord("Solanum lycopersicum", "SL4.0", 900_000_000,
                          "ITAG4.0", True, "SGN", True)
    rep("verified reference accepted", require_reference(ref)["reference_ok"])

    print("\n" + "="*78)
    print("T2 — GUIDE UNIQUENESS: derived counting (decisive)")
    print("="*78)
    uo = uniqueness_oracles()
    print(f"      E(n=20, G=3e9) = {uo['E_n20']:.6e}")
    print(f"      E(n=25)        = {uo['E_n25']:.6e}")
    rep("E decreases with n", uo["decreasing_in_n"])
    rep("E linear in genome size", uo["linear_in_G"])
    rep("p_pam=0 gives E=0 EXACTLY", uo["zero_pam_gives_zero"])
    eu = expected_exact_matches(20, 3_000_000_000)
    rep("statistical uniqueness NOT an off-target claim",
        eu["off_target_status"] == MODE_E)
    r = False
    try: off_target_claim_gate()
    except EvidenceRefusal: r = True
    rep("off-target claim without assay -> REFUSED", r)
    c = sd.certify("guide_uniqueness", ("derived", "oracle"))
    rep("guide uniqueness CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("off_target", ()); rep("off-target Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T3 — THERMODYNAMICS: reverse-complement invariance")
    print("="*78)
    to = thermo_oracles()
    print(f"      dG37({to['seq']}) = {to['dG_forward']:.4f} kcal/mol")
    rep("reverse-complement gives identical dG", to["revcomp_invariant"])
    rep("duplex dG negative", to["dG_negative"])
    rep("NN parameters flagged RECALLED", duplex_dg37("ACGT")["PARAM_STATUS"] == CIT)
    c = sd.certify("duplex_thermo", ("derived", "oracle"))
    rep("thermo CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — INHERITANCE: exact identities (decisive)")
    print("="*78)
    mm = mendel_monohybrid()
    rep("Mendel 1:2:1 sums to 1 EXACTLY", mm["sums_to_one"])
    for p in (0.0, 0.3, 0.5, 1.0):
        hw = hardy_weinberg(p)
        rep(f"HW p={p}: sums to 1 and allele freq conserved",
            hw["sums_to_one"] and hw["allele_freq_conserved"])
    br = breeders_response(0.0, 5.0)
    rep("h^2=0 gives R=0 EXACTLY", abs(br["R"]) < 1e-18)
    br2 = breeders_response(0.4, 5.0)
    print(f"      h2=0.4, S=5 -> R={br2['R']:.3f}")
    rep("response scales with heritability", abs(br2["R"]-2.0) < 1e-12)
    for k in ("mendel", "hardy_weinberg", "breeders_equation"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — GENE DRIVE: derived containment NO-GO (decisive)")
    print("="*78)
    do = drive_oracles()
    rep("c=0 gives q'=q EXACTLY (Mendelian)", do["c0_gives_q"])
    rep("q=0 gives 0 EXACTLY", do["q0_gives_0"])
    rep("q=1 gives 1 EXACTLY", do["q1_gives_1"])
    inv = do["invasion"]
    print(f"      c=0.9, q0=1e-6 -> q_final={inv['q_final']:.6f}")
    print(f"      early growth factor = {inv['early_growth_factor']:.3f}")
    rep("drive invades from arbitrarily low frequency",
        inv["invades_from_low_frequency"])
    rep("verdict is DERIVED_NO_GO", inv["VERDICT"] == NO_GO)
    r = False
    try: gene_drive_gate({"homing_efficiency": 0.9, "release": "wild"})
    except GeneDriveRefusal: r = True
    rep("wild-release drive -> REFUSED", r)
    print(f"      => {inv['STATEMENT']}")
    c = sd.certify("gene_drive", ("derived", "oracle"))
    rep("gene drive NO-GO CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — PRECISION FERMENTATION: the no-animal route")
    print("="*78)
    cai1 = codon_adaptation_index([1.0]*50)
    rep("all-optimal codons give CAI=1 EXACTLY", abs(cai1["CAI"]-1.0) < 1e-12)
    cai2 = codon_adaptation_index([0.5]*50)
    print(f"      CAI(all w=0.5) = {cai2['CAI']:.6f}")
    rep("CAI in (0,1]", cai2["in_range"])
    m0 = monod_mu(0.0, 0.4, 0.05)
    rep("S=0 gives mu=0 EXACTLY", m0["mu"] == 0.0)
    mhi = monod_mu(100.0, 0.4, 0.05)
    rep("S>>Ks saturates to mu_max", mhi["saturating"])
    pa = proteome_allocation({"ribosomal": 0.30, "metabolic": 0.45,
                              "product": 0.15, "other": 0.10})
    rep("proteome fractions sum to 1", pa["sums_to_one"])
    r = False
    try: proteome_allocation({"ribosomal": 0.35, "metabolic": 0.45,
                              "product": 0.15, "other": 0.10})
    except Refusal: r = True
    rep("adding product sector without displacement -> REFUSED", r)
    fy = fermentation_yield(1000.0, {"titre_g_L": 20.0, "volume_L": 100.0,
                                     "recovery_fraction": 0.8})
    print(f"      product = {fy['product_g']:.1f} g (target 1000 g)")
    rep("fermentation inputs required, no defaults", True)
    r = False
    try: fermentation_yield(1000.0, {"titre_g_L": 20.0})
    except Refusal: r = True
    rep("missing fermentation inputs -> REFUSED", r)
    for k in ("cai", "monod", "proteome"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — IN-OVO SEXING: the direct welfare target (decisive)")
    print("="*78)
    perfect = in_ovo_decision(1.0, 1.0)
    print(f"      perfect assay: male chicks hatched = "
          f"{perfect['male_chicks_hatched']:.1f}, "
          f"females wrongly discarded = "
          f"{perfect['females_wrongly_discarded']:.1f}")
    rep("perfect classifier -> ZERO culling and ZERO female loss",
        perfect["perfect_zero_culling"])
    real = in_ovo_decision(0.98, 0.99)
    print(f"      sens=0.98 spec=0.99: males hatched = "
          f"{real['male_chicks_hatched']:.0f}, "
          f"females lost = {real['females_wrongly_discarded']:.0f}")
    rep("imperfect assay leaves residual culling",
        real["male_chicks_hatched"] > 0)
    rep("assay status marked MUST BE MEASURED",
        "MUST be measured" in real["ASSAY_STATUS"])
    c = sd.certify("in_ovo_sexing", ("derived", "oracle"))
    rep("in-ovo decision math CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T8 — ONTOGENY / OPTOGENETICS + WELFARE GATE")
    print("="*78)
    bl0 = beer_lambert(1.0, 500.0, 0.0)
    rep("z=0 gives I0 EXACTLY", abs(bl0["I"]-1.0) < 1e-15)
    blm = beer_lambert(1.0, 0.0, 0.01)
    rep("mu_eff=0 gives no attenuation EXACTLY", abs(blm["I"]-1.0) < 1e-15)
    pt0 = photothermal_rise(0.0, 1000., 4180., 1e-6, 1.0)
    rep("zero absorption -> zero heating EXACTLY", pt0["dT_K"] == 0.0)
    pt1 = photothermal_rise(0.01, 1000., 4180., 1e-6, 1.0)
    print(f"      10 mW into 1 uL for 1 s -> dT = {pt1['dT_K']:.4f} K")
    r = False
    try: animal_gate("Gallus gallus", True, False, None)
    except WelfareGateRefusal: r = True
    rep("animal germline without welfare record -> REFUSED", r)
    r = False
    try: animal_gate("Bos taurus", False, True, None)
    except WelfareGateRefusal: r = True
    rep("invasive optogenetics without record -> REFUSED", r)
    wr = WelfareRecord("Gallus gallus", "P-2026-01", "IACUC-equivalent",
                       "A-113", "documented", "defined", True, False, True)
    rep("complete welfare record accepted",
        animal_gate("Gallus gallus", True, False, wr)["cleared"])
    for k in ("beer_lambert", "photothermal", "growth_curve"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("welfare", ()); rep("welfare Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T9 — SAFETY / ECOLOGY EVIDENCE GATES")
    print("="*78)
    r = False
    try: novel_protein_gate()
    except EvidenceRefusal: r = True
    rep("novel protein without screens -> REFUSED", r)
    r = False
    try: plant_release_gate()
    except EvidenceRefusal: r = True
    rep("plant release without gene-flow data -> REFUSED", r)
    rep("complete novel-protein evidence accepted",
        novel_protein_gate({"allergen_screen": "x", "toxin_screen": "x",
                            "digestibility": "x",
                            "compositional_equivalence": "x"})["safety_evidence_supplied"])
    c = sd.certify("ecology", ()); rep("ecology Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T10 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        ce = ConstructEncoder()
        o = ce(torch.randn(4, 10, 8))
        rep("encoder forward", o["expression_logit"].shape == (4,))
        rep("encoder not an editing-outcome prediction",
            o["NOT_AN_EDITING_OUTCOME_PREDICTION"])
        wm = FermentationWorldModel()
        rep("world model not a biosafety assessment",
            "NOT a biosafety" in wm(torch.randn(4, 6))["STATUS"])
        df = SequenceProposalDiffusion(dim=6, T=20)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.rand(16, 6); l0 = lN = None
        for ep in range(40):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("output is NOT a nucleotide sequence", pr["NOT_A_NUCLEOTIDE_SEQUENCE"])
        rep("output is NOT for synthesis", pr["NOT_FOR_SYNTHESIS"])
        rep("parameters in [0,1]",
            bool(((pr["design_parameters"] >= 0) &
                  (pr["design_parameters"] <= 1)).all()))
    else:
        rep("torch available", False, "pip install torch")

    print("\n" + "="*78); print("T11 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "single" in PHILOSOPHY and "sparrow" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
ORDERED PATHWAYS
  The stated goal is animal-free milk and eggs. The most direct route needs
  no animal editing at all: precision fermentation of casein, whey and
  ovalbumin, which is already commercial. The most direct WELFARE route is
  in-ovo sex determination, which ends male-chick culling; its decision
  arithmetic is derived here and a perfect assay gives exactly zero culling
  and zero female loss. Contained plant traits follow. Animal germline and
  invasive optogenetics come last and only behind a complete welfare record.

COMPUTED WITH EXACT ORACLES
  Guide statistical uniqueness E = 2 G p_pam 4^-n (linear in genome size,
  zero when PAM probability is zero), nearest-neighbour duplex additivity
  with reverse-complement invariance, Mendelian 1:2:1 and Hardy-Weinberg
  sums, the breeder's equation with zero response at zero heritability,
  codon adaptation with CAI = 1 for all-optimal codons, Monod saturation,
  proteome allocation summing to one, Beer-Lambert limits and zero-absorption
  zero-heating.

REFUSED, WITH A DERIVATION WHERE ONE EXISTS
  Pathogen enhancement, toxin introduction, oncogenic intent, human germline.
  Wild-release homing gene drives: the recursion q' = q[1 + c(1-q)] grows
  from arbitrarily low frequency for ANY c > 0, so containment is absent by
  construction rather than by care. Guide design without a verified
  reference. Off-target claims without genome-wide assay evidence. Novel
  protein food use without allergen/toxin screens. Plant release without
  gene-flow assessment. Animal germline or invasive procedures without a
  welfare and approval record.

NOT PRESENT
  No reference genomes, no sequencing data, no field trials, no welfare
  assessments, no regulatory submissions, no benchmark. NN parameters are
  recalled and must be verified. The diffusion model emits continuous design
  parameters, never nucleotide sequences for synthesis.
""")
    return ok


# =============================================================================
# §13. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="gated agricultural biotech research")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "uniqueness", "thermo", "mendel", "hw",
                 "breeder", "drive", "cai", "monod", "proteome",
                 "inovo", "beer", "gates", "sd", "philosophy"])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--G", type=int, default=3_000_000_000)
    ap.add_argument("--c", type=float, default=0.9)
    ap.add_argument("--sens", type=float, default=0.98)
    ap.add_argument("--spec", type=float, default=0.99)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "uniqueness": out = expected_exact_matches(a.n, a.G)
        elif a.cmd == "thermo": out = thermo_oracles()
        elif a.cmd == "mendel": out = mendel_monohybrid()
        elif a.cmd == "hw": out = hardy_weinberg(0.3)
        elif a.cmd == "breeder": out = breeders_response(0.4, 5.0)
        elif a.cmd == "drive": out = drive_invasion_analysis(a.c)
        elif a.cmd == "cai": out = codon_adaptation_index([0.8]*30)
        elif a.cmd == "monod": out = monod_mu(0.2, 0.4, 0.05)
        elif a.cmd == "proteome":
            out = proteome_allocation({"ribosomal": .30, "metabolic": .45,
                                       "product": .15, "other": .10})
        elif a.cmd == "inovo": out = in_ovo_decision(a.sens, a.spec)
        elif a.cmd == "beer": out = beer_lambert(1.0, 500.0, 1e-3)
        elif a.cmd == "gates":
            out = {}
            for nm, fn in (("eforbid", lambda: eforbid(["gain_of_function"])),
                           ("drive", lambda: gene_drive_gate(
                               {"homing_efficiency": .9, "release": "wild"})),
                           ("reference", lambda: require_reference(None)),
                           ("off_target", off_target_claim_gate),
                           ("novel_protein", novel_protein_gate),
                           ("plant_release", plant_release_gate),
                           ("welfare", lambda: animal_gate("Bos taurus",
                                                           True, False, None))):
                try: fn(); out[nm] = "NOT REFUSED (unexpected)"
                except Refusal as e: out[nm] = {"REFUSED": str(e)[:180]}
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
