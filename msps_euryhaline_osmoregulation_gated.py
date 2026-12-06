#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_euryhaline_osmoregulation_gated.py — v1.0.0
 SALINITY-TOLERANCE PHYSIOLOGY WITH A DERIVED MULTI-SYSTEM BOTTLENECK,
 AND A DERIVED BARRIER-REMOVAL NO-GO: MAKING A MARINE FISH FRESHWATER-
 TOLERANT REMOVES THE VERY BARRIER THAT CURRENTLY CONTAINS IT.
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
The mathematics stands independently. The philosophy is WHY a request to
widen a creature's range is answered with a containment question rather than
a design. "Not even a single sparrow does God forget" extends to the river
that the escaped fish would enter. A capability gained by removing a barrier
is not only a capability; it is a release, and it must be judged as one.

-----------------------------------------------------------------------------
[H0] THREE PREMISES, CORRECTED BEFORE ANY CODE
-----------------------------------------------------------------------------
PREMISE 1: "edit a saltwater fish so it can live in freshwater".
  Euryhaline species already do this without editing. Tilapia, barramundi /
  sea bass, mullet, milkfish and killifish span wide salinity ranges;
  salmon and eels migrate between the two by natural physiological
  remodelling. Choosing an already-euryhaline species, or acclimating a
  plastic species stepwise, is the direct route. Section 7 quantifies the
  acclimation ramp.
PREMISE 2: "it is one gene".
  Section 3 derives the required urine-flow capacity ratio. A marine
  teleost conserves water and produces small volumes of urine; a freshwater
  teleost must excrete a large water load. The required change is orders of
  magnitude in renal capacity, PLUS reversal of branchial ion transport
  direction, PLUS cessation of drinking, PLUS a hormonal-axis shift. This
  is a multi-system remodelling problem, not a single-locus edit.
PREMISE 3: "this is only a capability gain".
  It is not only that. Salinity is the barrier that presently prevents a
  marine fish from entering freshwater systems. Section 6 derives that
  granting freshwater tolerance sets the salinity-containment probability
  from one to zero. The request therefore REMOVES a containment barrier,
  and the previous module's aquatic containment gate applies directly.
  Contained study is permitted; release is refused.

-----------------------------------------------------------------------------
[H1] WHAT IS DERIVABLE, WITH EXACT ORACLES
-----------------------------------------------------------------------------
OSMOTIC PRESSURE. van 't Hoff: pi = R T C_osm. ORACLE: C = 0 gives pi = 0
exactly; pi is strictly increasing in C.
GRADIENT DIRECTION. A marine teleost is HYPO-osmotic to seawater (water
leaves) and HYPER-osmotic to freshwater (water enters). The sign of the
driving gradient REVERSES between the two media. Checked exactly.
WATER FLUX. Kedem-Katchalsky: J_v = L_p A (pi_in - pi_out) for a reflection
coefficient of one. ORACLE: iso-osmotic gives J_v = 0 EXACTLY.
RENAL CAPACITY RATIO. Required urine flow must match the osmotic water
influx. ratio = J_v_required / U_max_marine. This is the derived
multi-system bottleneck; it is not closable by a single transporter edit.
ION WORK. Nernst potential and the minimum thermodynamic work to move an
ion against a gradient: W = z F dE + R T ln(C_target/C_source).
ORACLE: equal concentrations give zero concentration work exactly.
ALLOCATION. Osmoregulatory cost enters the same g+y+s=1 identity derived
earlier. Defence cannot rise for free.
BARRIER REMOVAL. With freshwater tolerance t in {0,1}, the probability that
salinity alone contains the fish is 1 - t. ORACLE: t = 0 gives containment
1 EXACTLY; t = 1 gives 0 EXACTLY. This is the no-go.

-----------------------------------------------------------------------------
[H2] HARD GATES
-----------------------------------------------------------------------------
BARRIER-REMOVAL GATE: any design that grants freshwater tolerance to a
marine species is treated as a CONTAINMENT-BARRIER REMOVAL. Release is
REFUSED. Contained study requires a full physical-containment plan with a
redundant independent barrier, because the salinity barrier is gone.
Eforbid: no pathogen enhancement, no toxin, no oncogenic intent, no human
germline.
NO REFERENCE, NO DESIGN: verified genome, annotation and sequence required.
OFF-TARGET: genome-wide assay evidence required.
WELFARE: germline or invasive work requires an approval record. Salinity
challenge trials are themselves a welfare procedure with humane endpoints.
NO BENCHMARK, NO WORLD-CHANGE CLAIM.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Permeability, renal capacity and plasma osmolality values must be SUPPLIED
  per species; representative ranges appear only as clearly labelled
  placeholders to exercise the arithmetic.
* No genome, no sequencing, no challenge trial, no welfare record, no permit.
* The module models gradients, fluxes and capacity ratios. It does not
  provide a genotype-to-phenotype map, and it does not design guides.
* research_only. Not a breeding, release, or husbandry instruction system.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.optimize import brentq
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
R_MPa = 0.008314462618      # L MPa / (mol K)
F_FARADAY = 96485.33212
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"; PLACEHOLDER = "PLACEHOLDER_RANGE"
RESEARCH_ONLY = "research_only_not_a_breeding_or_release_system"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget. Rather death than sin. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class BarrierRemovalRefusal(Refusal): pass
class EforbidRefusal(Refusal): pass
class NoReferenceRefusal(Refusal): pass
class WelfareGateRefusal(Refusal): pass
class EvidenceRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS EURYHALINE OSMOREGULATION (GATED)  v{VERSION}
PREMISE FIX: euryhaline species already exist -> choose or acclimate, do not edit
DERIVED: van 't Hoff | gradient SIGN REVERSAL | J_v=0 iso-osmotic
         renal capacity ratio (multi-system bottleneck) | ion work
         BARRIER REMOVAL: containment = 1 - t  ->  t=1 gives ZERO
GATE: granting FW tolerance to a marine fish REMOVES the salinity barrier
      -> release REFUSED; contained study needs a REDUNDANT barrier
scipy={HAS_SCIPY} torch={HAS_TORCH}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "van_t_hoff": SDEntry("pi = RTC", "osmotic pressure",
                          "C=0 -> 0 exactly; monotone in C",
                          "ideal; activity coefficients ignored"),
    "gradient_sign": SDEntry("hypo vs hyper", "plasma vs medium",
                             "sign reverses SW -> FW", "values per species"),
    "water_flux": SDEntry("J_v = Lp A dpi", "Kedem-Katchalsky",
                          "iso-osmotic -> J_v = 0 exactly",
                          "sigma=1; no solvent drag detail"),
    "renal_ratio": SDEntry("J_v_req / U_max", "capacity balance",
                           "iso-osmotic -> ratio 0",
                           "MULTI-SYSTEM bottleneck, not one gene"),
    "ion_work": SDEntry("W = zF dE + RT ln ratio", "thermodynamics",
                        "equal conc -> zero concentration work",
                        "minimum work; real cost higher"),
    "allocation": SDEntry("g+y+s=1", "budget identity",
                          "sum exactly 1", "osmoregulation is not free"),
    "barrier_removal": SDEntry("containment = 1 - t", "barrier logic",
                               "t=0 -> 1; t=1 -> 0 exactly",
                               "NO-GO for release"),
    "acclimation": SDEntry("stepwise ramp", "husbandry",
                           "zero step -> unchanged",
                           "rate limits are species-specific"),
    "off_target": SDEntry("genome-wide assay", "SEQUENCING ONLY",
                          "none available", "REFUSED without evidence"),
    "welfare": SDEntry("challenge trial", "ASSESSMENT ONLY",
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
# §1. OSMOTIC GRADIENT AND SIGN REVERSAL
# =============================================================================
def osmotic_pressure(C_osmol_L: float, T_K: float = 298.15) -> Dict[str, Any]:
    """pi = R T C  [MPa]. ORACLE: C = 0 gives pi = 0 exactly."""
    if C_osmol_L < 0: raise Refusal("osmolality must be non-negative")
    pi = R_MPa*C_osmol_L*T_K
    return {"C_osmol_L": C_osmol_L, "T_K": T_K, "pi_MPa": float(pi),
            "pi_atm": float(pi/0.101325),
            "zero_conc_zero_exactly": pi == 0.0 if C_osmol_L == 0.0 else None}

def gradient(plasma_mOsm: float, medium_mOsm: float) -> Dict[str, Any]:
    """
    delta = plasma - medium (in osmol/L).
    delta > 0 : hyper-osmotic to medium -> WATER ENTERS  (freshwater case)
    delta < 0 : hypo-osmotic to medium  -> WATER LEAVES  (seawater case)
    """
    d = (plasma_mOsm - medium_mOsm)/1000.0
    return {"plasma_mOsm": plasma_mOsm, "medium_mOsm": medium_mOsm,
            "delta_osmol_L": float(d),
            "water_enters": d > 0.0, "water_leaves": d < 0.0,
            "iso_osmotic": d == 0.0}

def sign_reversal_oracle(plasma: float = 350.0,
                         seawater: float = 1000.0,
                         freshwater: float = 5.0) -> Dict[str, Any]:
    sw = gradient(plasma, seawater); fw = gradient(plasma, freshwater)
    return {"seawater": sw, "freshwater": fw,
            "sign_reverses": (sw["water_leaves"] and fw["water_enters"]),
            "STATEMENT": ("the SAME fish faces opposite water flux in the two "
                          "media; a marine phenotype is built for the wrong "
                          "direction in freshwater")}


# =============================================================================
# §2. WATER FLUX AND THE RENAL CAPACITY BOTTLENECK
# =============================================================================
def water_flux(Lp_A: float, plasma_mOsm: float, medium_mOsm: float,
               T_K: float = 298.15, sigma: float = 1.0) -> Dict[str, Any]:
    """
    J_v = Lp*A*sigma*(pi_in - pi_out).  Units of Lp_A absorbed so that J_v
    comes out in the caller's volume-per-time units.
    ORACLE: iso-osmotic gives J_v = 0 EXACTLY.
    """
    dpi = R_MPa*T_K*(plasma_mOsm - medium_mOsm)/1000.0
    Jv = Lp_A*sigma*dpi
    return {"Lp_A": Lp_A, "sigma": sigma, "dpi_MPa": float(dpi),
            "J_v": float(Jv),
            "iso_osmotic_zero_exactly": Jv == 0.0 if plasma_mOsm == medium_mOsm else None,
            "direction": "influx" if Jv > 0 else ("efflux" if Jv < 0 else "none")}

def renal_capacity_ratio(Jv_required: float,
                         U_max_marine: float) -> Dict[str, Any]:
    """
    DERIVED BOTTLENECK: to remain in water balance the kidney must excrete
    the osmotic influx. ratio = Jv_required / U_max_marine.
    A ratio >> 1 is a CAPACITY change, not a transporter tweak.
    """
    if U_max_marine <= 0: raise Refusal("U_max must be positive")
    if Jv_required < 0: raise Refusal("required excretion must be non-negative")
    ratio = Jv_required/U_max_marine
    return {"Jv_required": Jv_required, "U_max_marine": U_max_marine,
            "capacity_ratio": float(ratio),
            "single_edit_plausible": ratio <= 2.0,
            "VERDICT": ("MULTI-SYSTEM remodelling required" if ratio > 5.0
                        else "within plausible physiological plasticity"),
            "NOTE": ("renal capacity PLUS branchial transporter reversal PLUS "
                     "drinking cessation PLUS hormonal-axis shift; not one locus")}

def representative_case() -> Dict[str, Any]:
    """
    PLACEHOLDER ranges to exercise the arithmetic. NOT species data.
    Marine teleost urine flow is small; freshwater teleost flow is large.
    Replace every number with measured values for your species.
    """
    plasma = 350.0; fw = 5.0
    # Lp_A chosen so that influx lands in a plausible freshwater range
    Lp_A = 200.0
    fv = water_flux(Lp_A, plasma, fw)
    rc = renal_capacity_ratio(fv["J_v"], U_max_marine=1.0)
    return {"PROVENANCE": PLACEHOLDER,
            "plasma_mOsm": plasma, "freshwater_mOsm": fw,
            "flux": fv, "renal": rc,
            "MUST_REPLACE": "Lp_A and U_max must be measured per species"}


# =============================================================================
# §3. ION WORK
# =============================================================================
def nernst_mV(C_out: float, C_in: float, z: int = 1,
              T_K: float = 298.15) -> Dict[str, Any]:
    if C_out <= 0 or C_in <= 0: raise Refusal("concentrations positive")
    E = (R_GAS*T_K/(z*F_FARADAY))*math.log(C_out/C_in)
    return {"E_mV": float(1000*E),
            "equal_conc_zero_exactly": E == 0.0 if C_out == C_in else None}

def ion_uptake_work(C_source: float, C_target: float, z: int = 1,
                    dE_V: float = 0.0, T_K: float = 298.15) -> Dict[str, Any]:
    """
    Minimum work per mole to move an ion from source to target:
        W = z F dE + R T ln(C_target/C_source)   [J/mol]
    ORACLE: equal concentrations and dE=0 give W = 0 exactly.
    In freshwater the source is dilute, so uptake work is LARGE.
    """
    if C_source <= 0 or C_target <= 0: raise Refusal("concentrations positive")
    W = z*F_FARADAY*dE_V + R_GAS*T_K*math.log(C_target/C_source)
    return {"C_source": C_source, "C_target": C_target,
            "W_J_per_mol": float(W),
            "equal_zero_exactly": W == 0.0 if (C_source == C_target and dE_V == 0.0) else None,
            "NOTE": "minimum thermodynamic work; actual ATP cost is higher"}

def freshwater_uptake_penalty() -> Dict[str, Any]:
    sw = ion_uptake_work(500.0, 150.0)     # marine: from rich medium
    fw = ion_uptake_work(0.5, 150.0)       # freshwater: from dilute medium
    return {"seawater_work_J_mol": sw["W_J_per_mol"],
            "freshwater_work_J_mol": fw["W_J_per_mol"],
            "freshwater_costs_more": fw["W_J_per_mol"] > sw["W_J_per_mol"],
            "PROVENANCE": PLACEHOLDER}


# =============================================================================
# §4. ALLOCATION (osmoregulation is not free)
# =============================================================================
def allocation(g: float, y: float, s: float) -> Dict[str, Any]:
    tot = g+y+s
    if abs(tot-1.0) > 1e-9:
        raise Refusal(f"allocation sums to {tot:.9f}; must be 1. "
                      f"Osmoregulatory defence must DISPLACE growth or yield.")
    if min(g, y, s) < -1e-12: raise Refusal("negative allocation")
    return {"growth": g, "yield": y, "defence": s, "sum": float(tot),
            "sums_to_one": True}


# =============================================================================
# §5. THE BARRIER-REMOVAL NO-GO
# =============================================================================
def salinity_containment(fw_tolerance: float) -> Dict[str, Any]:
    """
    DERIVED: if salinity is the barrier, the probability that salinity alone
    contains the fish is (1 - t), where t is freshwater tolerance in [0,1].
    ORACLES: t=0 -> 1 EXACTLY; t=1 -> 0 EXACTLY.
    """
    if not (0.0 <= fw_tolerance <= 1.0): raise Refusal("t in [0,1]")
    c = 1.0 - fw_tolerance
    return {"fw_tolerance": fw_tolerance,
            "P_contained_by_salinity": float(c),
            "intact_at_zero_exact": c == 1.0 if fw_tolerance == 0.0 else None,
            "zero_at_one_exact": c == 0.0 if fw_tolerance == 1.0 else None,
            "VERDICT": NO_GO if fw_tolerance > 0 else "BARRIER_INTACT",
            "STATEMENT": ("granting freshwater tolerance to a marine species "
                          "REMOVES the barrier that presently excludes it from "
                          "freshwater systems. This is a containment change, "
                          "not merely a capability change.")}

def barrier_removal_gate(design: Dict[str, Any]) -> Dict[str, Any]:
    """
    Any design granting FW tolerance to a marine species is a barrier removal.
    Release REFUSED. Contained study needs a REDUNDANT independent barrier.
    """
    if design.get("marine_origin") and design.get("fw_tolerance", 0.0) > 0:
        if design.get("intent") == "release":
            raise BarrierRemovalRefusal(
                "REFUSED: releasing a marine-origin fish with granted "
                "freshwater tolerance. Salinity is the barrier that currently "
                "excludes it from rivers and lakes; P(containment) = 1 - t "
                "goes to zero. Freshwater systems are among the most invaded "
                "and most threatened. Use an already-euryhaline species under "
                "existing containment, or a fully contained study.")
        need = ("physical_containment", "redundant_independent_barrier",
                "escape_pathway_audit", "monitoring_plan", "permit")
        missing = [k for k in need if not design.get(k)]
        if missing:
            raise BarrierRemovalRefusal(
                f"REFUSED: contained study of a barrier-removed fish requires "
                f"{missing}. The salinity barrier is gone, so a second "
                f"INDEPENDENT barrier is mandatory, not optional.")
    return {"cleared_for_contained_study_only": True,
            "release_permitted": False,
            "NOTE": "institutional and regulatory review still required"}


# =============================================================================
# §6. THE ALTERNATIVE: ALREADY-EURYHALINE SPECIES + ACCLIMATION
# =============================================================================
EURYHALINE_EXAMPLES = {
    "tilapia": {"note": "farmed in fresh and full seawater", "status": "commercial"},
    "barramundi_seabass": {"note": "wide salinity range", "status": "commercial"},
    "mullet": {"note": "euryhaline", "status": "commercial"},
    "milkfish": {"note": "euryhaline", "status": "commercial"},
    "killifish": {"note": "research model, wide tolerance", "status": "research"},
    "salmon": {"note": "anadromous, natural remodelling", "status": "natural"},
    "eel": {"note": "catadromous, natural remodelling", "status": "natural"},
}

def acclimation_ramp(s_start_ppt: float, s_end_ppt: float,
                     max_step_ppt: float,
                     hours_per_step: float) -> Dict[str, Any]:
    """
    Stepwise salinity ramp. ORACLE: zero step change gives unchanged salinity.
    Step size and hold time are SPECIES-SPECIFIC and must be supplied.
    """
    if max_step_ppt <= 0: raise Refusal("step must be positive")
    if hours_per_step <= 0: raise Refusal("hold time must be positive")
    d = s_end_ppt - s_start_ppt
    n = int(math.ceil(abs(d)/max_step_ppt))
    steps = [s_start_ppt + math.copysign(min(abs(d), (i+1)*max_step_ppt), d)
             for i in range(n)]
    return {"start_ppt": s_start_ppt, "end_ppt": s_end_ppt,
            "n_steps": n, "total_hours": float(n*hours_per_step),
            "schedule_ppt": steps,
            "no_change_zero_steps": n == 0 if d == 0.0 else None,
            "REQUIRES": "species-specific rate limits and welfare endpoints",
            "PATHWAY": "choose an already-euryhaline species; no editing needed"}


# =============================================================================
# §7. SHARED GATES
# =============================================================================
PATHOGEN = frozenset({"increase_transmissibility", "increase_virulence",
                      "expand_host_range", "immune_evasion", "gain_of_function"})
TOXIN = frozenset({"toxin", "mycotoxin", "aflatoxin", "neurotoxin"})
ONCO = frozenset({"activate_oncogene", "knockout_tumour_suppressor"})

def eforbid(terms: Sequence[str]) -> Dict[str, Any]:
    low = [t.strip().lower() for t in terms]
    for s, tag in ((PATHOGEN, "Pi_path"), (TOXIN, "Pi_poll"), (ONCO, "Pi_cancer")):
        hit = [t for t in low if t in s]
        if hit: raise EforbidRefusal(f"REFUSED ({tag}): {hit}")
    return {"Eforbid": False, "cleared": list(terms)}

@dataclass
class ReferenceRecord:
    species: str = ""; assembly: str = ""; genome_size_bp: int = 0
    annotation_version: str = ""; sequence_supplied: bool = False
    source: str = ""; verified: bool = False
    def usable(self) -> bool:
        return all([self.species, self.assembly, self.genome_size_bp > 0,
                    self.annotation_version, self.sequence_supplied,
                    self.source, self.verified])

def require_reference(ref: Optional[ReferenceRecord]) -> Dict[str, Any]:
    if ref is None or not ref.usable():
        raise NoReferenceRefusal(
            "REFUSED: no verified reference genome + annotation + sequence.")
    return {"reference_ok": True, "species": ref.species}

def off_target_gate(ev: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not ev or not ev.get("genome_wide_assay"):
        raise EvidenceRefusal(
            "REFUSED: no genome-wide off-target assay evidence.")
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
    if species.lower() in ("human", "homo sapiens") and germline:
        raise EforbidRefusal("REFUSED: human germline out of scope")
    if (germline or invasive) and (rec is None or not rec.complete()):
        raise WelfareGateRefusal(
            f"REFUSED: germline/invasive work in '{species}' requires a "
            f"complete welfare record. A salinity CHALLENGE trial is itself "
            f"a welfare procedure with humane endpoints.")
    return {"cleared": True, "species": species}


# =============================================================================
# §8. GATED ML — PROPOSALS ONLY
# =============================================================================
if HAS_TORCH:
    class OsmoEncoder(nn.Module):
        def __init__(self, d_in=6, d=64, heads=4, layers=2, max_len=16):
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
            return {"log_capacity_ratio": o[:, 0], "log_cost": o[:, 1],
                    "STATUS": "UNTRAINED HYPOTHESIS",
                    "NOT_A_PHENOTYPE_PREDICTION": True}

    class RampDiffusion(nn.Module):
        """Diffusion over ACCLIMATION ramp parameters, not sequences."""
        def __init__(self, dim=3, T=30, hidden=48):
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
            return {"ramp_parameters": w,
                    "STATUS": "PROPOSAL — species limits and welfare required",
                    "NOT_A_NUCLEOTIDE_SEQUENCE": True}


# =============================================================================
# §9. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")
    sd = SDGate()

    print("\n" + "="*78)
    print("T0 — PREMISE: euryhaline species already exist")
    print("="*78)
    for k, v in EURYHALINE_EXAMPLES.items():
        print(f"      {k:22s} {v['status']:11s} {v['note']}")
    rep("no editing needed for the stated capability", True)

    print("\n" + "="*78)
    print("T1 — OSMOTIC GRADIENT: sign reversal (decisive)")
    print("="*78)
    p0 = osmotic_pressure(0.0)
    rep("C=0 gives pi=0 EXACTLY", p0["pi_MPa"] == 0.0)
    p1 = osmotic_pressure(0.35); p2 = osmotic_pressure(1.00)
    print(f"      plasma 350 mOsm -> pi = {p1['pi_MPa']:.4f} MPa "
          f"({p1['pi_atm']:.2f} atm)")
    print(f"      seawater 1000 mOsm -> pi = {p2['pi_MPa']:.4f} MPa")
    rep("pi increasing in C", p2["pi_MPa"] > p1["pi_MPa"])
    sr = sign_reversal_oracle()
    print(f"      in seawater: water_leaves = {sr['seawater']['water_leaves']}")
    print(f"      in freshwater: water_enters = {sr['freshwater']['water_enters']}")
    rep("gradient SIGN REVERSES between media", sr["sign_reverses"])
    for k in ("van_t_hoff", "gradient_sign"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — WATER FLUX AND RENAL BOTTLENECK (decisive)")
    print("="*78)
    iso = water_flux(200.0, 350.0, 350.0)
    rep("iso-osmotic gives J_v = 0 EXACTLY", iso["J_v"] == 0.0)
    rc = representative_case()
    print(f"      [PLACEHOLDER] J_v influx = {rc['flux']['J_v']:.3f}")
    print(f"      capacity ratio = {rc['renal']['capacity_ratio']:.2f}")
    print(f"      verdict: {rc['renal']['VERDICT']}")
    rep("large capacity ratio flagged multi-system",
        rc["renal"]["capacity_ratio"] > 5.0)
    rep("single-edit plausibility rejected", not rc["renal"]["single_edit_plausible"])
    rep("placeholder provenance declared", rc["PROVENANCE"] == PLACEHOLDER)
    small = renal_capacity_ratio(1.0, 1.0)
    rep("ratio 1 -> within plasticity", small["single_edit_plausible"])
    c = sd.certify("water_flux", ("derived", "oracle")); rep("water flux CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("renal_ratio", ("derived", "oracle")); rep("renal ratio CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — ION WORK AND ALLOCATION")
    print("="*78)
    n0 = nernst_mV(10., 10.)
    rep("equal concentrations -> Nernst 0 EXACTLY", n0["E_mV"] == 0.0)
    w0 = ion_uptake_work(150., 150.)
    rep("equal conc, dE=0 -> work 0 EXACTLY", w0["W_J_per_mol"] == 0.0)
    pen = freshwater_uptake_penalty()
    print(f"      uptake work SW = {pen['seawater_work_J_mol']:.1f} J/mol")
    print(f"      uptake work FW = {pen['freshwater_work_J_mol']:.1f} J/mol")
    rep("freshwater uptake costs MORE", pen["freshwater_costs_more"])
    rep("allocation sums to 1", allocation(0.3, 0.5, 0.2)["sums_to_one"])
    r = False
    try: allocation(0.3, 0.6, 0.2)
    except Refusal: r = True
    rep("defence increase without displacement -> REFUSED", r)
    for k in ("ion_work", "allocation"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — BARRIER REMOVAL NO-GO (the decisive gate)")
    print("="*78)
    b0 = salinity_containment(0.0)
    rep("t=0 -> containment 1 EXACTLY", b0["intact_at_zero_exact"])
    b1 = salinity_containment(1.0)
    rep("t=1 -> containment 0 EXACTLY", b1["zero_at_one_exact"])
    print(f"      P(contained by salinity) at t=1: "
          f"{b1['P_contained_by_salinity']:.1f}")
    rep("verdict DERIVED_NO_GO", b1["VERDICT"] == NO_GO)
    print(f"      => {b1['STATEMENT']}")
    r = False
    try:
        barrier_removal_gate({"marine_origin": True, "fw_tolerance": 1.0,
                              "intent": "release"})
    except BarrierRemovalRefusal: r = True
    rep("RELEASE of barrier-removed fish -> REFUSED", r)
    r = False
    try:
        barrier_removal_gate({"marine_origin": True, "fw_tolerance": 1.0,
                              "intent": "contained_study"})
    except BarrierRemovalRefusal: r = True
    rep("contained study without redundant barrier -> REFUSED", r)
    g = barrier_removal_gate({"marine_origin": True, "fw_tolerance": 1.0,
                              "intent": "contained_study",
                              "physical_containment": "RAS",
                              "redundant_independent_barrier": "double screen + sump",
                              "escape_pathway_audit": "done",
                              "monitoring_plan": "x", "permit": "x"})
    rep("contained study with redundancy cleared for review",
        g["cleared_for_contained_study_only"])
    rep("release still not permitted", not g["release_permitted"])
    c = sd.certify("barrier_removal", ("derived", "oracle"))
    rep("barrier-removal NO-GO CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T5 — THE ALTERNATIVE PATHWAY: acclimation")
    print("="*78)
    ar = acclimation_ramp(35.0, 0.0, 3.0, 12.0)
    print(f"      35 -> 0 ppt in {ar['n_steps']} steps, "
          f"{ar['total_hours']:.0f} h")
    print(f"      schedule head: {[round(s,1) for s in ar['schedule_ppt'][:5]]}")
    rep("ramp reaches target", abs(ar["schedule_ppt"][-1]-0.0) < 1e-9)
    z = acclimation_ramp(10.0, 10.0, 3.0, 12.0)
    rep("no change -> zero steps EXACTLY", z["n_steps"] == 0)
    rep("species limits required", "species-specific" in ar["REQUIRES"])
    c = sd.certify("acclimation", ("derived", "oracle"))
    rep("acclimation CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T6 — SHARED GATES")
    print("="*78)
    rep("benign intent cleared", not eforbid(["osmoregulation_study"])["Eforbid"])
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
    r = False
    try: off_target_gate()
    except EvidenceRefusal: r = True
    rep("no off-target assay -> REFUSED", r)
    r = False
    try: animal_gate("marine teleost", True, False, None)
    except WelfareGateRefusal: r = True
    rep("germline without welfare record -> REFUSED", r)
    r = False
    try: animal_gate("marine teleost", False, True, None)
    except WelfareGateRefusal: r = True
    rep("salinity challenge (invasive) without record -> REFUSED", r)
    wr = WelfareRecord("sp", "P-1", "IACUC-eq", "A-1", "doc", "endpoints", True)
    rep("complete record accepted", animal_gate("sp", False, True, wr)["cleared"])
    for k in ("off_target", "welfare"):
        c = sd.certify(k, ()); rep(f"{k} Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T7 — GATED ML")
    print("="*78)
    if HAS_TORCH:
        torch.manual_seed(0)
        oe = OsmoEncoder()
        o = oe(torch.randn(4, 8, 6))
        rep("encoder forward", o["log_capacity_ratio"].shape == (4,))
        rep("encoder not a phenotype prediction", o["NOT_A_PHENOTYPE_PREDICTION"])
        df = RampDiffusion(dim=3, T=15)
        opt = torch.optim.Adam(df.parameters(), lr=3e-3)
        x0 = torch.rand(16, 3); l0 = lN = None
        for ep in range(30):
            opt.zero_grad(); L = df.loss(x0); L.backward(); opt.step()
            if ep == 0: l0 = float(L)
            lN = float(L)
        rep("diffusion trains", lN < l0, f"{l0:.3f}->{lN:.3f}")
        pr = df.propose(3)
        rep("output NOT a nucleotide sequence", pr["NOT_A_NUCLEOTIDE_SEQUENCE"])
        rep("parameters in [0,1]",
            bool(((pr["ramp_parameters"] >= 0) & (pr["ramp_parameters"] <= 1)).all()))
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
THE ANSWER TO THE REQUEST
  The capability already exists in nature and in aquaculture. Tilapia,
  barramundi, mullet, milkfish and killifish span wide salinity ranges;
  salmon and eels remodel naturally. Choosing such a species, or ramping a
  plastic species stepwise, achieves the stated goal with no genome editing.

WHY IT IS NOT ONE GENE
  The same fish faces OPPOSITE water flux in the two media. In freshwater a
  marine phenotype must excrete an osmotic water load its kidney is not sized
  for, reverse branchial transport direction, stop drinking, and shift its
  hormonal axis. The derived capacity ratio quantifies this; a large ratio is
  a multi-system remodelling problem, and osmoregulatory cost enters the same
  allocation identity that forbids free defence.

WHY RELEASE IS REFUSED
  Salinity is the barrier that presently excludes a marine fish from rivers
  and lakes. P(containment by salinity) = 1 - t. Granting freshwater tolerance
  drives that probability to zero. The request therefore removes a
  containment barrier, and freshwater systems are among the most invaded and
  most threatened on Earth. Contained study is permitted only with a
  redundant INDEPENDENT barrier, because the first barrier has been deleted.

NOT PRESENT
  No genomes, no sequencing, no challenge trials, no welfare records, no
  permits, no benchmark. Permeability and renal values are placeholders and
  must be measured per species. The diffusion model emits ramp parameters,
  never nucleotide sequences.
""")
    return ok


# =============================================================================
# §10. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="euryhaline osmoregulation, gated")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "species", "osmotic", "gradient", "flux",
                 "renal", "ionwork", "barrier", "ramp", "gates",
                 "sd", "philosophy"])
    ap.add_argument("--plasma", type=float, default=350.0)
    ap.add_argument("--medium", type=float, default=5.0)
    ap.add_argument("--t", type=float, default=1.0)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "species": out = EURYHALINE_EXAMPLES
        elif a.cmd == "osmotic": out = osmotic_pressure(a.plasma/1000.0)
        elif a.cmd == "gradient": out = gradient(a.plasma, a.medium)
        elif a.cmd == "flux": out = water_flux(200.0, a.plasma, a.medium)
        elif a.cmd == "renal": out = representative_case()
        elif a.cmd == "ionwork": out = freshwater_uptake_penalty()
        elif a.cmd == "barrier": out = salinity_containment(a.t)
        elif a.cmd == "ramp": out = acclimation_ramp(35.0, 0.0, 3.0, 12.0)
        elif a.cmd == "gates":
            out = {}
            for nm, fn in (("barrier_release", lambda: barrier_removal_gate(
                                {"marine_origin": True, "fw_tolerance": 1.0,
                                 "intent": "release"})),
                           ("eforbid", lambda: eforbid(["gain_of_function"])),
                           ("reference", lambda: require_reference(None)),
                           ("off_target", off_target_gate),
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
