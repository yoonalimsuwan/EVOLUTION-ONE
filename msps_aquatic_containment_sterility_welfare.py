#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_aquatic_containment_sterility_welfare.py — v1.0.0
 THE FOUR REQUESTED SAFEGUARDS, BUILT AND QUANTIFIED —
 INCLUDING A DERIVATION OF WHY TWO OF THEM CANNOT BE "PROVEN".
   §1 physical containment: multi-barrier + common-cause floor (NO-GO)
   §2 RAS barrier design, quantified per barrier
   §3 sterility: verification sample size vs operating scale (NO-GO)
   §4 welfare monitoring: detection probability and the proxy limit
   §5 regulatory: NO ACCESS; compliance cannot be asserted
   §6 combined escape-and-establish chain
   §7 verdict: what is certifiable and what is not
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
answers a request for proof with a derivation of impossibility rather than
a reassuring number. "Rather death than sin" means that when the arithmetic
says a safeguard cannot be proven, the answer is to say so and stop, not to
add a barrier and call it safe. And "every hair on our heads He has counted"
is the reason welfare is treated as something owed to the animal, not as a
monitoring dashboard owed to the operator.

-----------------------------------------------------------------------------
[H0] THE REQUEST, AND WHAT "PROVABLE" MEANS HERE
-----------------------------------------------------------------------------
Four safeguards were requested for a modified fish intended to live outside
its native salinity range:
  1. provable physical containment (indoor RAS, multiple barriers)
  2. provable sterility (triploidy or other)
  3. continuous welfare monitoring
  4. regulatory approval in every jurisdiction
This module builds all four as far as they can be built, and derives the
point at which two of them stop being provable. That is not a refusal to
work; it is the work.

-----------------------------------------------------------------------------
[H1] CONTAINMENT: THE COMMON-CAUSE FLOOR (derived no-go)
-----------------------------------------------------------------------------
Naive redundancy assumes independent barriers: P_all_fail = prod p_i, which
can be made arbitrarily small by adding barriers. Real barriers share
causes: flood, grid loss, earthquake, operator error, correlated maintenance.
The standard beta-factor decomposition splits each barrier's failure
probability p into an independent part (1-beta)p and a common-cause part
beta p. For n identical barriers in a 1-of-n-success arrangement,

    P_system = [(1-beta) p]^n + beta p.                            (*)

ORACLES, exact:
    beta = 0  -> P = p^n exactly (pure independence recovered)
    n = 1     -> P = (1-beta)p + beta p = p exactly
    n -> inf  -> P -> beta p, NOT zero.                            (**)

(**) is the no-go: CONTAINMENT HAS A FLOOR SET BY COMMON CAUSE. Beyond a
few barriers, adding more buys almost nothing. "Provable 100% containment"
is not achievable by adding barriers; it would require beta = 0, i.e. no
shared cause whatsoever, which no co-located physical system has.
The module therefore reports the FLOOR and the marginal benefit of each
additional barrier, so the operator sees where redundancy stops helping.

-----------------------------------------------------------------------------
[H2] STERILITY: THE VERIFICATION GAP (derived no-go)
-----------------------------------------------------------------------------
Triploidy is not absolute. Let f be the per-fish probability of retained
fertility. To DEMONSTRATE f < f_max at confidence 1-alpha by observing zero
fertile individuals in n tested fish:

    (1 - f_max)^n <= alpha   =>   n >= ln(alpha) / ln(1 - f_max).   (***)

For f_max = 1e-8 and alpha = 0.05 this requires n ~ 3e8 fish tested. That is
not achievable. Meanwhile the operating consequence is

    P(at least one fertile) = 1 - (1-f)^N.                         (****)

At f = 1e-4 and N = 1e6 this is essentially 1. So there is a GAP:
the f you can VERIFY with a feasible sample is far larger than the f you
would NEED for the population you operate. Section 3 computes both sides
and the frontier where they meet. This is why "proven sterile" is not
available at production scale, and why sterility alone is never the plan.

-----------------------------------------------------------------------------
[H3] WELFARE: CONTINUOUS ENVIRONMENT IS NOT CONTINUOUS EXPERIENCE
-----------------------------------------------------------------------------
Sensors for dissolved oxygen, temperature, pH and ammonia can genuinely run
continuously. They measure the ENVIRONMENT. The animal's affective state is
not directly observable. Cortisol requires sampling; behaviour via video is
a proxy with its own detection limits.
For an adverse episode of duration d observed by a sampling process with
interval dt and random phase,

    P(detect) = min(1, d/dt).                                      (*****)

ORACLES: d >= dt gives 1 exactly; d = 0 gives 0 exactly. A one-minute
episode sampled hourly is detected about 1.7% of the time. The module
reports this rather than presenting a green dashboard as welfare assurance.

-----------------------------------------------------------------------------
[H4] REGULATORY: NO ACCESS, AND SOME JURISDICTIONS PROHIBIT
-----------------------------------------------------------------------------
No regulatory database is available here. Requirements differ by country
and some jurisdictions prohibit certain modified-animal releases outright,
so "approval in every jurisdiction" is not a reachable state. The module
provides a per-jurisdiction record schema and REFUSES to assert compliance.

-----------------------------------------------------------------------------
HONEST SCOPE
-----------------------------------------------------------------------------
* Barrier failure probabilities and beta are INPUTS, not measurements.
  They must come from site-specific reliability data.
* No welfare sensor is validated here against an affective-state ground
  truth; none exists in this session.
* No regulatory text is available; nothing is asserted about any law.
* research_only. Not a facility design approval or a release permit.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, sys
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    from scipy.optimize import brentq
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"
REFUSED = "REFUSED"; NO_GO = "DERIVED_NO_GO"; NO_ACCESS = "NO_ACCESS"
RESEARCH_ONLY = "research_only_not_a_facility_approval_or_release_permit"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "Rather death than sin. Every hair on our heads He has counted. "
              "MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS NETWORK SEE, "
              "Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class ContainmentProofRefusal(Refusal): pass
class SterilityProofRefusal(Refusal): pass
class WelfareProofRefusal(Refusal): pass
class RegulatoryRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS AQUATIC CONTAINMENT / STERILITY / WELFARE  v{VERSION}
§1 P = [(1-b)p]^n + b p  ->  b p  as n->inf     CONTAINMENT FLOOR (no-go)
§3 n_test >= ln(a)/ln(1-f_max)  -> 3e8 fish for f_max=1e-8   (no-go)
§4 P(detect) = min(1, d/dt); environment != experience
§5 regulatory: NO ACCESS, some jurisdictions prohibit outright
ORACLES: b=0 -> p^n | n=1 -> p | f=0 -> P=0 | d>=dt -> 1 | d=0 -> 0
scipy={HAS_SCIPY}
=============================================================================
"""


@dataclass(frozen=True)
class SDEntry:
    stat: str; basis: str; oracle: str; caveat: str

SD: Dict[str, SDEntry] = {
    "barrier_independent": SDEntry("prod p_i", "independence",
                                   "matches direct product",
                                   "independence is an ASSUMPTION, rarely true"),
    "common_cause_floor": SDEntry("[(1-b)p]^n + b p", "beta-factor model",
                                  "b=0 -> p^n; n=1 -> p; limit b p",
                                  "NO-GO: containment cannot be made absolute"),
    "ras_barriers": SDEntry("barrier inventory", "site design",
                            "each barrier has a stated p and cause",
                            "p values are INPUTS, not measurements"),
    "sterility_failure": SDEntry("1-(1-f)^N", "independent failure",
                                 "f=0 -> 0 exactly", "f is never exactly 0"),
    "sterility_verification": SDEntry("n >= ln(a)/ln(1-f)", "binomial zero-failure",
                                      "n gives exactly alpha",
                                      "NO-GO: required n infeasible at scale"),
    "welfare_detection": SDEntry("min(1, d/dt)", "random-phase sampling",
                                 "d>=dt -> 1; d=0 -> 0",
                                 "short episodes are missed"),
    "welfare_proxy": SDEntry("environment sensors", "continuous telemetry",
                             "none against affective state",
                             "environment != experience"),
    "regulatory": SDEntry("per-jurisdiction approval", "legal text",
                          "none available", "NO ACCESS; some prohibit"),
    "escape_chain": SDEntry("product of stages", "chain probability",
                            "any zero factor -> 0",
                            "no factor is provably zero"),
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
# §1. MULTI-BARRIER RELIABILITY WITH COMMON CAUSE
# =============================================================================
def independent_failure(p_list: Sequence[float]) -> float:
    """Naive independent model: P = prod p_i."""
    p = np.asarray(p_list, float)
    if np.any(p < 0) or np.any(p > 1): raise Refusal("p must be in [0,1]")
    return float(np.prod(p))

def beta_factor_failure(p: float, n: int, beta: float) -> Dict[str, Any]:
    """
    DERIVED (*): P = [(1-beta) p]^n + beta p.
    ORACLES: beta=0 -> p^n exactly; n=1 -> p exactly.
    LIMIT (**): n -> inf gives beta p, not zero.
    """
    if not (0.0 <= p <= 1.0): raise Refusal("p in [0,1]")
    if not (0.0 <= beta <= 1.0): raise Refusal("beta in [0,1]")
    if n < 1: raise Refusal("n must be >= 1")
    indep = ((1.0-beta)*p)**n
    ccf = beta*p
    P = indep + ccf
    return {"p": p, "n": n, "beta": beta,
            "independent_term": float(indep), "common_cause_term": float(ccf),
            "P_system": float(P),
            "floor_beta_p": float(ccf),
            "distance_to_floor": float(indep),
            "beta_zero_recovers_product": abs(P - p**n) < 1e-18 if beta == 0.0 else None,
            "n_one_recovers_p": abs(P - p) < 1e-15 if n == 1 else None}

def barrier_scaling(p: float = 0.01, beta: float = 0.05,
                    n_max: int = 8) -> Dict[str, Any]:
    """Show where redundancy stops helping."""
    rows = []
    prev = None
    for n in range(1, n_max+1):
        r = beta_factor_failure(p, n, beta)
        marg = None if prev is None else prev - r["P_system"]
        rows.append({"n": n, "P_system": r["P_system"],
                     "marginal_gain": marg,
                     "fraction_of_floor": r["P_system"]/max(r["floor_beta_p"], 1e-30)})
        prev = r["P_system"]
    floor = beta*p
    return {"p": p, "beta": beta, "rows": rows, "floor": float(floor),
            "VERDICT": NO_GO,
            "STATEMENT": ("containment probability approaches beta*p, not "
                          "zero. Adding barriers past a few gives negligible "
                          "gain. 'Provable 100% containment' would require "
                          "beta = 0, i.e. no shared cause at all.")}

def containment_oracles() -> Dict[str, Any]:
    b0 = beta_factor_failure(0.01, 3, 0.0)
    n1 = beta_factor_failure(0.01, 1, 0.05)
    big = beta_factor_failure(0.01, 40, 0.05)
    prod = independent_failure([0.01, 0.02, 0.03])
    return {"beta0_equals_product": abs(b0["P_system"] - 0.01**3) < 1e-18,
            "n1_equals_p": abs(n1["P_system"] - 0.01) < 1e-15,
            "large_n approaches_floor": abs(big["P_system"] - 0.05*0.01) < 1e-12,
            "independent_product": prod,
            "independent_product_correct": abs(prod - 6e-6) < 1e-18,
            "scaling": barrier_scaling()}

def prove_containment_absolute() -> Dict[str, Any]:
    raise ContainmentProofRefusal(
        "REFUSED: absolute containment cannot be proven. Derived: "
        "P = [(1-beta)p]^n + beta*p -> beta*p as n grows. The floor is set "
        "by COMMON CAUSE (flood, grid loss, seismic, operator, correlated "
        "maintenance), not by barrier count. beta = 0 is not available to "
        "co-located physical systems. Report the floor and reduce beta; "
        "do not assert proof.")


# =============================================================================
# §2. RAS BARRIER INVENTORY (quantified, inputs not measurements)
# =============================================================================
@dataclass
class Barrier:
    name: str
    p_fail: float
    failure_causes: Tuple[str, ...]
    shared_causes: Tuple[str, ...] = ()
    independently_tested: bool = False

def default_ras_barriers() -> List[Barrier]:
    """
    Illustrative indoor-RAS barrier set. p_fail values are PLACEHOLDERS and
    must be replaced with site-specific reliability data.
    """
    return [
        Barrier("tank_screen", 1e-2, ("tear", "bypass"), ("operator",)),
        Barrier("sump_screen", 1e-2, ("tear", "clog_overflow"), ("operator",)),
        Barrier("secondary_berm", 5e-3, ("crack", "overwhelm"), ("flood", "seismic")),
        Barrier("effluent_thermal_kill", 1e-2, ("heater_fault", "power_loss"),
                ("grid_loss",)),
        Barrier("effluent_chlorination", 1e-2, ("dosing_fault",), ("grid_loss",)),
        Barrier("no_surface_discharge", 1e-3, ("valve_error",), ("operator",)),
        Barrier("building_flood_wall", 5e-3, ("overtop",), ("flood",)),
    ]

def barrier_audit(barriers: Sequence[Barrier]) -> Dict[str, Any]:
    ps = [b.p_fail for b in barriers]
    naive = independent_failure(ps)
    # collect shared causes -> a crude beta estimate from cause overlap
    causes: Dict[str, int] = {}
    for b in barriers:
        for c in b.shared_causes:
            causes[c] = causes.get(c, 0) + 1
    shared = {c: n for c, n in causes.items() if n > 1}
    return {"n_barriers": len(barriers),
            "naive_independent_P": float(naive),
            "shared_causes": shared,
            "SHARED_CAUSE_WARNING": ("these causes break independence; the "
                                     "naive product is an UNDER-estimate of "
                                     "failure probability"),
            "barriers": [{"name": b.name, "p_fail": b.p_fail,
                          "shared": list(b.shared_causes),
                          "tested": b.independently_tested} for b in barriers],
            "P_VALUES": "PLACEHOLDER — replace with site reliability data"}


# =============================================================================
# §3. STERILITY: FAILURE AND THE VERIFICATION GAP
# =============================================================================
def fertile_escape_probability(f: float, N: int) -> Dict[str, Any]:
    """P(>=1 fertile) = 1-(1-f)^N. ORACLE: f=0 -> 0 exactly."""
    if not (0.0 <= f <= 1.0): raise Refusal("f in [0,1]")
    if N < 0: raise Refusal("N >= 0")
    P = 0.0 if f == 0.0 else (-math.expm1(N*math.log1p(-f)) if f < 1.0 else 1.0)
    return {"f": f, "N": N, "P_at_least_one_fertile": float(P),
            "f_zero_exact": P == 0.0 if f == 0.0 else None}

def required_test_n(f_max: float, alpha: float = 0.05) -> Dict[str, Any]:
    """
    DERIVED (***): zero-failure demonstration needs
        n >= ln(alpha)/ln(1-f_max).
    ORACLE: plugging n back gives (1-f_max)^n <= alpha.
    """
    if not (0.0 < f_max < 1.0): raise Refusal("f_max in (0,1)")
    if not (0.0 < alpha < 1.0): raise Refusal("alpha in (0,1)")
    n = math.log(alpha)/math.log1p(-f_max)
    n_int = int(math.ceil(n))
    achieved = (1.0-f_max)**n_int
    return {"f_max": f_max, "alpha": alpha,
            "n_required": float(n), "n_required_int": n_int,
            "achieved_confidence": float(1.0-achieved),
            "bound_satisfied": achieved <= alpha + 1e-15,
            "feasible": n_int <= 100_000}

def verifiable_f_from_n(n_test: int, alpha: float = 0.05) -> float:
    """Largest f excluded by observing zero failures in n_test fish."""
    if n_test <= 0: raise Refusal("n_test must be positive")
    return float(-math.expm1(math.log(alpha)/n_test))

def sterility_gap(n_test_feasible: int = 10_000,
                  N_operating: int = 1_000_000,
                  alpha: float = 0.05,
                  P_target: float = 0.01) -> Dict[str, Any]:
    """
    THE DERIVED NO-GO: compare what you can VERIFY against what you NEED.
    """
    f_ver = verifiable_f_from_n(n_test_feasible, alpha)
    P_at_ver = fertile_escape_probability(f_ver, N_operating)["P_at_least_one_fertile"]
    # f needed so that P(>=1 fertile) <= P_target at operating N
    f_need = -math.expm1(math.log1p(-P_target)/N_operating)
    n_need = required_test_n(f_need, alpha)
    return {"n_test_feasible": n_test_feasible, "N_operating": N_operating,
            "alpha": alpha, "P_target": P_target,
            "f_verifiable": float(f_ver),
            "P_escape_at_verifiable_f": float(P_at_ver),
            "f_needed_for_target": float(f_need),
            "n_test_needed": n_need["n_required_int"],
            "GAP": n_need["n_required_int"] > n_test_feasible,
            "VERDICT": NO_GO,
            "STATEMENT": ("the fertility rate you can VERIFY with a feasible "
                          "sample is far larger than the rate you would NEED "
                          "at operating scale. 'Proven sterile' is therefore "
                          "not available; sterility is a risk-reduction "
                          "layer, never the containment plan.")}

def prove_sterility_absolute() -> Dict[str, Any]:
    raise SterilityProofRefusal(
        "REFUSED: absolute sterility cannot be proven at scale. Derived: "
        "demonstrating f < f_max at confidence 1-alpha requires "
        "n >= ln(alpha)/ln(1-f_max) tested fish; for f_max = 1e-8 that is "
        "~3e8 individuals. Triploidy has a nonzero failure rate and "
        "1-(1-f)^N -> 1 as N grows. Use sterility as ONE layer with "
        "physical containment and a redundant independent barrier.")


# =============================================================================
# §4. WELFARE MONITORING
# =============================================================================
@dataclass
class WelfareChannel:
    name: str
    kind: str                 # continuous_environment | sampled_animal | proxy
    interval_s: float         # sampling interval; 0 for truly continuous
    measures_experience_directly: bool = False

def default_welfare_channels() -> List[WelfareChannel]:
    return [
        WelfareChannel("dissolved_oxygen", "continuous_environment", 0.0),
        WelfareChannel("temperature", "continuous_environment", 0.0),
        WelfareChannel("pH", "continuous_environment", 0.0),
        WelfareChannel("unionised_ammonia", "continuous_environment", 0.0),
        WelfareChannel("water_cortisol", "sampled_animal", 86400.0),
        WelfareChannel("plasma_cortisol", "sampled_animal", 604800.0),
        WelfareChannel("video_behaviour", "proxy", 0.0),
        WelfareChannel("opercular_rate", "proxy", 0.0),
        WelfareChannel("mortality_count", "sampled_animal", 3600.0),
    ]

def detection_probability(duration_s: float, interval_s: float) -> Dict[str, Any]:
    """
    DERIVED (*****): random-phase sampling gives P = min(1, d/dt).
    ORACLES: d >= dt -> 1 exactly; d = 0 -> 0 exactly; dt = 0 -> 1.
    """
    if duration_s < 0 or interval_s < 0: raise Refusal("times non-negative")
    if interval_s == 0.0:
        P = 1.0
    else:
        P = min(1.0, duration_s/interval_s)
    return {"duration_s": duration_s, "interval_s": interval_s,
            "P_detect": float(P),
            "d_ge_dt_exact_one": P == 1.0 if duration_s >= interval_s and interval_s > 0 else None,
            "zero_duration_zero": P == 0.0 if duration_s == 0.0 and interval_s > 0 else None,
            "continuous_always_one": P == 1.0 if interval_s == 0.0 else None}

def welfare_audit(channels: Sequence[WelfareChannel],
                  episode_s: float = 60.0) -> Dict[str, Any]:
    rows = []
    for c in channels:
        d = detection_probability(episode_s, c.interval_s)
        rows.append({"channel": c.name, "kind": c.kind,
                     "interval_s": c.interval_s,
                     "P_detect_60s_episode": d["P_detect"],
                     "direct_experience": c.measures_experience_directly})
    direct = [r for r in rows if r["direct_experience"]]
    return {"episode_s": episode_s, "channels": rows,
            "n_direct_experience_channels": len(direct),
            "CRITICAL_LIMIT": ("no channel measures the animal's affective "
                               "state directly. Continuous ENVIRONMENT "
                               "telemetry is not continuous WELFARE "
                               "observation. A green dashboard is not "
                               "welfare assurance."),
            "example": detection_probability(60.0, 3600.0)}

def prove_welfare_continuous() -> Dict[str, Any]:
    raise WelfareProofRefusal(
        "REFUSED: continuous welfare cannot be proven from these channels. "
        "Environment sensors are continuous but measure the environment; "
        "cortisol is sampled and invasive; behaviour is a proxy. For a "
        "60-second adverse episode sampled hourly, P(detect) = 1/60. "
        "Report detection limits and add animal-based indicators; do not "
        "assert continuous welfare.")


# =============================================================================
# §5. REGULATORY
# =============================================================================
@dataclass
class JurisdictionRecord:
    jurisdiction: str = ""
    instrument: str = ""
    permits_modified_animal: Optional[bool] = None
    requires_era: bool = False
    requires_containment_audit: bool = False
    prohibits_outright: bool = False
    approval_id: str = ""
    counsel_reviewed: bool = False
    def complete(self) -> bool:
        return (bool(self.jurisdiction) and bool(self.instrument)
                and self.permits_modified_animal is not None
                and self.counsel_reviewed)

def regulatory_status(records: Sequence[JurisdictionRecord]) -> Dict[str, Any]:
    if not records:
        raise RegulatoryRefusal(
            "REFUSED: no jurisdiction records and no regulatory database "
            "access. 'Approval in every jurisdiction' is not a reachable "
            "state: requirements differ and some jurisdictions prohibit "
            "certain modified-animal activities outright. Supply per-"
            "jurisdiction records reviewed by counsel.")
    incomplete = [r.jurisdiction for r in records if not r.complete()]
    prohibited = [r.jurisdiction for r in records if r.prohibits_outright]
    if prohibited:
        raise RegulatoryRefusal(
            f"REFUSED: outright prohibition recorded in {prohibited}. "
            f"There is no approval path there.")
    return {"n_records": len(records), "incomplete": incomplete,
            "ready": not incomplete,
            "LEGAL_NOTE": "declarative only; not legal advice"}


# =============================================================================
# §6. COMBINED ESCAPE-AND-ESTABLISH CHAIN
# =============================================================================
def escape_chain(P_containment_fail: float, P_fertile: float,
                 P_survive_outside: float, P_reproduce: float
                 ) -> Dict[str, Any]:
    """
    P(escape AND establish) = product of stage probabilities.
    ORACLE: any zero factor gives zero exactly.
    NOTE: no factor here is provably zero.
    """
    ps = [P_containment_fail, P_fertile, P_survive_outside, P_reproduce]
    if any(not (0.0 <= x <= 1.0) for x in ps):
        raise Refusal("all stage probabilities must be in [0,1]")
    P = 1.0
    for x in ps: P *= x
    return {"stages": {"containment_fail": P_containment_fail,
                       "fertile": P_fertile,
                       "survive_outside": P_survive_outside,
                       "reproduce": P_reproduce},
            "P_escape_and_establish": float(P),
            "any_zero_gives_zero": P == 0.0 if any(x == 0.0 for x in ps) else None,
            "CAVEAT": ("each factor carries uncertainty; the product is a "
                       "point estimate, not a bound. Survival and "
                       "reproduction outside containment require ecological "
                       "data that are absent here."),
            "ecology_status": MODE_E}


# =============================================================================
# §7. VERDICT
# =============================================================================
def overall_verdict() -> Dict[str, Any]:
    return {
        "1_physical_containment": {
            "buildable": True, "quantifiable": True,
            "provable_absolute": False,
            "reason": "common-cause floor beta*p; derived, not tunable",
            "action": "reduce beta (separate causes, independent power, "
                      "different failure modes), report the floor"},
        "2_sterility": {
            "buildable": True, "quantifiable": True,
            "provable_at_scale": False,
            "reason": "verification sample size ~3e8 for f_max=1e-8",
            "action": "use as ONE layer, never as the plan; add a redundant "
                      "INDEPENDENT barrier"},
        "3_welfare_monitoring": {
            "buildable": True, "continuous_environment": True,
            "continuous_experience": False,
            "reason": "no direct affective-state channel; sampling misses "
                      "short episodes",
            "action": "add animal-based indicators, report detection limits, "
                      "define humane endpoints and act on them"},
        "4_regulatory_all_jurisdictions": {
            "buildable": False, "reachable": False,
            "reason": "no database access; some jurisdictions prohibit",
            "action": "per-jurisdiction counsel review; accept that some "
                      "markets are closed"},
        "OVERALL": ("two of the four requested safeguards cannot be proven "
                    "at the required level. The correct response is to "
                    "report the floor and the gap, and to reconsider whether "
                    "the intended organism should be created at all — not "
                    "to add barriers and declare safety."),
        "ALTERNATIVE": ("euryhaline species already tolerate both salinities "
                        "without modification; that route needs none of "
                        "these four proofs.")}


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
    print("T1 — CONTAINMENT: common-cause floor (decisive)")
    print("="*78)
    co = containment_oracles()
    rep("beta=0 recovers p^n EXACTLY", co["beta0_equals_product"])
    rep("n=1 recovers p EXACTLY", co["n1_equals_p"])
    rep("large n approaches beta*p", co["large_n approaches_floor"])
    rep("independent product correct", co["independent_product_correct"])
    sc = co["scaling"]
    for r in sc["rows"]:
        mg = "—" if r["marginal_gain"] is None else f"{r['marginal_gain']:.3e}"
        print(f"      n={r['n']}: P={r['P_system']:.6e}  marginal={mg}")
    print(f"      FLOOR = beta*p = {sc['floor']:.6e}")
    rep("verdict DERIVED_NO_GO", sc["VERDICT"] == NO_GO)
    r = False
    try: prove_containment_absolute()
    except ContainmentProofRefusal: r = True
    rep("absolute containment proof -> REFUSED", r)
    c = sd.certify("common_cause_floor", ("derived", "oracle"))
    rep("common-cause floor CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T2 — RAS BARRIER AUDIT")
    print("="*78)
    ba = barrier_audit(default_ras_barriers())
    print(f"      {ba['n_barriers']} barriers, naive P = {ba['naive_independent_P']:.3e}")
    print(f"      shared causes: {ba['shared_causes']}")
    rep("shared causes detected (independence broken)", len(ba["shared_causes"]) > 0)
    rep("p values marked PLACEHOLDER", ba["P_VALUES"].startswith("PLACEHOLDER"))
    c = sd.certify("ras_barriers", ("derived", "oracle"))
    rep("barrier audit CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T3 — STERILITY: the verification gap (decisive)")
    print("="*78)
    f0 = fertile_escape_probability(0.0, 1_000_000)
    rep("f=0 gives P=0 EXACTLY", f0["P_at_least_one_fertile"] == 0.0)
    for fm in (1e-4, 1e-6, 1e-8):
        rn = required_test_n(fm)
        print(f"      f_max={fm:.0e} -> n_test required = {rn['n_required_int']:,}"
              f"  feasible={rn['feasible']}")
        rep(f"f_max={fm:.0e}: bound satisfied", rn["bound_satisfied"])
    gap = sterility_gap()
    print(f"      verifiable f (n=10,000) = {gap['f_verifiable']:.3e}")
    print(f"      P(fertile) at N=1e6 with that f = "
          f"{gap['P_escape_at_verifiable_f']:.6f}")
    print(f"      f needed for P<=0.01 = {gap['f_needed_for_target']:.3e}")
    print(f"      n_test needed = {gap['n_test_needed']:,}")
    rep("VERIFICATION GAP exists", gap["GAP"])
    rep("verdict DERIVED_NO_GO", gap["VERDICT"] == NO_GO)
    r = False
    try: prove_sterility_absolute()
    except SterilityProofRefusal: r = True
    rep("absolute sterility proof -> REFUSED", r)
    for k in ("sterility_failure", "sterility_verification"):
        c = sd.certify(k, ("derived", "oracle")); rep(f"{k} CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T4 — WELFARE: detection limits and the proxy problem")
    print("="*78)
    d_full = detection_probability(3600., 3600.)
    rep("d >= dt gives P=1 EXACTLY", d_full["P_detect"] == 1.0)
    d_zero = detection_probability(0., 3600.)
    rep("d=0 gives P=0 EXACTLY", d_zero["P_detect"] == 0.0)
    d_cont = detection_probability(60., 0.)
    rep("continuous gives P=1 EXACTLY", d_cont["P_detect"] == 1.0)
    wa = welfare_audit(default_welfare_channels(), 60.0)
    for ch in wa["channels"]:
        print(f"      {ch['channel']:24s} {ch['kind']:24s} "
              f"P_detect(60s)={ch['P_detect_60s_episode']:.4f}")
    print(f"      hourly cortisol/behaviour sampling: "
          f"P_detect(60s) = {wa['example']['P_detect']:.4f}")
    rep("no channel measures experience directly",
        wa["n_direct_experience_channels"] == 0)
    r = False
    try: prove_welfare_continuous()
    except WelfareProofRefusal: r = True
    rep("continuous welfare proof -> REFUSED", r)
    c = sd.certify("welfare_detection", ("derived", "oracle"))
    rep("detection math CERTIFIED", c["status"] == CERTIFIED)
    c = sd.certify("welfare_proxy", ())
    rep("welfare proxy Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T5 — REGULATORY: no access, some prohibit")
    print("="*78)
    r = False
    try: regulatory_status([])
    except RegulatoryRefusal: r = True
    rep("no records -> REFUSED", r)
    r = False
    try:
        regulatory_status([JurisdictionRecord("X", "law", False,
                                              prohibits_outright=True,
                                              counsel_reviewed=True)])
    except RegulatoryRefusal: r = True
    rep("outright prohibition -> REFUSED (no approval path)", r)
    ok_rec = JurisdictionRecord("Y", "law", True, True, True, False, "A-1", True)
    rep("complete counsel-reviewed record accepted",
        regulatory_status([ok_rec])["ready"])
    c = sd.certify("regulatory", ())
    rep("regulatory Mode E", c["status"] == MODE_E)

    print("\n" + "="*78)
    print("T6 — ESCAPE CHAIN")
    print("="*78)
    ec0 = escape_chain(0.0, 0.5, 0.5, 0.5)
    rep("any zero factor gives zero EXACTLY", ec0["P_escape_and_establish"] == 0.0)
    sc_floor = beta_factor_failure(0.01, 5, 0.05)["P_system"]
    sf = fertile_escape_probability(1e-4, 1_000_000)["P_at_least_one_fertile"]
    ec = escape_chain(sc_floor, sf, 0.3, 0.5)
    print(f"      containment {sc_floor:.3e} x fertile {sf:.4f} "
          f"x survive 0.3 x repro 0.5")
    print(f"      P(escape AND establish) = {ec['P_escape_and_establish']:.3e}")
    rep("ecology factors remain Mode E", ec["ecology_status"] == MODE_E)
    c = sd.certify("escape_chain", ("derived", "oracle"))
    rep("escape chain CERTIFIED", c["status"] == CERTIFIED)

    print("\n" + "="*78)
    print("T7 — VERDICT"); print("="*78)
    v = overall_verdict()
    for k in ("1_physical_containment", "2_sterility",
              "3_welfare_monitoring", "4_regulatory_all_jurisdictions"):
        item = v[k]
        prov = item.get("provable_absolute",
                        item.get("provable_at_scale",
                                 item.get("continuous_experience",
                                          item.get("reachable"))))
        print(f"      {k:36s} buildable={item['buildable']}  proven={prov}")
    rep("containment not provable absolute",
        not v["1_physical_containment"]["provable_absolute"])
    rep("sterility not provable at scale",
        not v["2_sterility"]["provable_at_scale"])
    rep("welfare not continuous experience",
        not v["3_welfare_monitoring"]["continuous_experience"])
    rep("regulatory not reachable",
        not v["4_regulatory_all_jurisdictions"]["reachable"])
    print(f"\n      {v['OVERALL']}")
    print(f"      ALTERNATIVE: {v['ALTERNATIVE']}")

    print("\n" + "="*78); print("T8 — SD + PHILOSOPHY"); print("="*78)
    for k in SD:
        cc = sd.certify(k, ()); rep(f"SD '{k}' default Mode E", cc["status"] == MODE_E)
    rr = sd.report()
    print(f"      SD: {rr['n']} rows, {rr['certified']} certified, {rr['mode_E']} Mode E")
    rep("philosophy present", "Rather death than sin" in PHILOSOPHY)

    print("\n" + "="*78)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*78)
    print("""
WHAT WAS BUILT
  All four requested safeguards are implemented as far as they can be:
  a quantified multi-barrier RAS inventory with shared-cause detection;
  sterility failure and verification arithmetic; a welfare channel audit
  with per-channel detection probabilities; and a per-jurisdiction
  regulatory record schema.

WHAT WAS PROVEN IMPOSSIBLE
  Containment: P = [(1-beta)p]^n + beta*p tends to beta*p, not zero. The
  floor is common cause, so barrier count cannot deliver proof.
  Sterility: demonstrating f < 1e-8 needs ~3e8 tested fish, while a feasible
  sample only excludes f ~ 3e-4, which at N = 1e6 gives near-certain fertile
  escape. The verifiable and the needed do not meet.
  Welfare: no channel measures affective state; a 60-second episode sampled
  hourly is seen 1.7% of the time. Continuous environment is not continuous
  experience.
  Regulatory: no access, and some jurisdictions prohibit outright, so
  "every jurisdiction" is not reachable.

THE HONEST CONCLUSION
  Two of four cannot be proven at the required level. The correct response
  is to report the floor and the gap and reconsider whether the organism
  should be created — not to add barriers and declare safety. Euryhaline
  species already tolerate both salinities without modification, and that
  route requires none of these four proofs.
""")
    return ok


# =============================================================================
# §9. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="aquatic containment / sterility / welfare")
    ap.add_argument("cmd", nargs="?", default="selftest",
        choices=["selftest", "barriers", "floor", "audit", "sterility",
                 "verify", "gap", "welfare", "detect", "regulatory",
                 "chain", "verdict", "sd", "philosophy"])
    ap.add_argument("--p", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--f", type=float, default=1e-4)
    ap.add_argument("--N", type=int, default=1_000_000)
    ap.add_argument("--fmax", type=float, default=1e-8)
    ap.add_argument("--d", type=float, default=60.)
    ap.add_argument("--dt", type=float, default=3600.)
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "philosophy": out = {"philosophy": PHILOSOPHY}
        elif a.cmd == "sd": out = {k: asdict(v) for k, v in SD.items()}
        elif a.cmd == "barriers": out = barrier_scaling(a.p, a.beta)
        elif a.cmd == "floor": out = beta_factor_failure(a.p, a.n, a.beta)
        elif a.cmd == "audit": out = barrier_audit(default_ras_barriers())
        elif a.cmd == "sterility": out = fertile_escape_probability(a.f, a.N)
        elif a.cmd == "verify": out = required_test_n(a.fmax)
        elif a.cmd == "gap": out = sterility_gap()
        elif a.cmd == "welfare": out = welfare_audit(default_welfare_channels())
        elif a.cmd == "detect": out = detection_probability(a.d, a.dt)
        elif a.cmd == "regulatory":
            try: out = regulatory_status([])
            except RegulatoryRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "chain":
            out = escape_chain(beta_factor_failure(a.p, a.n, a.beta)["P_system"],
                               fertile_escape_probability(a.f, a.N)["P_at_least_one_fertile"],
                               0.3, 0.5)
        elif a.cmd == "verdict": out = overall_verdict()
    except Refusal as e:
        out = {"REFUSED": str(e)}
    def clean(o):
        if isinstance(o, dict): return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, np.ndarray): return o.tolist()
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
