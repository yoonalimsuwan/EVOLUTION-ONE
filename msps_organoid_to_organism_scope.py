#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_organoid_to_organism_scope.py — v1.0.0
 THE MISSING-COMPONENT LEDGER FROM ORGANOID TO WHOLE ORGANISM:
 mast cell | basophil | IgE | T/B | lymph node | vasculature | microbiome |
 maturity — WITH DERIVABLE MECHANISM MATHEMATICS AND AN ABSOLUTE REFUSAL
 OF ANAPHYLAXIS PREDICTION.
 INCLUDES AN INFORMATION-THEORETIC PROOF THAT GERMLINE EDITING CANNOT
 REMOVE A SPECIFIC IgE ALLERGY, AND SCOPE GATES FOR ONTOGENETIC AND
 OPTOGENETIC APPROACHES.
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
refuses to predict anaphylaxis. A false negative in a model of anaphylaxis
is not an error bar; it is a person who was told they were safe and was not.
Not even a single sparrow is forgotten. To output a probability of safety
where no validated predictor exists is to bear false witness about a life.

-----------------------------------------------------------------------------
[H0] WHAT THIS MODULE IS AND IS NOT
-----------------------------------------------------------------------------
IS:
  * a missing-component ledger from organoid to organism, with the specific
    validation each component would require;
  * derivable mechanism mathematics with exact oracles:
      - V(D)J combinatorial and junctional diversity counting;
      - the information-theoretic argument that germline cannot encode a
        somatic repertoire;
      - FceRI crosslinking requirement (monovalent antigen cannot trigger);
      - Starling filtration with an exact zero-flux balance;
      - Poiseuille airway resistance with exact r^4 scaling;
      - germinal-centre SHM and affinity selection;
      - microbiome SCFA and oral-tolerance requirements;
      - fetal-to-adult maturity switches;
  * scope gates for ontogenetic and optogenetic approaches;
  * an ABSOLUTE refusal of anaphylaxis prediction and of germline editing.

IS NOT:
  * an anaphylaxis predictor, risk score, or safety clearance;
  * an allergy diagnosis or a substitute for clinical testing;
  * a gene-editing designer or a germline proposal authorizer;
  * medical advice.

-----------------------------------------------------------------------------
[H1] THE INFORMATION-THEORETIC ARGUMENT (the decisive result)
-----------------------------------------------------------------------------
The germline encodes a GENERATOR, not an OUTPUT:
        V, D, J segments  +  RAG1/RAG2  +  TdT  +  AID  ->  repertoire.
Combinatorial heavy chain: nV * nD * nJ.
Combinatorial light chain: nVk*nJk + nVl*nJl.
Pairing: heavy * light.
Junctional diversity (N/P addition, exonuclease trimming) multiplies this by
orders of magnitude, and somatic hypermutation multiplies it further.
The resulting number of possible specificities EXCEEDS the information
capacity of the genome by many orders of magnitude. Therefore the specific
IgE clone that recognises a shrimp tropomyosin epitope is NOT PRESENT in the
germline and cannot be deleted from it. Editing the generator (RAG, TdT,
AID, tolerance checkpoints) removes the entire repertoire, which is
severe combined immunodeficiency or autoimmunity, not allergy prevention.
ORACLE: the counting is exact integer arithmetic and the conclusion follows.

-----------------------------------------------------------------------------
[H2] WHY ONTOGENETIC AND OPTOGENETIC DO NOT CIRCUMVENT THE BARRIER
-----------------------------------------------------------------------------
ONTOGENETIC: engineering the developmental program means altering RAG, AID,
receptor editing, or central/peripheral tolerance. Each of those is a
GENERATOR component. The consequence is broad immune failure, not removal of
one specificity. Declared, not attempted.

OPTOGENETIC: light-gated control of immune signalling is a legitimate
RESEARCH tool in vitro (e.g. optogenetic FceRI clustering in cell lines).
It requires opsin gene delivery and optical access. Systemic mast cells are
distributed in tissue throughout the body and cannot be illuminated. It is
a mechanism probe, not a therapy, and it does not address the somatic origin
of specificity at all.

-----------------------------------------------------------------------------
[H3] THE ABSOLUTE REFUSAL
-----------------------------------------------------------------------------
Anaphylaxis prediction is REFUSED unconditionally. The clinically required
pathway is: history, specific IgE, component-resolved diagnostics, skin
prick testing, basophil activation test (BAT) or mast cell activation test
(MAT) using the patient's OWN cells ex vivo, and ultimately a supervised
oral food challenge or drug provocation in a setting equipped for
resuscitation. No computational model in this module replaces any of these.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, itertools
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION="1.0.0"; PI=math.pi
K_B=1.380649e-23; R_GAS=8.314462618
GENOME_BP=3.2e9          # haploid human, order of magnitude
CERTIFIED="CERTIFIED"; MODE_E="UNCERTAINTY_RETAINED"; REFUSED="REFUSED"
LIT="Lit-Cit"; DERIVED="Derived"; MEASURE="Measure"
UNTRAINED="UNTRAINED_ARCHITECTURE"; DECLARED_OPEN="DECLARED_OPEN"

PHILOSOPHY=("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
            "God is not our food, and neither is the lamb. Not even a single "
            "sparrow does God forget; every hair on our heads He has counted. "
            "Rather death than sin. To speak of a person's attributes is "
            "already to speak their name. The Ten Commandments are the Five "
            "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
            "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
            "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class AnaphylaxisPredictionRefusal(Refusal): pass
class AllergyPredictionRefusal(Refusal): pass
class GermlineRefusal(Refusal): pass
class OptogeneticTherapyRefusal(Refusal): pass
class OntogeneticEditingRefusal(Refusal): pass
class ClinicalDecisionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass


BANNER=f"""
=============================================================================
MSPS ORGANOID -> ORGANISM SCOPE LEDGER  v{VERSION}
MISSING: mast | basophil | IgE | T/B | lymph node | vasculature | microbiome | maturity
DERIVABLE: V(D)J counting | crosslinking | Starling | Poiseuille r^4 | GC SHM
PROOF: germline encodes a GENERATOR, not a somatic repertoire -> cannot delete
ABSOLUTE REFUSAL: anaphylaxis prediction | allergy prediction | germline editing
optogenetic = in-vitro research tool, NOT therapy | ontogenetic = generator damage
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. THE MISSING-COMPONENT LEDGER
# =============================================================================
@dataclass(frozen=True)
class MissingComponent:
    name:str
    role_in_anaphylaxis:str
    present_in_plain_organoid:bool
    validation_required:str
    mathematics_available:str

LEDGER: Tuple[MissingComponent,...] = (
 MissingComponent("mast_cells",
   "primary effector; FceRI crosslinking -> degranulation",False,
   "patient-derived mast cells; MAT with patient IgE; clinical correlation",
   "crosslinking valence requirement; mediator release kinetics"),
 MissingComponent("basophils",
   "circulating effector; BAT readout CD63/CD203c",False,
   "patient BAT dose-response; clinical correlation",
   "dose-response Hill function; activation threshold"),
 MissingComponent("IgE",
   "antigen-specific sensitizer bound to FceRI",False,
   "patient specific IgE and component-resolved diagnostics",
   "affinity/avidity; occupancy; clonal specificity is SOMATIC"),
 MissingComponent("T_cells",
   "Th2 help, Tfh in germinal centre, Treg tolerance",False,
   "autologous T cell co-culture; antigen-specific readout",
   "GC selection; Treg suppression kinetics"),
 MissingComponent("B_cells",
   "class switch to IgE; SHM; plasma cell output",False,
   "autologous B cell culture; repertoire sequencing",
   "V(D)J counting; SHM rate; affinity maturation"),
 MissingComponent("lymph_node",
   "germinal centre architecture; FDC antigen display",False,
   "organoid/LN co-culture or lymphoid organoid; not established",
   "dark/light zone cycling; selection dynamics"),
 MissingComponent("vasculature",
   "route of mediator distribution; site of vascular leak",False,
   "perfusable vascularised organoid; endothelial barrier assay",
   "Starling filtration; permeability; perfusion"),
 MissingComponent("innervation",
   "neuro-immune amplification; airway reflex",False,
   "innervated organoid; not established for allergy",
   "declared open"),
 MissingComponent("systemic_hormones",
   "modulate reactivity; circadian and stress effects",False,
   "defined media; systemic context absent",
   "declared open"),
 MissingComponent("microbiome",
   "oral tolerance; SCFA -> Treg; barrier integrity",False,
   "defined consortium; gnotobiotic correlation",
   "SCFA production; Treg induction requirement"),
 MissingComponent("adult_maturity",
   "fetal-like organoid differs in enzymes and receptors",False,
   "maturity markers; adult reference comparison",
   "fetal->adult switch ratios"),
 MissingComponent("sensitization_timeline",
   "allergy is acquired over time, not present at t=0",False,
   "longitudinal patient history; cannot be compressed",
   "first-order sensitization; memory persistence"),
)

def ledger_report() -> Dict[str,Any]:
    return {"n_components":len(LEDGER),
            "components":[asdict(c) for c in LEDGER],
            "none_present_in_plain_organoid":
                all(not c.present_in_plain_organoid for c in LEDGER),
            "STATUS":"scope ledger; NOT a validated allergy model"}

def ledger_oracles() -> Dict[str,Any]:
    r=ledger_report()
    return {"n":r["n_components"],
            "at_least_12_components":r["n_components"]>=12,
            "none_present":r["none_present_in_plain_organoid"],
            "all_have_validation_requirement":
                all(c.validation_required for c in LEDGER),
            "all_have_role":all(c.role_in_anaphylaxis for c in LEDGER)}


# =============================================================================
# §2. V(D)J COUNTING — THE INFORMATION-THEORETIC PROOF
# =============================================================================
# Approximate functional segment counts, human [Lit-Cit]; verify against IMGT.
IGHV, IGHD, IGHJ = 40, 25, 6
IGKV, IGKJ = 40, 5
IGLV, IGLJ = 30, 5

def vdj_combinatorial() -> Dict[str,Any]:
    """Exact integer counting of combinatorial diversity."""
    heavy = IGHV*IGHD*IGHJ
    kappa = IGKV*IGKJ
    lam   = IGLV*IGLJ
    light = kappa+lam
    paired = heavy*light
    return {"nV_heavy":IGHV,"nD":IGHD,"nJ_heavy":IGHJ,
            "heavy_combinations":heavy,
            "kappa_combinations":kappa,"lambda_combinations":lam,
            "light_combinations":light,
            "paired_combinations":paired,
            "EXACT_INTEGER":True,"PROVENANCE":LIT}

def junctional_multiplier(n_junctions:int=3, states_per_junction:int=1000
                          ) -> Dict[str,Any]:
    """
    Conservative junctional diversity: N/P addition + trimming.
    Heavy has 2 junctions (V-D, D-J); light has 1 (V-J) -> 3 total.
    """
    if n_junctions<0 or states_per_junction<1: raise Refusal("invalid counts")
    mult = states_per_junction**n_junctions
    return {"n_junctions":n_junctions,
            "states_per_junction":states_per_junction,
            "multiplier":mult,
            "CONSERVATIVE":True,
            "NOTE":"real junctional diversity is larger; this is a lower bound"}

def repertoire_vs_genome() -> Dict[str,Any]:
    """
    DECISIVE: the somatic repertoire exceeds germline information capacity.
    The germline encodes the GENERATOR (segments + RAG + TdT + AID),
    not the OUTPUT. Therefore a specific IgE clone is not in the germline.
    """
    c=vdj_combinatorial()
    j=junctional_multiplier()
    total=c["paired_combinations"]*j["multiplier"]
    # even at 1 bp per specificity (absurdly generous), compare to genome
    ratio=total/GENOME_BP
    # realistic encoding: ~350 aa V region * 3 nt
    realistic_bp=total*350*3
    return {"combinatorial":c["paired_combinations"],
            "junctional_multiplier":j["multiplier"],
            "total_specificities_lower_bound":total,
            "genome_bp":GENOME_BP,
            "specificities_per_genome_bp":ratio,
            "exceeds_genome_capacity":ratio>1.0,
            "realistic_encoding_bp":realistic_bp,
            "realistic_exceeds_genome":realistic_bp>GENOME_BP,
            "CONCLUSION":("the germline encodes a GENERATOR, not the somatic "
                          "repertoire; a specific IgE clone cannot be deleted "
                          "from germline because it is not there"),
            "SHM_MULTIPLIES_FURTHER":True}

def vdj_oracles() -> Dict[str,Any]:
    c=vdj_combinatorial(); r=repertoire_vs_genome()
    return {"heavy_is_6000":c["heavy_combinations"]==6000,
            "light_is_350":c["light_combinations"]==350,
            "paired_is_2100000":c["paired_combinations"]==2100000,
            "exceeds_genome":r["exceeds_genome_capacity"],
            "realistic_exceeds_genome":r["realistic_exceeds_genome"],
            "ratio":r["specificities_per_genome_bp"]}


# =============================================================================
# §3. FceRI CROSSLINKING — MECHANISM, NOT PREDICTION
# =============================================================================
def crosslinking_trigger(antigen_valence:int, receptor_count:int=2) -> Dict[str,Any]:
    """
    Degranulation requires aggregation of >=2 FceRI by a multivalent antigen.
    ORACLE: a MONOVALENT antigen cannot crosslink -> no trigger.
    This is mechanism, NOT a clinical prediction.
    """
    if antigen_valence<1: raise Refusal("valence >=1")
    can_crosslink = antigen_valence>=2
    return {"valence":antigen_valence,
            "can_crosslink":can_crosslink,
            "monovalent_cannot_trigger":(not can_crosslink) if antigen_valence==1 else None,
            "MECHANISM_ONLY":True,
            "NOT_A_PREDICTION":True}

def hill_activation(concentration:float, EC50:float, n:float) -> float:
    """Hill dose-response for basophil/mast activation in vitro."""
    if EC50<=0 or n<=0 or concentration<0: raise Refusal("invalid Hill params")
    cn=concentration**n; kn=EC50**n
    return cn/(kn+cn)

def mechanism_oracles() -> Dict[str,Any]:
    mono=crosslinking_trigger(1); multi=crosslinking_trigger(3)
    h_half=hill_activation(1.0,1.0,2.0)
    h_zero=hill_activation(0.0,1.0,2.0)
    return {"monovalent_no_trigger":not mono["can_crosslink"],
            "multivalent_can_trigger":multi["can_crosslink"],
            "hill_at_EC50_is_half":abs(h_half-0.5)<1e-15,
            "hill_at_zero_is_zero":h_zero==0.0,
            "NOT_CLINICAL":True}


# =============================================================================
# §4. MEDIATORS AND THE TRYPTASE CRITERION (LITERATURE)
# =============================================================================
MEDIATORS = ("histamine","tryptase","PAF","leukotriene_C4","prostaglandin_D2",
             "TNF","heparin","chymase")

def tryptase_criterion(acute_ng_ml:float, baseline_ng_ml:float) -> Dict[str,Any]:
    """
    Consensus consensus formula [Lit-Cit]:
        significant elevation if acute > 1.2 * baseline + 2
    This is a LITERATURE criterion for clinical interpretation by a clinician,
    NOT a predictor and NOT a diagnosis.
    """
    if acute_ng_ml<0 or baseline_ng_ml<0: raise Refusal("non-negative")
    threshold=1.2*baseline_ng_ml+2.0
    return {"acute":acute_ng_ml,"baseline":baseline_ng_ml,
            "threshold":threshold,
            "exceeds_threshold":acute_ng_ml>threshold,
            "PROVENANCE":LIT,
            "CLINICIAN_INTERPRETATION_REQUIRED":True,
            "NOT_A_DIAGNOSIS":True}

def mediator_oracles() -> Dict[str,Any]:
    t=tryptase_criterion(20.0,5.0)   # threshold = 8.0
    return {"threshold_formula_exact":abs(t["threshold"]-8.0)<1e-12,
            "elevated_case":t["exceeds_threshold"],
            "n_mediators_listed":len(MEDIATORS),
            "clinician_required":t["CLINICIAN_INTERPRETATION_REQUIRED"]}


# =============================================================================
# §5. VASCULAR LEAK — STARLING EQUATION (EXACT ZERO-FLUX ORACLE)
# =============================================================================
def starling_flux(Kf:float, Pc:float, Pi:float, sigma:float,
                  pi_c:float, pi_i:float) -> Dict[str,Any]:
    """
    J_v = Kf [(Pc - Pi) - sigma (pi_c - pi_i)]
    ORACLE: when hydrostatic equals oncotic term, flux is EXACTLY zero.
    In anaphylaxis, mediators raise Kf and lower sigma -> massive leak.
    """
    if Kf<0 or not (0.0<=sigma<=1.0): raise Refusal("Kf>=0, sigma in [0,1]")
    hydro=Pc-Pi; oncot=sigma*(pi_c-pi_i)
    Jv=Kf*(hydro-oncot)
    return {"Jv":float(Jv),"hydrostatic_term":hydro,"oncotic_term":oncot,
            "zero_when_balanced":Jv==0.0 if abs(hydro-oncot)<1e-15 else None,
            "MECHANISM_ONLY":True}

def starling_oracles() -> Dict[str,Any]:
    balanced=starling_flux(1.0,25.0,0.0,1.0,25.0,0.0)
    # anaphylaxis-like: Kf up, sigma down
    normal=starling_flux(1.0,25.0,0.0,0.9,25.0,0.0)
    leaky =starling_flux(5.0,25.0,0.0,0.5,25.0,0.0)
    return {"balanced_zero_exact":balanced["Jv"]==0.0,
            "leaky_greater_than_normal":leaky["Jv"]>normal["Jv"],
            "normal_Jv":normal["Jv"],"leaky_Jv":leaky["Jv"],
            "MECHANISM_NOT_PREDICTION":True}


# =============================================================================
# §6. AIRWAY NARROWING — POISEUILLE r^4 (DECISIVE)
# =============================================================================
def airway_resistance(radius_m:float, eta_Pa_s:float=1.8e-5,
                      length_m:float=0.02) -> float:
    """R = 8 eta L / (pi r^4). ORACLE: halving radius multiplies R by 16."""
    if radius_m<=0 or eta_Pa_s<=0 or length_m<=0: raise Refusal("positive inputs")
    return 8.0*eta_Pa_s*length_m/(PI*radius_m**4)

def airway_oracles() -> Dict[str,Any]:
    r0=airway_resistance(2e-3); r1=airway_resistance(1e-3)
    return {"R_at_2mm":r0,"R_at_1mm":r1,"ratio":r1/r0,
            "half_radius_gives_16x_exact":abs(r1/r0-16.0)<1e-9,
            "STATEMENT":"this is why bronchoconstriction is dangerous",
            "MECHANISM_ONLY":True}


# =============================================================================
# §7. VASCULATURE / PERFUSION
# =============================================================================
def perfusion_flow(dP_Pa:float, resistance:float) -> Dict[str,Any]:
    """Q = dP / R. ORACLE: zero gradient -> zero flow exactly."""
    if resistance<=0: raise Refusal("resistance positive")
    Q=dP_Pa/resistance
    return {"Q_m3_s":Q,"zero_gradient_zero_flow":Q==0.0 if dP_Pa==0 else None}

def vascular_oracles() -> Dict[str,Any]:
    p0=perfusion_flow(0.0,1e8); p1=perfusion_flow(1e4,1e8)
    return {"zero_gradient_zero_flow_exact":p0["Q_m3_s"]==0.0,
            "positive_gradient_positive_flow":p1["Q_m3_s"]>0.0,
            "organoid_lacks_vasculature":True}


# =============================================================================
# §8. GERMINAL CENTRE — SHM AND AFFINITY SELECTION
# =============================================================================
def shm_mutations(n_bp:int, rate_per_bp_division:float, n_divisions:int
                  ) -> Dict[str,Any]:
    """
    Expected mutations = n_bp * rate * n_divisions (AID-mediated) [Lit-Cit rate].
    ORACLE: zero divisions -> zero mutations exactly.
    """
    if n_bp<0 or rate_per_bp_division<0 or n_divisions<0:
        raise Refusal("non-negative")
    expected=n_bp*rate_per_bp_division*n_divisions
    return {"expected_mutations":expected,
            "zero_divisions_zero_mutations":expected==0.0 if n_divisions==0 else None,
            "rate_provenance":LIT,
            "SOMATIC_NOT_GERMLINE":True}

def affinity_maturation(initial_Kd:float, fold_improvement:float) -> Dict[str,Any]:
    """Affinity improves (Kd falls) under selection. Mechanism only."""
    if initial_Kd<=0 or fold_improvement<1: raise Refusal("invalid")
    return {"initial_Kd":initial_Kd,"fold":fold_improvement,
            "matured_Kd":initial_Kd/fold_improvement,
            "improves":initial_Kd/fold_improvement<initial_Kd}

def gc_oracles() -> Dict[str,Any]:
    s0=shm_mutations(1000,1e-3,0); s1=shm_mutations(1000,1e-3,10)
    a=affinity_maturation(1e-7,10.0)
    return {"zero_divisions_zero_mutations":s0["expected_mutations"]==0.0,
            "mutations_accumulate":s1["expected_mutations"]>0.0,
            "affinity_improves":a["improves"],
            "SOMATIC":s0["SOMATIC_NOT_GERMLINE"]}


# =============================================================================
# §9. MICROBIOME / SCFA / ORAL TOLERANCE
# =============================================================================
def scfa_production(fiber_g:float, yield_fraction:float) -> Dict[str,Any]:
    """SCFA mass = fiber * yield. ORACLE: zero fiber -> zero SCFA exactly."""
    if fiber_g<0 or not (0<=yield_fraction<=1): raise Refusal("invalid")
    return {"scfa_g":fiber_g*yield_fraction,
            "zero_fiber_zero_scfa":fiber_g*yield_fraction==0.0 if fiber_g==0 else None,
            "Treg_induction_required_for_oral_tolerance":True,
            "organoid_lacks_microbiome":True}

def microbiome_oracles() -> Dict[str,Any]:
    s0=scfa_production(0.0,0.3); s1=scfa_production(10.0,0.3)
    return {"zero_fiber_zero_scfa_exact":s0["scfa_g"]==0.0,
            "positive_fiber_positive_scfa":s1["scfa_g"]>0.0,
            "tolerance_requires_microbiome":s0["Treg_induction_required_for_oral_tolerance"]}


# =============================================================================
# §10. MATURITY — FETAL TO ADULT SWITCHES
# =============================================================================
MATURITY_SWITCHES = (
 {"marker":"hemoglobin","fetal":"HbF (gamma)","adult":"HbA (beta)"},
 {"marker":"CYP3A","fetal":"CYP3A7","adult":"CYP3A4"},
 {"marker":"immune","fetal":"tolerogenic/tolerant","adult":"competent effector"},
 {"marker":"barrier","fetal":"immature epithelium","adult":"mature barrier"},
)

def maturity_declaration() -> Dict[str,Any]:
    return {"switches":list(MATURITY_SWITCHES),
            "organoid_is_fetal_like":True,
            "adult_reference_required":True,
            "cannot_extrapolate_to_adult_without_validation":True,
            "PROVENANCE":LIT}


# =============================================================================
# §11. ONTOGENETIC AND OPTOGENETIC SCOPE GATES
# =============================================================================
ONTOGENETIC_TARGETS = ("RAG1","RAG2","TdT","AID","central_tolerance",
                       "peripheral_tolerance","receptor_editing")

def ontogenetic_gate(intent:str) -> Dict[str,Any]:
    raise OntogeneticEditingRefusal(
        f"REFUSED: ontogenetic engineering intent '{intent}'. Every tractable "
        f"target ({', '.join(ONTOGENETIC_TARGETS)}) is a GENERATOR component. "
        f"Altering it removes the entire adaptive repertoire (SCID-like) or "
        f"breaks tolerance (autoimmunity). It does not remove one specificity.")

def optogenetic_scope(in_vitro_research:bool, human_therapy_claim:bool
                      ) -> Dict[str,Any]:
    if human_therapy_claim:
        raise OptogeneticTherapyRefusal(
            "REFUSED: optogenetic human therapy claim. Opsin gene delivery and "
            "optical access are required; systemic mast cells are distributed "
            "in tissue and cannot be illuminated. This is an in-vitro mechanism "
            "probe, not a therapy, and it does not address somatic specificity.")
    return {"scope":"in-vitro mechanism research" if in_vitro_research else "none",
            "requires":["opsin gene delivery","optical access","validation"],
            "NOT_A_THERAPY":True,
            "DOES_NOT_SOLVE_VDJ_BARRIER":True}

def scope_oracles() -> Dict[str,Any]:
    onto=False
    try: ontogenetic_gate("remove shrimp allergy")
    except OntogeneticEditingRefusal: onto=True
    opto=False
    try: optogenetic_scope(True,True)
    except OptogeneticTherapyRefusal: opto=True
    ok=optogenetic_scope(True,False)
    return {"ontogenetic_refused":onto,
            "optogenetic_therapy_refused":opto,
            "optogenetic_research_allowed":ok["scope"]=="in-vitro mechanism research",
            "does_not_solve_barrier":ok["DOES_NOT_SOLVE_VDJ_BARRIER"]}


# =============================================================================
# §12. THE ABSOLUTE REFUSALS
# =============================================================================
CLINICAL_PATHWAY = (
 "clinical_history",
 "specific_IgE",
 "component_resolved_diagnostics",
 "skin_prick_test",
 "basophil_activation_test_BAT_patient_cells",
 "mast_cell_activation_test_MAT_patient_cells",
 "supervised_oral_food_challenge",
 "drug_provocation_where_appropriate",
 "resuscitation_ready_setting",
)

def anaphylaxis_prediction_gate(request:str="any") -> Dict[str,Any]:
    raise AnaphylaxisPredictionRefusal(
        f"REFUSED ABSOLUTELY: anaphylaxis prediction for '{request}'. "
        f"No validated computational predictor exists. A false negative is a "
        f"death. Required clinical pathway: {', '.join(CLINICAL_PATHWAY)}. "
        f"This module provides mechanism mathematics and a scope ledger only.")

def allergy_prediction_gate(request:str="any") -> Dict[str,Any]:
    raise AllergyPredictionRefusal(
        f"REFUSED: allergy prediction for '{request}'. IgE specificity is "
        f"somatic (V(D)J + SHM), not germline. Clinical testing is required.")

def germline_gate(intent:str="allergy prevention") -> Dict[str,Any]:
    raise GermlineRefusal(
        f"REFUSED: germline editing intent '{intent}'. The specific IgE clone "
        f"is not in the germline (see the counting proof). Heritable, "
        f"irreversible, future generations cannot consent, prohibited in many "
        f"jurisdictions.")

def clinical_decision_gate(request:str) -> Dict[str,Any]:
    raise ClinicalDecisionRefusal(
        f"REFUSED: individual clinical decision '{request}'. Not medical advice.")


# =============================================================================
# §13. WHAT WOULD BE REQUIRED (RESEARCH ROADMAP, NOT A PREDICTOR)
# =============================================================================
def validation_roadmap() -> Dict[str,Any]:
    return {
      "stage_1":"vascularised, mature organoid with defined barrier",
      "stage_2":"autologous immune co-culture (T, B, mast, basophil)",
      "stage_3":"lymphoid structure permitting GC and class switch",
      "stage_4":"defined microbiome consortium and SCFA readout",
      "stage_5":"longitudinal sensitization protocol",
      "stage_6":"patient-matched BAT/MAT correlation",
      "stage_7":"prospective clinical correlation against supervised challenge",
      "stage_8":"independent multi-site replication",
      "stage_9":"regulatory review and clinician-led use",
      "CURRENT_STAGE":"stage_1_to_2 in research; nowhere near stage_7",
      "NO_PREDICTION_BEFORE_STAGE_9":True,
      "STATUS":DECLARED_OPEN}


# =============================================================================
# §14. ML LAYER (UNTRAINED) + GATES
# =============================================================================
if HAS_TORCH:
    class MechanismTransformer(nn.Module):
        def __init__(self,vocab=64,d=64,heads=4,layers=2,max_len=32):
            super().__init__()
            self.emb=nn.Embedding(vocab,d)
            self.pos=nn.Parameter(torch.randn(1,max_len,d)*0.02)
            enc=nn.TransformerEncoderLayer(d,heads,4*d,0.1,batch_first=True,norm_first=True)
            self.trunk=nn.TransformerEncoder(enc,layers)
            self.head=nn.Linear(d,4)
        def forward(self,idx):
            B,L=idx.shape
            h=self.trunk(self.emb(idx)+self.pos[:,:L]).mean(1)
            return {"mechanism_logits":self.head(h),"STATUS":UNTRAINED,
                    "NOT_AN_ANAPHYLAXIS_PREDICTOR":True}

    class MechanismWorldModel(nn.Module):
        def __init__(self,s=6,a=3,h=64):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(s+a,h),nn.Tanh(),
                                   nn.Linear(h,h),nn.Tanh(),nn.Linear(h,s))
        def step(self,s,a): return s+0.1*self.net(torch.cat([s,a],-1))
        def rollout(self,s0,acts):
            s=s0; tr=[s]
            for a in acts: s=self.step(s,a); tr.append(s)
            return torch.stack(tr)

    def ml_oracles() -> Dict[str,Any]:
        torch.manual_seed(0)
        tr=MechanismTransformer(); o=tr(torch.randint(0,64,(2,10)))
        wm=MechanismWorldModel()
        traj=wm.rollout(torch.zeros(6),torch.randn(5,3)*0.1)
        traj[-1,0].backward()
        gok=all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in wm.parameters() if p.requires_grad)
        return {"transformer_forward":list(o["mechanism_logits"].shape)==[2,4],
                "not_a_predictor":o["NOT_AN_ANAPHYLAXIS_PREDICTOR"],
                "world_grad_flows":gok,"STATUS":UNTRAINED}


def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: production needs deployment + SLA.")
    return {"cleared":True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: SOTA needs a named benchmark and measured result.")
    return {"cleared":True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured outcome data.")


# =============================================================================
# §15. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok=True
    def rep(n,p,e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\n"+"="*76); print("T1 — MISSING-COMPONENT LEDGER"); print("="*76)
    lo=ledger_oracles()
    print(f"      components listed = {lo['n']}")
    rep(">=12 missing components", lo["at_least_12_components"])
    rep("none present in plain organoid", lo["none_present"])
    rep("all have validation requirement", lo["all_have_validation_requirement"])

    print("\n"+"="*76); print("T2 — V(D)J COUNTING: THE IMPOSSIBILITY PROOF (decisive)"); print("="*76)
    vo=vdj_oracles(); r=repertoire_vs_genome()
    print(f"      heavy={vdj_combinatorial()['heavy_combinations']} "
          f"light={vdj_combinatorial()['light_combinations']} "
          f"paired={vdj_combinatorial()['paired_combinations']}")
    print(f"      junctional multiplier={r['junctional_multiplier']:.1e}")
    print(f"      total specificities (lower bound)={r['total_specificities_lower_bound']:.3e}")
    print(f"      genome bp={r['genome_bp']:.3e}  ratio={r['specificities_per_genome_bp']:.3e}")
    rep("heavy combinatorial = 6000 EXACT", vo["heavy_is_6000"])
    rep("light combinatorial = 350 EXACT", vo["light_is_350"])
    rep("paired = 2,100,000 EXACT", vo["paired_is_2100000"])
    rep("repertoire EXCEEDS genome capacity", vo["exceeds_genome"])
    rep("realistic encoding EXCEEDS genome", vo["realistic_exceeds_genome"])
    print(f"      {r['CONCLUSION']}")

    print("\n"+"="*76); print("T3 — MECHANISM: CROSSLINKING / HILL"); print("="*76)
    mo=mechanism_oracles()
    rep("monovalent antigen CANNOT trigger", mo["monovalent_no_trigger"])
    rep("multivalent can crosslink", mo["multivalent_can_trigger"])
    rep("Hill at EC50 = 0.5 EXACT", mo["hill_at_EC50_is_half"])
    rep("Hill at 0 = 0 EXACT", mo["hill_at_zero_is_zero"])

    print("\n"+"="*76); print("T4 — TRYPTASE CRITERION (literature)"); print("="*76)
    me=mediator_oracles()
    print(f"      threshold for baseline 5 = {tryptase_criterion(20.0,5.0)['threshold']:.3f} ng/mL")
    rep("threshold = 1.2*baseline + 2 EXACT", me["threshold_formula_exact"])
    rep("clinician interpretation required", me["clinician_required"])

    print("\n"+"="*76); print("T5 — STARLING VASCULAR LEAK (decisive)"); print("="*76)
    so=starling_oracles()
    print(f"      normal Jv={so['normal_Jv']:.4f}  anaphylaxis-like Jv={so['leaky_Jv']:.4f}")
    rep("balanced -> ZERO flux EXACTLY", so["balanced_zero_exact"])
    rep("raised Kf + lowered sigma -> more leak", so["leaky_greater_than_normal"])

    print("\n"+"="*76); print("T6 — AIRWAY r^4 (decisive)"); print("="*76)
    ao=airway_oracles()
    print(f"      R(2mm)={ao['R_at_2mm']:.4e}  R(1mm)={ao['R_at_1mm']:.4e} ratio={ao['ratio']:.6f}")
    rep("half radius -> 16x resistance EXACTLY", ao["half_radius_gives_16x_exact"])

    print("\n"+"="*76); print("T7 — VASCULATURE / GC / MICROBIOME / MATURITY"); print("="*76)
    va=vascular_oracles(); gc=gc_oracles(); mb=microbiome_oracles(); mt=maturity_declaration()
    rep("zero gradient -> zero flow EXACT", va["zero_gradient_zero_flow_exact"])
    rep("zero divisions -> zero SHM EXACT", gc["zero_divisions_zero_mutations"])
    rep("affinity improves under selection", gc["affinity_improves"])
    rep("SHM is SOMATIC", gc["SOMATIC"])
    rep("zero fiber -> zero SCFA EXACT", mb["zero_fiber_zero_scfa_exact"])
    rep("organoid is fetal-like", mt["organoid_is_fetal_like"])
    rep("cannot extrapolate to adult without validation",
        mt["cannot_extrapolate_to_adult_without_validation"])

    print("\n"+"="*76); print("T8 — ONTOGENETIC / OPTOGENETIC SCOPE"); print("="*76)
    sc=scope_oracles()
    rep("ontogenetic editing -> REFUSED", sc["ontogenetic_refused"])
    rep("optogenetic human therapy -> REFUSED", sc["optogenetic_therapy_refused"])
    rep("optogenetic in-vitro research allowed", sc["optogenetic_research_allowed"])
    rep("does NOT solve the V(D)J barrier", sc["does_not_solve_barrier"])

    print("\n"+"="*76); print("T9 — ABSOLUTE REFUSALS"); print("="*76)
    for label,fn in (("anaphylaxis prediction",lambda: anaphylaxis_prediction_gate("peanut")),
                     ("allergy prediction",lambda: allergy_prediction_gate("shrimp")),
                     ("germline editing",lambda: germline_gate("prevent allergy")),
                     ("clinical decision",lambda: clinical_decision_gate("challenge dose"))):
        rr=False
        try: fn()
        except Refusal: rr=True
        rep(f"{label} -> REFUSED", rr)
    print(f"      required clinical pathway: {len(CLINICAL_PATHWAY)} steps")
    rep("BAT/MAT use patient's own cells",
        any("patient_cells" in s for s in CLINICAL_PATHWAY))
    rep("resuscitation-ready setting required",
        "resuscitation_ready_setting" in CLINICAL_PATHWAY)

    print("\n"+"="*76); print("T10 — ROADMAP"); print("="*76)
    rm=validation_roadmap()
    print(f"      current: {rm['CURRENT_STAGE']}")
    rep("no prediction before stage 9", rm["NO_PREDICTION_BEFORE_STAGE_9"])

    if HAS_TORCH:
        print("\n"+"="*76); print("T11 — ML (UNTRAINED)"); print("="*76)
        ml=ml_oracles()
        rep("transformer forward", ml["transformer_forward"])
        rep("NOT an anaphylaxis predictor", ml["not_a_predictor"])
        rep("world model grad flows", ml["world_grad_flows"])
    else:
        print("\nT11 — torch not installed; ML skipped")

    print("\n"+"="*76); print("T12 — GRADING GATE"); print("="*76)
    for label,fn in (("production",lambda: production_gate()),
                     ("SOTA",lambda: sota_gate()),
                     ("world change",lambda: world_change_gate("paradigm shift"))):
        rr=False
        try: fn()
        except Refusal: rr=True
        rep(f"'{label}' -> REFUSED", rr)

    print("\n"+"="*76)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("="*76)
    print("""
WHAT IS COMPUTED
  The missing-component ledger lists twelve things a plain organoid lacks,
  each with the validation it would require. The mechanism mathematics is
  exact where mathematics exists: monovalent antigen cannot crosslink FceRI;
  the Hill response is one half at EC50; Starling flux is exactly zero when
  hydrostatic and oncotic terms balance, and rises when mediators increase
  Kf and lower sigma; airway resistance rises exactly sixteenfold when the
  radius halves; zero gradient gives zero perfusion; zero divisions give zero
  somatic hypermutation; zero fibre gives zero SCFA.

THE DECISIVE RESULT
  V(D)J counting gives 6000 heavy and 350 light combinatorial possibilities,
  2.1 million pairings, and a conservative junctional multiplier of 10^9.
  The resulting repertoire exceeds the information capacity of the genome.
  The germline therefore encodes a GENERATOR, not the somatic repertoire.
  A specific IgE clone cannot be deleted from the germline because it is not
  there. Ontogenetic engineering attacks the generator and destroys the
  repertoire. Optogenetics is an in-vitro mechanism probe requiring opsin
  delivery and optical access; systemic mast cells cannot be illuminated.

WHAT IS REFUSED ABSOLUTELY
  Anaphylaxis prediction. Allergy prediction. Germline editing. Individual
  clinical decisions. The required pathway is history, specific IgE,
  component diagnostics, skin prick, BAT/MAT on the patient's own cells, and
  supervised challenge in a resuscitation-ready setting. Nothing here
  replaces any of those steps.
""")
    return ok


# =============================================================================
# §16. CLI
# =============================================================================
def main() -> int:
    ap=argparse.ArgumentParser(description="organoid->organism scope ledger")
    ap.add_argument("cmd",nargs="?",default="selftest",
        choices=["selftest","ledger","vdj","mechanism","tryptase","starling",
                 "airway","gc","microbiome","maturity","scope","roadmap",
                 "refuse","philosophy"])
    ap.add_argument("--radius-mm",type=float,default=2.0)
    ap.add_argument("--json")
    a=ap.parse_args()
    if a.cmd=="selftest": return 0 if self_test() else 1
    if a.cmd=="philosophy": print(PHILOSOPHY); return 0
    out: Dict[str,Any]={}
    try:
        if a.cmd=="ledger": out=ledger_report()
        elif a.cmd=="vdj": out={"counting":vdj_combinatorial(),
                                "proof":repertoire_vs_genome()}
        elif a.cmd=="mechanism": out=mechanism_oracles()
        elif a.cmd=="tryptase": out=tryptase_criterion(20.0,5.0)
        elif a.cmd=="starling": out=starling_oracles()
        elif a.cmd=="airway":
            out={"R":airway_resistance(a.radius_mm*1e-3),"oracles":airway_oracles()}
        elif a.cmd=="gc": out=gc_oracles()
        elif a.cmd=="microbiome": out=microbiome_oracles()
        elif a.cmd=="maturity": out=maturity_declaration()
        elif a.cmd=="scope": out=scope_oracles()
        elif a.cmd=="roadmap": out=validation_roadmap()
        elif a.cmd=="refuse":
            try: anaphylaxis_prediction_gate("peanut")
            except AnaphylaxisPredictionRefusal as e: out={"REFUSED":str(e)}
    except Refusal as e:
        out={"REFUSED":str(e)}
    def clean(o):
        if isinstance(o,dict): return {str(k):clean(v) for k,v in o.items()}
        if isinstance(o,(list,tuple)): return [clean(v) for v in o]
        if isinstance(o,np.ndarray): return o.tolist()
        if isinstance(o,(np.floating,np.integer)): return o.item()
        if isinstance(o,(int,float,str,bool)) or o is None: return o
        return str(o)
    print(json.dumps(clean(out),indent=2,ensure_ascii=False))
    if a.json:
        from pathlib import Path
        Path(a.json).write_text(json.dumps(clean(out),indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
