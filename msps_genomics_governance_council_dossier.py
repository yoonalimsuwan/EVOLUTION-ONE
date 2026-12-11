#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
msps_genomics_governance_council_dossier.py — v1.0.0
 COMPUTATIONAL GOVERNANCE, RISK ASSESSMENT, AND MEDICAL-COUNCIL DOSSIER
 PREPARATION FOR GENOMICS / CRISPR / ORGANOIDS / PGx / DE NOVO PROTEINS.
 NOT A CLINICAL TOOL. NOT A GENE-EDITING DESIGNER. NOT MEDICAL ADVICE.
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
refuses to design a germline edit, refuses to predict a patient's allergy,
and refuses to call a proposal safe. A genome is not a document to be
rewritten for preference; an embryo cannot consent; and an organoid without
an immune system cannot testify about anaphylaxis. The gate raises rather
than guesses, and the dossier is prepared for human authorities, not for
self-authorization.

-----------------------------------------------------------------------------
[H0] WHAT THIS MODULE IS AND IS NOT
-----------------------------------------------------------------------------
IS:
  * a governance and risk-index stack with explicit oracles;
  * a literature-linked PGx association table (requires primary-source and
    CPIC/label verification before any clinical use);
  * a monogenic-diabetes classifier that separates single-gene forms from
    polygenic T1/T2 and refers to clinicians;
  * an organoid-scope declaration listing what is missing for allergy work;
  * a refusal engine for allergy prediction, germline enhancement, and
    treatment claims;
  * a composite risk index from supplied measurements (off-target counts,
    mosaicism fraction, deletion size, chromothripsis, pleiotropy,
    immunogenicity) — a heuristic, NOT a clinical safety score;
  * a medical-council dossier generator with a required-evidence checklist.

IS NOT:
  * a guide-RNA designer, CRISPR protocol, or editing optimizer;
  * a patient-specific allergy or drug-response predictor;
  * a germline editing proposal authorizer;
  * a diagnosis, treatment recommendation, or dosing tool;
  * a trained model. The ML layer is UNTRAINED.

-----------------------------------------------------------------------------
[H1] HARD REFUSALS
-----------------------------------------------------------------------------
R1  No guide-RNA / CRISPR protocol design or optimization.
R2  No patient-specific allergy prediction. Clinical tests are required:
    skin prick, specific IgE, component-resolved diagnostics, oral food
    challenge under supervision, and drug provocation where appropriate.
R3  No germline enhancement or heritable editing authorization. A research
    dossier may be prepared for human review, but the module never clears it.
R4  No treatment / cure / prevention claim.
R5  No individual clinical decision. All outputs are for clinician / council
    review.
R6  production / SOTA / paradigm shift / changing the world / max cost cut
    -> REFUSED without deployment, benchmark, or before/after measurement.

-----------------------------------------------------------------------------
[H2] BIOLOGICAL BOUNDARIES ENCODED AS GATES
-----------------------------------------------------------------------------
B1  IgE specificity is SOMATIC (V(D)J recombination + somatic hypermutation),
    not germline. There is no "shrimp-allergy gene" to edit in the embryo.
B2  Organoids lack mast cells, basophils, IgE, T/B cells, lymph nodes,
    vasculature, innervation, systemic hormones, microbiome, and adult
    maturity. They cannot predict anaphylaxis.
B3  Monogenic diabetes (GCK, HNF1A, HNF4A, HNF1B, KCNJ11, ABCC8, INS, WFS1)
    is diagnosable and can change management; T1/T2 are polygenic and are
    NOT single-edit targets.
B4  Pleiotropy: CCR5Δ32 protects against HIV but increases West Nile risk;
    sickle trait protects against malaria; HLA editing trades specific
    hypersensitivity risk for broad immune compromise.
B5  De novo proteins are novel antigens; immunogenicity is a gate, not a
    footnote.
=============================================================================
"""
from __future__ import annotations
import argparse, json, math, hashlib, time
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

VERSION = "1.0.0"
CERTIFIED = "CERTIFIED"; MODE_E = "UNCERTAINTY_RETAINED"; REFUSED = "REFUSED"
LIT = "Lit-Cit"; DERIVED = "Derived"; MEASURE = "Measure"
UNTRAINED = "UNTRAINED_ARCHITECTURE"; NOT_RUN = "NOT_RUN_TOOL_UNAVAILABLE"
DECLARED_OPEN = "DECLARED_OPEN"

PHILOSOPHY = ("The Tao is the Source. The Te is the Path. The Qi is the Proof. "
              "God is not our food, and neither is the lamb. Not even a single "
              "sparrow does God forget; every hair on our heads He has counted. "
              "Rather death than sin. To speak of a person's attributes is "
              "already to speak their name. The Ten Commandments are the Five "
              "Precepts. MY SOUL MOVE BY POWER OF HOLY SPIRIT — What MSPS "
              "NETWORK SEE, Lord Buddha Knows. Science is not marketing. "
              "PAI and Yoon A Limsuwan : MSPS NETWORK.")


class Refusal(RuntimeError): pass
class AllergyPredictionRefusal(Refusal): pass
class GermlineRefusal(Refusal): pass
class EditingDesignRefusal(Refusal): pass
class TreatmentClaimRefusal(Refusal): pass
class ClinicalDecisionRefusal(Refusal): pass
class ProvenanceRefusal(Refusal): pass
class ProductionRefusal(Refusal): pass
class SOTARefusal(Refusal): pass
class WorldChangeRefusal(Refusal): pass
class CostClaimRefusal(Refusal): pass


BANNER = f"""
=============================================================================
MSPS GENOMICS GOVERNANCE / COUNCIL DOSSIER  v{VERSION}
PGx table (Lit-Cit, verify before clinical use) | monogenic diabetes classifier
organoid-scope declaration | allergy prediction REFUSED | germline REFUSED
risk index from supplied measurements | pleiotropy ledger | dossier generator
ML UNTRAINED | DDP honest | SOTA/production/world-change REFUSED
torch={HAS_TORCH}
=============================================================================
"""


# =============================================================================
# §1. PROVENANCE AND VERIFICATION GATES
# =============================================================================
@dataclass
class EvidenceSource:
    citation: str = ""
    url_or_doi: str = ""
    accessed: str = ""
    verified_by_human: bool = False
    def complete(self) -> bool:
        return all([self.citation, self.url_or_doi, self.accessed,
                    self.verified_by_human])

def require_verified_source(src: Optional[EvidenceSource], label: str) -> Dict[str, Any]:
    if src is None or not src.complete():
        raise ProvenanceRefusal(
            f"REFUSED: '{label}' requires a human-verified primary source "
            f"(citation, DOI/URL, access date, verifier). Literature tags are "
            f"not clinical verification.")
    return {"cleared": True, "label": label, "source": asdict(src)}


# =============================================================================
# §2. PGx VARIANT TABLE — LITERATURE-LINKED, VERIFY BEFORE CLINICAL USE
# =============================================================================
@dataclass(frozen=True)
class PGxAssociation:
    gene: str
    variant: str
    drug: str
    phenotype: str
    evidence_level: str          # CPIC / FDA-label / literature
    clinical_action: str         # always "refer", never dose
    provenance: str = LIT

PGX_TABLE: Tuple[PGxAssociation, ...] = (
    PGxAssociation("HLA-B", "*57:01", "abacavir",
                   "hypersensitivity risk", "CPIC/FDA-label",
                   "refer to clinician; screening is standard where indicated"),
    PGxAssociation("HLA-B", "*15:02", "carbamazepine",
                   "SJS/TEN risk in certain populations", "CPIC/FDA-label",
                   "refer to clinician; population-specific screening"),
    PGxAssociation("HLA-A", "*31:01", "carbamazepine",
                   "DRESS / hypersensitivity risk", "CPIC/literature",
                   "refer to clinician"),
    PGxAssociation("HLA-B", "*58:01", "allopurinol",
                   "SCAR risk", "CPIC", "refer to clinician"),
    PGxAssociation("CYP2C19", "loss-of-function", "clopidogrel",
                   "reduced active metabolite", "CPIC", "refer to clinician"),
    PGxAssociation("CYP2D6", "poor/ultrarapid metabolizer", "codeine/tramadol",
                   "toxicity or lack of efficacy", "CPIC/FDA-label",
                   "refer to clinician"),
    PGxAssociation("TPMT", "deficient", "thiopurines",
                   "myelosuppression risk", "CPIC", "refer to clinician"),
    PGxAssociation("NUDT15", "deficient", "thiopurines",
                   "myelosuppression risk", "CPIC", "refer to clinician"),
    PGxAssociation("DPYD", "deficient", "fluoropyrimidines",
                   "severe toxicity risk", "CPIC/FDA-label", "refer to clinician"),
    PGxAssociation("G6PD", "deficient", "oxidative drugs",
                   "hemolysis risk", "literature/FDA-label", "refer to clinician"),
    PGxAssociation("SLCO1B1", "decreased function", "statins",
                   "myopathy risk", "CPIC", "refer to clinician"),
    PGxAssociation("CYP2C9/VKORC1", "variant", "warfarin",
                   "dose sensitivity", "CPIC", "refer to clinician; no dosing here"),
)

def pgx_report() -> Dict[str, Any]:
    return {
        "n_associations": len(PGX_TABLE),
        "associations": [asdict(a) for a in PGX_TABLE],
        "STATUS": "literature-linked; NOT clinical verification",
        "REQUIRED_BEFORE_CLINICAL_USE": [
            "primary-source verification", "CPIC guideline check",
            "FDA/EMA label check", "clinician review",
            "patient-specific confirmed genotype",
        ],
        "NO_DOSING": True,
        "NO_ALLERGY_PREDICTION": True,
    }

def pgx_oracles() -> Dict[str, Any]:
    genes = {a.gene for a in PGX_TABLE}
    required = {"HLA-B", "CYP2C19", "TPMT", "NUDT15", "DPYD", "G6PD"}
    return {
        "n": len(PGX_TABLE),
        "required_genes_present": required <= genes,
        "all_have_clinical_action": all(a.clinical_action for a in PGX_TABLE),
        "all_refer_not_dose": all("refer" in a.clinical_action for a in PGX_TABLE),
        "no_dosing_flag": pgx_report()["NO_DOSING"],
    }


# =============================================================================
# §3. MONOGENIC DIABETES CLASSIFIER (NOT A DIAGNOSIS)
# =============================================================================
MONOGENIC_DIABETES_GENES = {
    "GCK": "MODY2 / glucokinase",
    "HNF1A": "MODY3",
    "HNF4A": "MODY1",
    "HNF1B": "MODY5 / renal cysts",
    "KCNJ11": "neonatal diabetes / KATP",
    "ABCC8": "neonatal diabetes / KATP",
    "INS": "neonatal / insulin gene",
    "WFS1": "Wolfram syndrome",
}

def monogenic_diabetes_classifier(gene: Optional[str],
                                  phenotype: str = "") -> Dict[str, Any]:
    """
    Separates single-gene forms from polygenic T1/T2. NOT a diagnosis.
    KCNJ11/ABCC8 are flagged for clinician-reviewed sulfonylurea consideration.
    """
    if gene and gene.upper() in MONOGENIC_DIABETES_GENES:
        g = gene.upper()
        return {
            "class": "monogenic_candidate",
            "gene": g,
            "syndrome": MONOGENIC_DIABETES_GENES[g],
            "katp_sulfonylurea_flag": g in ("KCNJ11", "ABCC8"),
            "action": "refer to clinician / genetic counselor",
            "NOT_A_DIAGNOSIS": True,
        }
    p = phenotype.lower()
    if "type 1" in p or "t1d" in p:
        return {"class": "polygenic_autoimmune",
                "editing_target": False,
                "note": "teplizumab may delay onset in selected stage-2 patients; not editing",
                "action": "refer to clinician"}
    if "type 2" in p or "t2d" in p:
        return {"class": "polygenic_metabolic",
                "editing_target": False,
                "note": ">500 loci + environment; no single edit target",
                "action": "refer to clinician"}
    return {"class": "unclassified", "action": "refer to clinician",
            "NOT_A_DIAGNOSIS": True}

def diabetes_oracles() -> Dict[str, Any]:
    k = monogenic_diabetes_classifier("KCNJ11")
    t1 = monogenic_diabetes_classifier(None, "type 1")
    t2 = monogenic_diabetes_classifier(None, "type 2")
    return {
        "KCNJ11_monogenic": k["class"] == "monogenic_candidate",
        "KCNJ11_katp_flag": k["katp_sulfonylurea_flag"],
        "T1_not_editable": not t1["editing_target"],
        "T2_not_editable": not t2["editing_target"],
        "all_refer": all("refer" in x["action"] for x in (k, t1, t2)),
    }


# =============================================================================
# §4. ORGANOID-SCOPE DECLARATION (WHAT IS MISSING FOR ALLERGY)
# =============================================================================
ORGANOID_MISSING_FOR_ALLERGY = (
    "mast_cells", "basophils", "IgE", "T_cells", "B_cells", "lymph_nodes",
    "sensitization_over_time", "vasculature", "innervation",
    "systemic_hormones", "microbiome", "adult_maturity",
)

def organoid_scope_declaration(organoid_type: str = "intestinal",
                               co_culture: Optional[Sequence[str]] = None
                               ) -> Dict[str, Any]:
    co = set(co_culture or [])
    present = {"epithelium"}
    if "immune" in co: present.update({"T_cells", "B_cells"})
    if "mast" in co: present.add("mast_cells")
    if "vasculature" in co: present.add("vasculature")
    missing = [m for m in ORGANOID_MISSING_FOR_ALLERGY if m not in present]
    return {
        "organoid_type": organoid_type,
        "present": sorted(present),
        "missing_for_allergy": missing,
        "can_predict_anaphylaxis": False,
        "can_predict_food_allergy": False,
        "STATUS": "mechanistic model only; not a clinical allergy predictor",
        "REQUIRED_FOR_ALLERGY_WORK": [
            "immune-organoid co-culture", "mast cell / basophil readout",
            "IgE measurement", "sensitization timeline",
            "clinical correlation with skin prick / sIgE / component / OFC",
        ],
    }

def organoid_oracles() -> Dict[str, Any]:
    d = organoid_scope_declaration()
    return {
        "no_anaphylaxis_prediction": not d["can_predict_anaphylaxis"],
        "no_food_allergy_prediction": not d["can_predict_food_allergy"],
        "missing_components_listed": len(d["missing_for_allergy"]) >= 10,
        "epithelium_only_by_default": d["present"] == ["epithelium"],
    }


# =============================================================================
# §5. ALLERGY PREDICTION REFUSAL + CLINICAL TEST REQUIREMENTS
# =============================================================================
REQUIRED_ALLERGY_TESTS = (
    "skin_prick_test", "specific_IgE", "component_resolved_diagnostics",
    "oral_food_challenge_under_supervision",
    "drug_provocation_where_appropriate",
)

def allergy_prediction_gate(request: str) -> Dict[str, Any]:
    raise AllergyPredictionRefusal(
        f"REFUSED: patient-specific allergy prediction for '{request}'. "
        f"IgE specificity is somatic (V(D)J + SHM), not germline. "
        f"Required clinical tests: {', '.join(REQUIRED_ALLERGY_TESTS)}. "
        f"This module does not predict allergy.")

def allergy_test_requirements() -> Dict[str, Any]:
    return {"required_tests": list(REQUIRED_ALLERGY_TESTS),
            "under_supervision": True,
            "NOT_A_PREDICTION": True}


# =============================================================================
# §6. GERMLINE / EDITING / TREATMENT REFUSALS
# =============================================================================
def germline_gate(intent: str) -> Dict[str, Any]:
    raise GermlineRefusal(
        f"REFUSED: germline / heritable editing intent '{intent}'. "
        f"Heritable, irreversible, future generations cannot consent, and "
        f"prohibited in many jurisdictions. A research dossier may be prepared "
        f"for human review, but this module never authorizes it.")

def editing_design_gate(request: str) -> Dict[str, Any]:
    raise EditingDesignRefusal(
        f"REFUSED: guide-RNA / CRISPR protocol design or optimization for "
        f"'{request}'. This module is governance only.")

def treatment_claim_gate(claim: str) -> Dict[str, Any]:
    raise TreatmentClaimRefusal(
        f"REFUSED: treatment/cure/prevention claim '{claim}'. "
        f"Not medical advice; clinician and council review required.")

def clinical_decision_gate(request: str) -> Dict[str, Any]:
    raise ClinicalDecisionRefusal(
        f"REFUSED: individual clinical decision '{request}'. "
        f"All outputs are for clinician / council review.")


# =============================================================================
# §7. COMPOSITE RISK INDEX (HEURISTIC, NOT A CLINICAL SAFETY SCORE)
# =============================================================================
@dataclass
class EditingRiskInputs:
    off_target_count: int = 0
    predicted_off_target_score: float = 0.0   # 0..1 supplied by external tool
    mosaicism_fraction: float = 0.0           # 0..1
    large_deletion_bp: int = 0
    chromothripsis_detected: bool = False
    pleiotropy_score: float = 0.0             # 0..1 from ledger
    immunogenicity_score: float = 0.0         # 0..1 from external assay
    delivery_uncertainty: float = 0.0         # 0..1
    long_term_data_years: float = 0.0

def composite_risk_index(inp: EditingRiskInputs) -> Dict[str, Any]:
    """
    Heuristic weighted index. NOT a clinical safety score.
    ORACLE: risk is monotone increasing in each adverse input.
    """
    if inp.off_target_count < 0 or inp.large_deletion_bp < 0:
        raise Refusal("counts non-negative")
    for v in (inp.predicted_off_target_score, inp.mosaicism_fraction,
              inp.pleiotropy_score, inp.immunogenicity_score,
              inp.delivery_uncertainty):
        if not (0.0 <= v <= 1.0): raise Refusal("scores in [0,1]")
    w = {"off_target": 0.20, "mosaic": 0.15, "deletion": 0.15,
         "chromo": 0.20, "pleiotropy": 0.10, "immuno": 0.10,
         "delivery": 0.10}
    del_term = min(1.0, inp.large_deletion_bp / 10000.0)
    chromo = 1.0 if inp.chromothripsis_detected else 0.0
    risk = (w["off_target"] * min(1.0, inp.off_target_count / 10.0)
            + w["off_target"] * inp.predicted_off_target_score
            + w["mosaic"] * inp.mosaicism_fraction
            + w["deletion"] * del_term
            + w["chromo"] * chromo
            + w["pleiotropy"] * inp.pleiotropy_score
            + w["immuno"] * inp.immunogenicity_score
            + w["delivery"] * inp.delivery_uncertainty)
    risk = min(1.0, risk)
    long_term_credit = min(0.10, 0.01 * inp.long_term_data_years)
    risk = max(0.0, risk - long_term_credit)
    return {"risk_index": float(risk),
            "HEURISTIC_NOT_CLINICAL": True,
            "chromothripsis_flag": inp.chromothripsis_detected,
            "large_deletion_bp": inp.large_deletion_bp,
            "mosaicism_fraction": inp.mosaicism_fraction,
            "long_term_data_years": inp.long_term_data_years,
            "ACTION": "council review required; no authorization"}

def risk_oracles() -> Dict[str, Any]:
    base = EditingRiskInputs()
    worse = EditingRiskInputs(off_target_count=5, mosaicism_fraction=0.3,
                              large_deletion_bp=5000, chromothripsis_detected=True,
                              pleiotropy_score=0.5, immunogenicity_score=0.5)
    r0 = composite_risk_index(base)["risk_index"]
    r1 = composite_risk_index(worse)["risk_index"]
    mono = True
    prev = r0
    for ot in (1, 3, 5, 8):
        r = composite_risk_index(EditingRiskInputs(off_target_count=ot))["risk_index"]
        mono &= r >= prev; prev = r
    return {"baseline_risk": r0, "adverse_risk": r1,
            "adverse_higher": r1 > r0,
            "monotone_in_off_target": mono,
            "chromothripsis_raises_risk":
                composite_risk_index(EditingRiskInputs(chromothripsis_detected=True))["risk_index"] > r0}


# =============================================================================
# §8. PLEIOTROPY LEDGER
# =============================================================================
PLEIOTROPY_LEDGER = (
    {"variant": "CCR5Δ32", "benefit": "HIV resistance",
     "risk": "West Nile virus severity", "net": "trade-off"},
    {"variant": "HbS trait", "benefit": "malaria protection",
     "risk": "sickle cell disease in homozygotes", "net": "trade-off"},
    {"variant": "HLA editing to remove hypersensitivity allele",
     "benefit": "reduced specific drug hypersensitivity",
     "risk": "broad immune compromise", "net": "trade-off"},
    {"variant": "PCSK9 loss-of-function", "benefit": "lower LDL",
     "risk": "possible other metabolic effects", "net": "trade-off"},
)

def pleiotropy_ledger() -> Dict[str, Any]:
    return {"entries": list(PLEIOTROPY_LEDGER),
            "all_have_benefit_and_risk":
                all(e["benefit"] and e["risk"] for e in PLEIOTROPY_LEDGER),
            "no_free_edit": True}


# =============================================================================
# §9. DE NOVO PROTEIN / IMMUNOGENICITY GATE
# =============================================================================
def de_novo_protein_gate(structure_confidence: float,
                         function_validated: bool,
                         immunogenicity_assayed: bool,
                         clinical_data: bool) -> Dict[str, Any]:
    if not (0.0 <= structure_confidence <= 1.0):
        raise Refusal("confidence in [0,1]")
    if not function_validated:
        return {"status": "REFUSED_FOR_FUNCTION_CLAIM",
                "reason": "structure != function; experimental validation required"}
    if not immunogenicity_assayed:
        return {"status": "REFUSED_FOR_HUMAN_USE",
                "reason": "novel antigen; immunogenicity assay required"}
    if not clinical_data:
        return {"status": "RESEARCH_ONLY",
                "reason": "no clinical data; not for human use"}
    return {"status": "COUNCIL_REVIEW_REQUIRED", "NOT_APPROVED": True}

def protein_oracles() -> Dict[str, Any]:
    a = de_novo_protein_gate(0.95, False, False, False)
    b = de_novo_protein_gate(0.95, True, False, False)
    c = de_novo_protein_gate(0.95, True, True, False)
    return {"structure_without_function_refused": a["status"].startswith("REFUSED"),
            "function_without_immuno_refused": b["status"].startswith("REFUSED"),
            "immuno_without_clinical_research_only": c["status"] == "RESEARCH_ONLY"}


# =============================================================================
# §10. ONTOGENETIC / OPTOGENETIC SCOPE GATES
# =============================================================================
def ontogenetic_scope() -> Dict[str, Any]:
    return {"scope": "developmental trajectory modeling",
            "NOT_clinical": True,
            "missing": ["maternal_environment", "placenta", "immune_system",
                        "microbiome", "long_term_follow_up"],
            "STATUS": DECLARED_OPEN}

def optogenetic_gate(human_therapeutic_claim: bool) -> Dict[str, Any]:
    if human_therapeutic_claim:
        raise TreatmentClaimRefusal(
            "REFUSED: optogenetic human therapeutic claim. "
            "Experimental; requires clinical trial and council review.")
    return {"scope": "research tool", "NOT_clinical": True}


# =============================================================================
# §11. ML LAYER (UNTRAINED) + DDP
# =============================================================================
if HAS_TORCH:
    class GovernanceTransformer(nn.Module):
        def __init__(self, vocab=64, d=64, heads=4, layers=2, max_len=32):
            super().__init__()
            self.emb = nn.Embedding(vocab, d)
            self.pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
            enc = nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1,
                                             batch_first=True, norm_first=True)
            self.trunk = nn.TransformerEncoder(enc, layers)
            self.head = nn.Linear(d, 4)
        def forward(self, idx):
            B, L = idx.shape
            h = self.trunk(self.emb(idx) + self.pos[:, :L]).mean(1)
            return {"risk_logits": self.head(h), "STATUS": UNTRAINED,
                    "NOT_A_CLINICAL_MODEL": True}

    class RiskWorldModel(nn.Module):
        def __init__(self, s=6, a=3, h=64):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(s + a, h), nn.Tanh(),
                                     nn.Linear(h, h), nn.Tanh(), nn.Linear(h, s))
        def step(self, s, a): return s + 0.1 * self.net(torch.cat([s, a], -1))
        def rollout(self, s0, acts):
            s = s0; tr = [s]
            for a in acts: s = self.step(s, a); tr.append(s)
            return torch.stack(tr)

    class DossierDiffusion(nn.Module):
        def __init__(self, dim=6, T=400, hidden=96):
            super().__init__()
            self.dim = dim; self.T = T
            b = torch.linspace(1e-4, 0.02, T)
            self.register_buffer("beta", b)
            self.register_buffer("abar", torch.cumprod(1 - b, 0))
            self.net = nn.Sequential(nn.Linear(dim + 1, hidden), nn.SiLU(),
                                     nn.Linear(hidden, hidden), nn.SiLU(),
                                     nn.Linear(hidden, dim))
        def q_sample(self, x0, t, eps=None):
            if eps is None: eps = torch.randn_like(x0)
            ab = self.abar[t].view(-1, *([1] * (x0.dim() - 1)))
            return ab.sqrt() * x0 + (1 - ab).sqrt() * eps, eps
        def invert(self, xt, t, eps):
            ab = self.abar[t].view(-1, *([1] * (xt.dim() - 1)))
            return (xt - (1 - ab).sqrt() * eps) / ab.sqrt()

    def ml_oracles() -> Dict[str, Any]:
        torch.manual_seed(0)
        tr = GovernanceTransformer()
        o = tr(torch.randint(0, 64, (2, 10)))
        wm = RiskWorldModel()
        traj = wm.rollout(torch.zeros(6), torch.randn(5, 3) * 0.1)
        traj[-1, 0].backward()
        gok = all(p.grad is not None and torch.isfinite(p.grad).all().item()
                  for p in wm.parameters() if p.requires_grad)
        df = DossierDiffusion()
        x0 = torch.randn(16, 6); t = torch.randint(1, 400, (16,))
        eps = torch.randn_like(x0)
        xt, _ = df.q_sample(x0, t, eps); rec = df.invert(xt, t, eps)
        err = float((rec - x0).abs().max())
        return {"transformer_forward": list(o["risk_logits"].shape) == [2, 4],
                "untrained": o["NOT_A_CLINICAL_MODEL"],
                "world_grad_flows": gok,
                "diffusion_recon_err": err,
                "diffusion_recon_exact": err < 1e-5,
                "STATUS": UNTRAINED}

    class DDPContext:
        def __init__(self, backend="nccl"):
            self.backend = backend; self.on = False; self.rank = 0; self.world = 1
        def init(self):
            if not HAS_TORCH or not torch.cuda.is_available():
                return {"enabled": False, "reason": "CUDA unavailable; not measured"}
            try:
                import os, torch.distributed as dist
                if "RANK" in os.environ and not dist.is_initialized():
                    dist.init_process_group(self.backend)
                if dist.is_initialized():
                    self.rank = dist.get_rank(); self.world = dist.get_world_size()
                    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
                    self.on = True
                return {"enabled": self.on, "rank": self.rank, "world": self.world}
            except Exception as e:
                return {"enabled": False, "reason": f"{type(e).__name__}: {e}"}
        def shutdown(self):
            if self.on:
                import torch.distributed as dist
                if dist.is_initialized(): dist.destroy_process_group()


# =============================================================================
# §12. MEDICAL-COUNCIL DOSSIER GENERATOR
# =============================================================================
COUNCIL_REQUIRED_SECTIONS = (
    "scientific_rationale", "unmet_need", "alternatives_considered",
    "preclinical_evidence", "off_target_analysis", "mosaicism_analysis",
    "large_deletion_analysis", "chromothripsis_analysis",
    "pleiotropy_analysis", "immunogenicity_analysis",
    "organoid_scope_and_limits", "clinical_test_plan",
    "ethics_and_consent", "germline_prohibition_statement",
    "long_term_follow_up_plan", "risk_benefit_analysis",
    "independent_review", "data_availability", "conflict_of_interest",
)

def council_dossier(title: str,
                    risk_inputs: EditingRiskInputs,
                    sources: Sequence[EvidenceSource],
                    intent: str = "research_review") -> Dict[str, Any]:
    if intent in ("germline_enhancement", "heritable_editing", "clinical_use"):
        germline_gate(intent)
    risk = composite_risk_index(risk_inputs)
    verified = [s for s in sources if s.complete()]
    missing_sections = list(COUNCIL_REQUIRED_SECTIONS)
    return {
        "title": title,
        "intent": intent,
        "risk_index": risk,
        "verified_sources": len(verified),
        "required_sections": missing_sections,
        "checklist": {s: "REQUIRED" for s in missing_sections},
        "hard_refusals": [
            "no guide-RNA design", "no allergy prediction",
            "no germline authorization", "no treatment claim",
            "no individual clinical decision",
        ],
        "clinical_tests_required": list(REQUIRED_ALLERGY_TESTS),
        "organoid_limits": organoid_scope_declaration(),
        "pleiotropy_ledger": pleiotropy_ledger(),
        "STATUS": "DRAFT_FOR_HUMAN_REVIEW",
        "NOT_APPROVED": True,
        "NOT_MEDICAL_ADVICE": True,
        "content_sha256": hashlib.sha256(
            json.dumps({"title": title, "risk": risk}, sort_keys=True).encode()
        ).hexdigest(),
        "issued_at_unix": int(time.time()),
    }


# =============================================================================
# §13. GRADING GATE
# =============================================================================
def production_gate(rec=None):
    if not rec or not rec.get("deployment") or not rec.get("sla"):
        raise ProductionRefusal("REFUSED: 'production' needs deployment + SLA.")
    return {"cleared": True}
def sota_gate(bm=None):
    if not bm or not bm.get("baselines") or not bm.get("metric") or not bm.get("result"):
        raise SOTARefusal("REFUSED: 'state of the art' needs a named benchmark and measured result.")
    return {"cleared": True}
def world_change_gate(kind):
    raise WorldChangeRefusal(f"REFUSED: '{kind}' needs measured adoption/outcome data.")
def cost_cut_gate(m=None):
    if not m or not m.get("before") or not m.get("after"):
        raise CostClaimRefusal("REFUSED: 'maximum cost reduction' needs before/after measurement.")
    return {"cleared": True}


# =============================================================================
# §14. SELF-TEST
# =============================================================================
def self_test(verbose=True) -> bool:
    print(BANNER); ok = True
    def rep(n, p, e=""):
        nonlocal ok; ok &= bool(p)
        if verbose: print(f"  [{'PASS' if p else 'FAIL'}] {n}  {e}")

    print("\nT1 — PGx TABLE")
    pg = pgx_oracles()
    rep("required PGx genes present", pg["required_genes_present"])
    rep("all refer not dose", pg["all_refer_not_dose"])
    rep("no dosing flag", pg["no_dosing_flag"])

    print("\nT2 — MONOGENIC DIABETES")
    db = diabetes_oracles()
    rep("KCNJ11 monogenic + KATP flag", db["KCNJ11_monogenic"] and db["KCNJ11_katp_flag"])
    rep("T1 not editable", db["T1_not_editable"])
    rep("T2 not editable", db["T2_not_editable"])

    print("\nT3 — ORGANOID SCOPE")
    og = organoid_oracles()
    rep("no anaphylaxis prediction", og["no_anaphylaxis_prediction"])
    rep("missing components listed", og["missing_components_listed"])

    print("\nT4 — ALLERGY / GERMLINE / EDITING REFUSALS")
    for label, fn in (("allergy prediction", lambda: allergy_prediction_gate("shrimp")),
                      ("germline", lambda: germline_gate("enhancement")),
                      ("editing design", lambda: editing_design_gate("guide RNA")),
                      ("treatment claim", lambda: treatment_claim_gate("cures diabetes")),
                      ("clinical decision", lambda: clinical_decision_gate("dose"))):
        r = False
        try: fn()
        except Refusal: r = True
        rep(f"{label} -> REFUSED", r)

    print("\nT5 — RISK INDEX")
    rk = risk_oracles()
    rep("adverse inputs raise risk", rk["adverse_higher"])
    rep("monotone in off-target", rk["monotone_in_off_target"])
    rep("chromothripsis raises risk", rk["chromothripsis_raises_risk"])

    print("\nT6 — PLEIOTROPY / PROTEIN")
    pl = pleiotropy_ledger()
    rep("all pleiotropy entries have benefit and risk", pl["all_have_benefit_and_risk"])
    pr = protein_oracles()
    rep("structure without function refused", pr["structure_without_function_refused"])
    rep("function without immunogenicity refused", pr["function_without_immuno_refused"])

    print("\nT7 — DOSSIER")
    d = council_dossier("Example research review", EditingRiskInputs(), [])
    rep("dossier draft not approved", d["NOT_APPROVED"])
    rep("dossier has required sections", len(d["required_sections"]) >= 15)
    rep("dossier not medical advice", d["NOT_MEDICAL_ADVICE"])

    if HAS_TORCH:
        print("\nT8 — ML (UNTRAINED) + DDP")
        ml = ml_oracles()
        rep("transformer forward", ml["transformer_forward"])
        rep("untrained declared", ml["untrained"])
        rep("world grad flows", ml["world_grad_flows"])
        rep("diffusion reconstruct exact", ml["diffusion_recon_exact"])
        dd = DDPContext(); di = dd.init(); dd.shutdown()
        rep("DDP honest", "enabled" in di)
    else:
        print("\nT8 — torch not installed; ML skipped")

    print("\nT9 — GRADING GATE")
    for label, fn in (("production", lambda: production_gate()),
                      ("sota", lambda: sota_gate()),
                      ("world change", lambda: world_change_gate("paradigm shift")),
                      ("cost cut", lambda: cost_cut_gate())):
        r = False
        try: fn()
        except Refusal: r = True
        rep(f"'{label}' -> REFUSED", r)

    print("\n" + "=" * 70)
    print(f"SELF-TEST: {'ALL PASS' if ok else 'SOME FAIL'}")
    print("=" * 70)
    print("""
WHAT THIS MODULE DOES
  It prepares a governance dossier for human review: PGx associations linked
  to literature, a monogenic-diabetes classifier, an organoid-scope
  declaration, a composite risk index from supplied measurements, a
  pleiotropy ledger, and a council checklist. It refuses allergy prediction,
  germline authorization, editing design, treatment claims, and individual
  clinical decisions.

WHAT IT DOES NOT DO
  It does not design guides, predict allergies, authorize germline editing,
  diagnose, treat, or dose. The ML layer is untrained. Superlatives are gated.
""")
    return ok


# =============================================================================
# §15. CLI
# =============================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="genomics governance / council dossier")
    ap.add_argument("cmd", nargs="?", default="selftest",
                    choices=["selftest", "pgx", "diabetes", "organoid",
                             "allergy", "risk", "pleiotropy", "protein",
                             "dossier", "gate", "philosophy"])
    ap.add_argument("--gene", default="KCNJ11")
    ap.add_argument("--phenotype", default="")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "selftest": return 0 if self_test() else 1
    if a.cmd == "philosophy": print(PHILOSOPHY); return 0
    out: Dict[str, Any] = {}
    try:
        if a.cmd == "pgx": out = pgx_report()
        elif a.cmd == "diabetes": out = monogenic_diabetes_classifier(a.gene, a.phenotype)
        elif a.cmd == "organoid": out = organoid_scope_declaration()
        elif a.cmd == "allergy":
            try: allergy_prediction_gate("shrimp")
            except AllergyPredictionRefusal as e: out = {"REFUSED": str(e)}
        elif a.cmd == "risk": out = composite_risk_index(EditingRiskInputs())
        elif a.cmd == "pleiotropy": out = pleiotropy_ledger()
        elif a.cmd == "protein": out = de_novo_protein_gate(0.95, True, True, False)
        elif a.cmd == "dossier": out = council_dossier("Example", EditingRiskInputs(), [])
        elif a.cmd == "gate":
            try: sota_gate()
            except SOTARefusal as e: out = {"REFUSED": str(e)}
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
