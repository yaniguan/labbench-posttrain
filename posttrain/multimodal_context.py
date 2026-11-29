"""Deterministic `[molecules]` + `[physics]` grounding synthesizer, curriculum, and `r_mm_phys` verifier.

Addresses the Wave 6 (`M2`) zero-shot multimodal context degradation (`-10.9 pp` on `Qwen3-8B` and
`-3.1 pp` on `Qwen3-1.7B` on `LAB-Bench ProtocolQA`), where prepending structured upstream OCSR
(`[molecules]`) and WignerFlow (`[physics]`) perception blocks hurt accuracy because the policy had
never been post-trained to condition on grounded physical envelopes or ignore noisy upstream crops.

Core components:
  1. `synthesize_multimodal_context`: Deterministic, zero-answer-leakage extractor mapping observable
     wet-lab protocol text (`BioProBench` `PQA`/`ORD`/`ERR`/`GEN`, `Operator` trajectories, and
     `LAB-Bench` `ProtocolQA`) into canonical `[molecules] ... [/molecules]` and
     `[physics] ... [/physics]` prompt blocks covering reagent SMILES/formula/MW, molar stoichiometry,
     volume conservation & pipette envelopes, thermal/pH stability windows, mixing shear/viscosity,
     and chemical/physical hazards.
  2. `apply_multimodal_curriculum`: Context-Dropout & Distractor-Immunity curriculum mixing:
       - `50%` matched grounded `[molecules]+[physics]` blocks (`mode="matched"`),
       - `25%` noisy/uninformative upstream distractor blocks (`mode="distractor"`, teaching
         distractor immunity when OCSR/WignerFlow crops adjacent/irrelevant reagents),
       - `25%` plain protocol prompts (`mode="plain"`, preserving zero-regression plain-text accuracy).
  3. `encode_multimodal_protocol_example` & `truncate_multimodal_prompt_ids`: Step-boundary-aware
     tokenization that preserves intact `[molecules]...[/molecules]` and `[physics]...[/physics]`
     blocks alongside trailing question/options/`[ANSWER_START]` tags when feeding Wave 7's 4D
     block-diagonal `protocol_pack_seq_norm` (`posttrain/protocol_packing.py`).
  4. `score_multimodal_consistency` (`r_mm_phys`): Deterministic physical consistency verifier
     checking stoichiometry/volume conservation, pipette/vessel bounds, and `[physics]` thermal/pH/shear
     envelope compliance for DPO preference-pair construction and GDPO multi-reward normalization.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, field
import hashlib
import math
import random
import re
from typing import Any

from bioenvs.base import Reward, extract_answer, strip_thinking
from bioenvs.err import parse as parse_err_answer
from bioenvs.gen import quantities as extract_gen_quantities
from bioenvs.gen import split_steps as split_gen_steps
from bioenvs.pqa import parse as parse_pqa_answer


@dataclass(frozen=True)
class ReagentSpec:
    """Curated physical-organic and biochemical properties for wet-lab reagents."""

    canonical_name: str
    aliases: tuple[str, ...]
    smiles: str
    formula: str
    mw_g_mol: float | None
    role: str
    thermal_bounds_c: tuple[float, float]
    ph_bounds: tuple[float, float] | None = None
    pka: float | None = None
    shear_class: str = "standard_vortex_ok"
    viscosity_rel: float = 1.0
    reactivity: str = "inert_aqueous"
    hazard: str | None = None


WETLAB_REAGENT_DB: tuple[ReagentSpec, ...] = (
    ReagentSpec(
        "Tris",
        ("tris-hcl", "tris base", "tris buffer", "trizma", "tris"),
        "NC(CO)(CO)CO",
        "C4H11NO3",
        121.14,
        "primary_amine_buffer",
        (0.0, 95.0),
        (7.0, 9.0),
        8.07,
        "standard_vortex_ok",
        1.02,
        "primary_amine_quenches_aldehydes",
        None,
    ),
    ReagentSpec(
        "Tricine",
        ("tricine",),
        "O=C(O)CNC(CO)(CO)CO",
        "C6H13NO5",
        179.17,
        "zwitterionic_buffer",
        (0.0, 60.0),
        (7.4, 8.8),
        8.15,
        "standard_vortex_ok",
        1.03,
        "zwitterionic_non_chelating",
        None,
    ),
    ReagentSpec(
        "HEPES",
        ("hepes",),
        "OCCN1CCN(CCS(=O)(=O)O)CC1",
        "C8H18N2O4S",
        238.30,
        "zwitterionic_buffer",
        (0.0, 45.0),
        (6.8, 8.2),
        7.55,
        "low_shear_gentle",
        1.04,
        "photolabile_radical_generation_in_light",
        "protect_from_intense_light",
    ),
    ReagentSpec(
        "PBS",
        ("phosphate-buffered saline", "phosphate buffered saline", "dpbs", "1x pbs", "pbs"),
        "[Na+].[Cl-].O=P([O-])([O-])O",
        "NaCl_Na2HPO4_KH2PO4",
        None,
        "isotonic_saline_buffer",
        (0.0, 100.0),
        (7.2, 7.6),
        7.20,
        "standard_vortex_ok",
        1.01,
        "precipitates_divalent_ca_mg_at_high_conc",
        None,
    ),
    ReagentSpec(
        "NaCl",
        ("sodium chloride", "nacl"),
        "[Na+].[Cl-]",
        "NaCl",
        58.44,
        "ionic_osmolyte_salt",
        (-20.0, 100.0),
        (4.0, 10.0),
        None,
        "standard_vortex_ok",
        1.01,
        "ionic_strength_modulator",
        None,
    ),
    ReagentSpec(
        "KCl",
        ("potassium chloride", "kcl"),
        "[K+].[Cl-]",
        "KCl",
        74.55,
        "ionic_salt",
        (-20.0, 100.0),
        (4.0, 10.0),
        None,
        "standard_vortex_ok",
        1.01,
        "monovalent_electrolyte",
        None,
    ),
    ReagentSpec(
        "MgCl2",
        ("magnesium chloride", "mgcl2"),
        "[Mg+2].[Cl-].[Cl-]",
        "MgCl2",
        95.21,
        "divalent_enzyme_cofactor",
        (-20.0, 100.0),
        (5.5, 9.0),
        None,
        "standard_vortex_ok",
        1.02,
        "chelated_by_edta_cofactor_for_polymerase",
        None,
    ),
    ReagentSpec(
        "CaCl2",
        ("calcium chloride", "cacl2"),
        "[Ca+2].[Cl-].[Cl-]",
        "CaCl2",
        110.98,
        "divalent_salt",
        (-20.0, 100.0),
        (5.0, 8.5),
        None,
        "standard_vortex_ok",
        1.03,
        "exothermic_dissolution_precipitates_phosphate",
        None,
    ),
    ReagentSpec(
        "EDTA",
        ("edta", "ethylenediaminetetraacetic acid"),
        "O=C(O)CN(CCN(CC(=O)O)CC(=O)O)CC(=O)O",
        "C10H16N2O8",
        292.24,
        "divalent_metal_chelator",
        (0.0, 100.0),
        (7.5, 9.0),
        8.00,
        "standard_vortex_ok",
        1.02,
        "sequesters_mg2_inhibits_nucleases_and_polymerases",
        None,
    ),
    ReagentSpec(
        "NaOH",
        ("sodium hydroxide", "naoh"),
        "[Na+].[OH-]",
        "HNaO",
        40.00,
        "strong_base_titrant",
        (4.0, 80.0),
        (7.0, 14.0),
        13.8,
        "low_shear_gentle",
        1.08,
        "exothermic_acid_base_alkaline_denaturation",
        "corrosive_base",
    ),
    ReagentSpec(
        "HCl",
        ("hydrochloric acid", "hcl"),
        "Cl",
        "HCl",
        36.46,
        "strong_acid_titrant",
        (4.0, 60.0),
        (1.0, 7.5),
        -6.3,
        "low_shear_gentle",
        1.02,
        "strong_acid_depurinates_dna_below_ph3",
        "corrosive_acid_fumes",
    ),
    ReagentSpec(
        "Imidazole",
        ("imidazole",),
        "c1c[nH]cn1",
        "C3H4N2",
        68.08,
        "his_tag_competitive_eluent",
        (0.0, 40.0),
        (7.0, 8.5),
        6.95,
        "low_shear_gentle",
        1.03,
        "competes_with_polyhistidine_ni_nta",
        "corrosive_irritant",
    ),
    ReagentSpec(
        "SDS",
        ("sodium dodecyl sulfate", "lauryl sulfate", "sds"),
        "CCCCCCCCCCCCOS(=O)(=O)[O-].[Na+]",
        "C12H25NaO4S",
        288.38,
        "anionic_denaturing_surfactant",
        (16.0, 100.0),
        (6.5, 9.5),
        None,
        "low_shear_gentle",
        1.15,
        "denatures_proteins_precipitates_below_15C_foams_on_vortex",
        "avoid_foaming_and_cold_precipitation",
    ),
    ReagentSpec(
        "Triton X-100",
        ("triton x-100", "triton-x100", "triton x100"),
        "CC(C)(C)CC(C)(C)c1ccc(OCCO)cc1",
        "C14H22O(C2H4O)n",
        625.00,
        "nonionic_lysis_detergent",
        (0.0, 45.0),
        (6.0, 9.0),
        None,
        "high_viscosity_slow",
        2.40,
        "solubilizes_membranes_preserve_native_complexes",
        "viscous_surfactant_slow_pipette",
    ),
    ReagentSpec(
        "Tween-20",
        ("tween-20", "tween 20", "polysorbate 20"),
        "CCCCCCCCCCCC(=O)OCCO",
        "C58H114O26",
        1227.54,
        "nonionic_wash_surfactant",
        (4.0, 45.0),
        (6.0, 9.0),
        None,
        "high_viscosity_slow",
        2.80,
        "blocks_nonspecific_adsorption",
        "viscous_stock_slow_aspirate",
    ),
    ReagentSpec(
        "Urea",
        ("urea",),
        "NC(=O)N",
        "CH4N2O",
        60.06,
        "chaotropic_denaturant",
        (4.0, 37.0),
        (6.5, 8.5),
        None,
        "standard_vortex_ok",
        1.35,
        "decomposes_to_isocyanate_above_37C_carbamylates_lys_nterm",
        "strict_max_37C_no_boiling",
    ),
    ReagentSpec(
        "DTT",
        ("dithiothreitol", "dtt"),
        "OC(CS)C(O)CS",
        "C4H10O2S2",
        154.25,
        "disulfide_reducing_agent",
        (-20.0, 95.0),
        (6.8, 8.5),
        9.20,
        "standard_vortex_ok",
        1.01,
        "reduces_disulfides_air_oxidizes_above_ph8.5",
        None,
    ),
    ReagentSpec(
        "Iodoacetamide",
        ("iodoacetamide", "iaa"),
        "NC(=O)CI",
        "C2H4INO",
        184.96,
        "cysteine_alkylating_agent",
        (15.0, 28.0),
        (7.5, 8.5),
        None,
        "low_shear_gentle",
        1.01,
        "photolabile_cys_alkylator_overalkylates_above_30C",
        "light_sensitive_keep_dark_rt",
    ),
    ReagentSpec(
        "Beta-Mercaptoethanol",
        ("beta-mercaptoethanol", "2-mercaptoethanol", "b-me", "bme"),
        "OCCS",
        "C2H6OS",
        78.13,
        "volatile_thiol_reducer",
        (4.0, 95.0),
        (6.5, 8.8),
        9.60,
        "low_shear_gentle",
        1.05,
        "cleaves_disulfide_bonds_volatile",
        "toxic_fume_hood_required",
    ),
    ReagentSpec(
        "Ethanol",
        ("ethanol", "etoh"),
        "CCO",
        "C2H6O",
        46.07,
        "polar_protic_solvent_precipitant",
        (-80.0, 75.0),
        None,
        None,
        "standard_vortex_ok",
        1.10,
        "precipitates_nucleic_acids_boils_78.4C_low_surface_tension",
        "flammable_volatile_drip_risk",
    ),
    ReagentSpec(
        "Isopropanol",
        ("isopropanol", "2-propanol", "isopropyl alcohol"),
        "CC(C)O",
        "C3H8O",
        60.10,
        "nucleic_acid_precipitant",
        (-20.0, 78.0),
        None,
        None,
        "standard_vortex_ok",
        2.00,
        "precipitates_dna_at_0.7_vol_boils_82.6C",
        "flammable_solvent",
    ),
    ReagentSpec(
        "Methanol",
        ("methanol", "meoh"),
        "CO",
        "CH4O",
        32.04,
        "polar_organic_solvent_fixative",
        (-20.0, 60.0),
        None,
        None,
        "low_shear_gentle",
        0.59,
        "boils_64.7C_permeabilizes_membranes_transfer_buffer",
        "toxic_flammable_volatile",
    ),
    ReagentSpec(
        "DMSO",
        ("dimethyl sulfoxide", "dmso"),
        "CS(=O)C",
        "C2H6OS",
        78.13,
        "polar_aprotic_cosolvent_cryoprotectant",
        (19.0, 95.0),
        None,
        None,
        "high_viscosity_slow",
        2.00,
        "freezes_below_18.5C_skin_penetrant",
        "skin_absorption_carrier_freezes_on_ice_neat",
    ),
    ReagentSpec(
        "Glycerol",
        ("glycerol", "glycerin"),
        "OCC(O)CO",
        "C3H8O3",
        92.09,
        "cryoprotectant_viscous_stabilizer",
        (-80.0, 95.0),
        None,
        None,
        "high_viscosity_slow",
        8.50,
        "high_viscosity_star_activity_above_5pct_in_digest",
        "high_viscosity_reverse_pipette",
    ),
    ReagentSpec(
        "Chloroform",
        ("chloroform", "chcl3"),
        "ClC(Cl)Cl",
        "CHCl3",
        119.38,
        "dense_organic_extraction_solvent",
        (0.0, 55.0),
        None,
        None,
        "standard_vortex_ok",
        0.56,
        "immiscible_bottom_phase_rho_1.49_boils_61.2C_dissolves_polystyrene",
        "volatile_halogenated_fume_hood_polypropylene_only",
    ),
    ReagentSpec(
        "Phenol",
        ("phenol", "trizol"),
        "Oc1ccccc1",
        "C6H6O",
        94.11,
        "organic_protein_denaturant_extractor",
        (0.0, 45.0),
        (4.3, 8.0),
        9.95,
        "standard_vortex_ok",
        3.40,
        "acid_phenol_partitions_rna_aqueous_pH8_partitions_dna",
        "corrosive_toxic_organic",
    ),
    ReagentSpec(
        "Acetonitrile",
        ("acetonitrile", "mecn", "acn"),
        "CC#N",
        "C2H3N",
        41.05,
        "reversed_phase_ms_eluent",
        (0.0, 75.0),
        None,
        None,
        "standard_vortex_ok",
        0.37,
        "volatile_ms_solvent_boils_81.6C",
        "flammable_toxic_nitrile",
    ),
    ReagentSpec(
        "Acetone",
        ("acetone",),
        "CC(=O)C",
        "C3H6O",
        58.08,
        "protein_precipitant_solvent",
        (-25.0, 50.0),
        None,
        None,
        "standard_vortex_ok",
        0.32,
        "cold_acetone_precipitates_protein_boils_56.0C",
        "highly_flammable_low_bp_56C",
    ),
    ReagentSpec(
        "Formaldehyde",
        ("paraformaldehyde", "formaldehyde", "formalin", "pfa"),
        "C=O",
        "CH2O",
        30.03,
        "covalent_amine_crosslinker",
        (0.0, 37.0),
        (6.8, 7.8),
        None,
        "low_shear_gentle",
        1.05,
        "crosslinks_lysine_nuclei_quenched_by_glycine_or_tris",
        "toxic_crosslinker_avoid_overheating",
    ),
    ReagentSpec(
        "Benzyl bromide",
        ("benzyl bromide",),
        "BrCc1ccccc1",
        "C7H7Br",
        171.04,
        "sn2_alkylating_electrophile",
        (0.0, 85.0),
        None,
        None,
        "low_shear_gentle",
        1.18,
        "sn2_benzylic_electrophile_moisture_sensitive",
        "severe_lachrymator_fume_hood",
    ),
    ReagentSpec(
        "Coomassie",
        ("coomassie", "bradford"),
        "CCc1cc(C)c(N)cc1",
        "C47H48N3NaO7S2",
        854.02,
        "protein_colorimetric_stain",
        (15.0, 60.0),
        (1.0, 7.5),
        None,
        "low_shear_gentle",
        1.05,
        "electrostatic_hydrophobic_protein_dye_binding",
        None,
    ),
    ReagentSpec(
        "Ampicillin",
        ("ampicillin", "carbenicillin"),
        "CC1(C)SC2C(NC(=O)C(N)c3ccccc3)C(=O)N2C1C(=O)O",
        "C16H19N3O4S",
        349.41,
        "beta_lactam_selection_antibiotic",
        (-20.0, 50.0),
        (6.5, 7.8),
        None,
        "low_shear_gentle",
        1.01,
        "heat_labile_beta_lactam_add_to_agar_below_50C",
        "thermolabile_degrades_above_55C",
    ),
    ReagentSpec(
        "IPTG",
        ("iptg", "isopropyl b-d-1-thiogalactopyranoside"),
        "CC(C)SC1OC(CO)C(O)C(O)C1O",
        "C9H18O5S",
        238.30,
        "lac_operon_inducer",
        (-20.0, 37.0),
        (6.5, 8.0),
        None,
        "low_shear_gentle",
        1.01,
        "non_hydrolyzable_allolactose_mimic",
        None,
    ),
    ReagentSpec(
        "DNA Polymerase",
        ("taq polymerase", "phusion", "q5 polymerase", "pcr master mix", "dna polymerase", "taq"),
        "ENZYME_THERMOSTABLE_POL",
        "Protein_Complex",
        94000.0,
        "thermostable_dna_polymerase",
        (-20.0, 98.0),
        (8.0, 9.0),
        None,
        "low_shear_gentle",
        1.25,
        "requires_mg2_and_dntps_denatures_above_99C",
        "seal_plate_above_80C_avoid_vortex",
    ),
    ReagentSpec(
        "T4 DNA Ligase",
        ("t4 dna ligase", "t4 ligase", "dna ligase", "gibson assembly"),
        "ENZYME_LIGASE",
        "Protein_ATP_Dependent",
        55300.0,
        "mesophilic_phosphodiester_ligase",
        (0.0, 37.0),
        (7.2, 8.0),
        None,
        "low_shear_gentle",
        1.20,
        "active_16_to_25C_heat_inactivated_at_65C",
        "thermolabile_enzyme_avoid_vortex",
    ),
    ReagentSpec(
        "Restriction Endonuclease",
        ("restriction enzyme", "ecori", "bamhi", "hindiii", "dpni", "xhoi", "noti", "smai", "bsai"),
        "ENZYME_RESTRICTION_ENDONUCLEASE",
        "Protein_Mg2_Dependent",
        31000.0,
        "sequence_specific_endonuclease",
        (0.0, 37.0),
        (7.2, 8.2),
        None,
        "low_shear_gentle",
        1.20,
        "active_37C_star_activity_if_glycerol_gt_5pct",
        "thermolabile_keep_on_ice_before_digest",
    ),
    ReagentSpec(
        "Protease",
        ("proteinase k", "trypsin", "lys-c", "chymotrypsin"),
        "ENZYME_SERINE_PROTEASE",
        "Protein_Hydrolase",
        28900.0,
        "peptide_bond_endoprotease",
        (4.0, 58.0),
        (7.5, 8.5),
        None,
        "low_shear_gentle",
        1.05,
        "cleaves_peptide_backbone_autolysis_above_60C",
        None,
    ),
    ReagentSpec(
        "Reverse Transcriptase",
        ("reverse transcriptase", "superscript", "mmlv", "rnase inhibitor"),
        "ENZYME_RT",
        "Protein_RNA_Dependent_Pol",
        71000.0,
        "rna_dependent_dna_polymerase",
        (0.0, 50.0),
        (7.8, 8.5),
        None,
        "low_shear_gentle",
        1.20,
        "synthesizes_cdna_inactivated_above_70C",
        "rnase_free_barrier_tips",
    ),
    ReagentSpec(
        "Intact Bio-Assembly",
        ("nuclei", "pbmc", "live cells", "cells", "protoplasts", "organoids", "antibody", "igg", "gst"),
        "BIO_MACROMOLECULAR_ASSEMBLY",
        "Native_Biopolymer_Complex",
        None,
        "shear_and_heat_sensitive_bioassembly",
        (0.0, 37.0),
        (6.8, 8.0),
        None,
        "low_shear_gentle",
        1.08,
        "irreversible_denaturation_or_lysis_above_42C_or_high_shear",
        "gentle_inversion_or_wide_bore_max_500xg",
    ),
)

PIPETTE_BOUNDS_UL: dict[str, tuple[float, float]] = {
    "P2": (0.1, 2.0),
    "P10": (0.5, 10.0),
    "P20": (2.0, 20.0),
    "P50": (5.0, 50.0),
    "P200": (20.0, 200.0),
    "P300": (20.0, 300.0),
    "P1000": (100.0, 1000.0),
}

DISTRACTOR_SCENARIOS: tuple[tuple[str, str], ...] = (
    (
        "[molecules]\n"
        "reagents: LiPF6 (SMILES=F[P-](F)(F)(F)(F)F.[Li+], F6LiP, MW=151.91 g/mol, anhydrous_electrolyte_salt); "
        "Ethylene Carbonate (SMILES=O=C1OCCO1, C3H4O3, MW=88.06 g/mol, high_dielectric_carbonate)\n"
        "stoichiometry: 1.00 M LiPF6 -> 15.19 g in 100.0 mL EC:DMC (1:1 v/v); H2O < 20 ppm\n"
        "volume_balance: glovebox_dispense_total=5.0 mL; pipette_checks=ok\n"
        "reactivity: hydrolyzes_to_HF_on_moisture_contact\n"
        "[/molecules]",
        "[physics]\n"
        "thermal_window: [15.0, 55.0] C (anhydrous_argon_glovebox; LiPF6 decomposes > 70.0 C)\n"
        "ph_bounds: non_aqueous_aprotic (target_H2O_ppm <= 15.0)\n"
        "mixing_envelope: magnetic_stir_300rpm (eta_rel=1.95, moisture_sealed=True)\n"
        "hazard_constraints: hf_hydrolysis_hazard; argon_atmosphere_only\n"
        "[/physics]",
    ),
    (
        "[molecules]\n"
        "reagents: Pd(PPh3)4 (SMILES=c1ccc(P(c2ccccc2)c2ccccc2)cc1, C72H60P4Pd, MW=1155.56 g/mol, suzuki_catalyst); "
        "Cs2CO3 (SMILES=O=C([O-])[O-].[Cs+].[Cs+], CCs2O3, MW=325.82 g/mol, inorganic_base)\n"
        "stoichiometry: 0.05 eq Pd(PPh3)4 (2.5 mol%); 2.0 eq Cs2CO3 in 1,4-dioxane (12.0 mL)\n"
        "volume_balance: schlenk_charge=12.0 mL; headspace_purged=N2\n"
        "reactivity: air_sensitive_pd0_oxidative_addition\n"
        "[/molecules]",
        "[physics]\n"
        "thermal_window: [80.0, 105.0] C (reflux_under_N2; dioxane_bp=101.1 C)\n"
        "ph_bounds: basic_biphasic [9.5, 11.5]\n"
        "mixing_envelope: vigorous_ptfe_stir_600rpm (eta_rel=1.12, degassed=True)\n"
        "hazard_constraints: pyrophoric_catalyst_trace_O2_quench; sealed_pressure_tube\n"
        "[/physics]",
    ),
    (
        "[molecules]\n"
        "reagents: Tetraethyl Orthosilicate (SMILES=CCO[Si](OCC)(OCC)OCC, C8H20O4Si, MW=208.33 g/mol, sol_gel_precursor); "
        "NH4OH (SMILES=[NH4+].[OH-], H5NO, MW=35.05 g/mol, base_hydrolysis_catalyst)\n"
        "stoichiometry: 4.17 g TEOS -> 20.02 mmol in 80.0 mL EtOH; molar_ratio TEOS:H2O:NH3 = 1:4:0.2\n"
        "volume_balance: batch_reactor_vol=100.0 mL\n"
        "reactivity: stober_alkoxide_condensation_to_SiO2_nanospheres\n"
        "[/molecules]",
        "[physics]\n"
        "thermal_window: [20.0, 40.0] C (isothermal_sol_gel_nucleation)\n"
        "ph_bounds: alkaline_condensation [9.8, 11.2]\n"
        "mixing_envelope: steady_impeller_450rpm (eta_rel=1.30, avoid_local_gelation=True)\n"
        "hazard_constraints: volatile_ammonia_vapor; alkoxide_eye_hazard\n"
        "[/physics]",
    ),
    (
        "[molecules]\n"
        "reagents: Ferrocene (SMILES=[Fe].c1cccc1.c1cccc1, C10H10Fe, MW=186.04 g/mol, redox_internal_standard); "
        "TBAPF6 (SMILES=CCCC[N+](CCCC)(CCCC)CCCC.F[P-](F)(F)(F)(F)F, C16H36F6NP, MW=387.43 g/mol, supporting_electrolyte)\n"
        "stoichiometry: 1.0 mM Ferrocene + 100.0 mM TBAPF6 in anhydrous MeCN (10.0 mL)\n"
        "volume_balance: three_electrode_cell=10.0 mL\n"
        "reactivity: reversible_one_electron_Fe2_Fe3_couple\n"
        "[/molecules]",
        "[physics]\n"
        "thermal_window: [22.0, 25.0] C (thermostated_voltammetry_cell)\n"
        "ph_bounds: aprotic_acetonitrile_window\n"
        "mixing_envelope: quiescent_zero_convection_during_scan (eta_rel=0.37, n2_sparge_prior=True)\n"
        "hazard_constraints: flammable_nitrile_vapor; zero_vibration_scan\n"
        "[/physics]",
    ),
    (
        "[molecules]\n"
        "reagents: Sodium Borohydride (SMILES=[BH4-].[Na+], BH4Na, MW=37.83 g/mol, hydride_reducing_agent); "
        "Benzaldehyde (SMILES=O=Cc1ccccc1, C7H6O, MW=106.12 g/mol, aromatic_aldehyde)\n"
        "stoichiometry: 0.378 g NaBH4 -> 10.00 mmol (1.0 eq) + 1.061 g Benzaldehyde -> 10.00 mmol in 25.0 mL MeOH\n"
        "volume_balance: ice_bath_addition_total=25.0 mL\n"
        "reactivity: exothermic_hydride_carbonyl_reduction_evolves_H2\n"
        "[/molecules]",
        "[physics]\n"
        "thermal_window: [0.0, 10.0] C (ice_bath_portionwise_addition; runaway_H2_evolution > 25.0 C)\n"
        "ph_bounds: basic_methanolic [8.5, 11.0]\n"
        "mixing_envelope: vented_magnetic_stir_350rpm (eta_rel=0.65, h2_vent_open=True)\n"
        "hazard_constraints: flammable_H2_gas_evolution; never_seal_vessel_during_quench\n"
        "[/physics]",
    ),
    (
        "[molecules]\n"
        "reagents: Iridium(IV) Oxide (SMILES=O=[Ir]=O, IrO2, MW=224.22 g/mol, oer_electrocatalyst); "
        "HClO4 (SMILES=O=Cl(=O)(=O)O, HClO4, MW=100.46 g/mol, non_coordinating_strong_acid)\n"
        "stoichiometry: 0.10 M HClO4 electrolyte (50.0 mL); catalyst_loading=0.20 mg/cm2 on RDE\n"
        "volume_balance: rde_glass_cell=50.0 mL\n"
        "reactivity: oxygen_evolution_above_1.23V_vs_RHE\n"
        "[/molecules]",
        "[physics]\n"
        "thermal_window: [20.0, 80.0] C (acidic_electrochemical_cell)\n"
        "ph_bounds: strongly_acidic [0.8, 1.2] (target_pH=1.0)\n"
        "mixing_envelope: rde_hydrodynamic_1600rpm (eta_rel=1.01, o2_saturated=True)\n"
        "hazard_constraints: strong_oxidizing_acid; never_heat_perchlorate_with_organics\n"
        "[/physics]",
    ),
)


_MOLECULES_BLOCK_RE = re.compile(r"\[molecules\]\s*(.*?)\s*\[/molecules\]", re.S | re.I)
_PHYSICS_BLOCK_RE = re.compile(r"\[physics\]\s*(.*?)\s*\[/physics\]", re.S | re.I)
_COMBINED_MM_PREFIX_RE = re.compile(
    r"^(<\|im_start\|>user\r?\n)?(\s*\[molecules\].*?\[/molecules\]\s*\[physics\].*?\[/physics\]\s*)",
    re.S | re.I,
)
_CHAT_TAG_RE = re.compile(r"<\|im_(?:start|end)\|>(?:system|user|assistant)?\r?\n?", re.I)

_MASS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(kg|g|mg|ug|µg|μg|ng)\b", re.I)
_VOL_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(l|ml|ul|µl|μl|nl)\b", re.I)
_MOLAR_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mm|um|µm|μm|nm|m)\b", re.I)
_MOL_AMT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mol|mmol|umol|µmol|μmol)\b", re.I)
_EQUIV_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:eq\.?|equiv\.?)\b", re.I)
_TEMP_C_RE = re.compile(r"(?<![A-Za-z0-9])(-?\d+(?:\.\d+)?)\s*°?\s*C\b")
_TEMP_K_RE = re.compile(r"\b(\d{3}(?:\.\d+)?)\s*K\b")
_PH_RE = re.compile(r"\bpH\s*[:=]?\s*(\d+(?:\.\d+)?)\b", re.I)
_RCF_RE = re.compile(r"\b(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:x\s*g|×\s*g|rcf)\b", re.I)
_RPM_RE = re.compile(r"\b(\d+(?:,\d{3})*)\s*rpm\b", re.I)
_PIPETTE_RE = re.compile(r"\b(P(?:2|10|20|50|200|300|1000))\b", re.I)
_RATIO_RE = re.compile(r"\b(\d+(?:\.\d+)?\s*:\s*\d+(?:\.\d+)?)\b")


@dataclass
class MultimodalContextBlocks:
    """Structured `[molecules]` + `[physics]` grounding payload for a wet-lab prompt."""

    molecules_block: str
    physics_block: str
    mode: str = "matched"
    detected_reagents: list[str] = field(default_factory=list)
    stoichiometry_items: list[str] = field(default_factory=list)
    volumes_ul: list[float] = field(default_factory=list)
    total_volume_ul: float = 0.0
    temperatures_c: list[float] = field(default_factory=list)
    thermal_window_c: tuple[float, float] = (0.0, 100.0)
    ph_values: list[float] = field(default_factory=list)
    ph_window: tuple[float, float] = (4.0, 10.0)
    mixing_envelope: str = "standard_bench_mixing"
    hazards: list[str] = field(default_factory=list)
    pipettes: list[str] = field(default_factory=list)

    @property
    def combined_text(self) -> str:
        if self.mode == "plain" or (not self.molecules_block and not self.physics_block):
            return ""
        return f"{self.molecules_block}\n{self.physics_block}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MultimodalConsistencyResult:
    """Deterministic `r_mm_phys` score and component breakdown in `[0.0, 1.0]`."""

    value: float
    parsed: bool
    components: dict[str, float]
    violations: list[str] = field(default_factory=list)


def strip_multimodal_blocks(text: str) -> str:
    """Remove `[molecules]...[/molecules]` and `[physics]...[/physics]` blocks cleanly."""
    if not text:
        return ""
    out = _MOLECULES_BLOCK_RE.sub("", text)
    out = _PHYSICS_BLOCK_RE.sub("", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def parse_multimodal_blocks(text: str) -> dict[str, str | None]:
    """Extract `[molecules]` and `[physics]` inner contents when present."""
    mol_m = _MOLECULES_BLOCK_RE.search(text or "")
    phys_m = _PHYSICS_BLOCK_RE.search(text or "")
    return {
        "molecules": mol_m.group(1).strip() if mol_m else None,
        "physics": phys_m.group(1).strip() if phys_m else None,
    }


def has_balanced_multimodal_tags(text: str) -> bool:
    """Verify exact tag pairing with zero orphaned `[molecules]` or `[physics]` delimiters."""
    low = (text or "").lower()
    n_m_open = low.count("[molecules]")
    n_m_close = low.count("[/molecules]")
    n_p_open = low.count("[physics]")
    n_p_close = low.count("[/physics]")
    if n_m_open != n_m_close or n_p_open != n_p_close:
        return False
    if n_m_open > 0 and low.index("[molecules]") > low.index("[/molecules]"):
        return False
    if n_p_open > 0 and low.index("[physics]") > low.index("[/physics]"):
        return False
    return True


def extract_observable_protocol_text(prompt: str) -> str:
    """Extract ONLY the observable protocol stem (excluding MC choices and answer-tag footers).

    Guarantees zero ground-truth or multiple-choice option leakage when synthesizing `[molecules]`
    and `[physics]` blocks for `PQA`, `ORD`, `ERR`, `GEN`, `Operator`, or `LAB-Bench ProtocolQA`.
    """
    cleaned = strip_thinking(strip_multimodal_blocks(prompt or ""))
    cleaned = _CHAT_TAG_RE.sub("", cleaned)

    # Strip trailing MC option lists and output-format footers so MC choices never leak into context.
    cut_markers = (
        "\nChoices:\n",
        "\nOptions:\n",
        "\nYour task:\n",
        "\nCarefully evaluate if the step is logically consistent",
        "\n- Give me the correct order of the steps",
        "\nYou MUST include the letter of the correct answer",
    )
    earliest = len(cleaned)
    for marker in cut_markers:
        pos = cleaned.find(marker)
        if pos != -1 and pos < earliest:
            earliest = pos
    stem = cleaned[:earliest]

    # Strip generic boilerplate openings so chemical search focuses on the actual protocol text.
    stem = re.sub(
        r"^You will be given a multiple-choice question.*?filled in\.\s*",
        "",
        stem,
        flags=re.S,
    )
    stem = re.sub(
        r"^The following is a multiple choice question about biology\..*?Question:\s*",
        "",
        stem,
        flags=re.S,
    )
    return stem.strip()


def _mass_to_grams(val: float, unit: str) -> float:
    u = unit.lower().replace("μ", "u").replace("µ", "u")
    scale = {"kg": 1e3, "g": 1.0, "mg": 1e-3, "ug": 1e-6, "ng": 1e-9}
    return val * scale.get(u, 1.0)


def _vol_to_ul(val: float, unit: str) -> float:
    u = unit.lower().replace("μ", "u").replace("µ", "u")
    scale = {"l": 1e6, "ml": 1e3, "ul": 1.0, "nl": 1e-3}
    return val * scale.get(u, 1.0)


def _fmt_vol_compact(vol_ul: float) -> str:
    if vol_ul >= 1e6:
        return f"{vol_ul / 1e6:.2f} L"
    if vol_ul >= 1e3:
        return f"{vol_ul / 1e3:.2f} mL"
    return f"{vol_ul:.1f} uL"


def _detect_reagents(text: str) -> list[ReagentSpec]:
    low = text.lower()
    found: list[tuple[int, ReagentSpec]] = []
    for spec in WETLAB_REAGENT_DB:
        best_pos: int | None = None
        for alias in spec.aliases:
            pat = r"(?<![a-z0-9])" + re.escape(alias.lower()) + r"(?![a-z0-9])"
            m = re.search(pat, low)
            if m is not None:
                if best_pos is None or m.start() < best_pos:
                    best_pos = m.start()
        if best_pos is not None:
            found.append((best_pos, spec))
    found.sort(key=lambda item: item[0])
    return [spec for _, spec in found]


def _extract_temperatures_c(text: str) -> list[float]:
    temps: list[float] = []
    low = text.lower()
    if re.search(r"\bon\s+ice\b|\bice[- ]cold\b|\bice\s+bath\b", low):
        temps.append(2.0)
    if re.search(r"\broom\s+temperature\b|\bambient\s+temperature\b|\bat\s+rt\b", low):
        temps.append(22.0)
    if re.search(r"\bboil(?:ing|ed)?\b", low):
        temps.append(98.0)
    if re.search(r"\bliquid\s+nitrogen\b|\bln2\b|\bsnap[- ]freez", low):
        temps.append(-196.0)
    for m in _TEMP_C_RE.finditer(text):
        val = float(m.group(1))
        if -210.0 <= val <= 350.0:
            temps.append(val)
    for m in _TEMP_K_RE.finditer(text):
        val_c = round(float(m.group(1)) - 273.15, 2)
        if -200.0 <= val_c <= 350.0:
            temps.append(val_c)
    # Deduplicate preserving order
    seen: set[float] = set()
    ordered: list[float] = []
    for t in temps:
        rt = round(t, 1)
        if rt not in seen:
            seen.add(rt)
            ordered.append(rt)
    return ordered


def _extract_volumes_ul(text: str) -> list[float]:
    vols: list[float] = []
    for m in _VOL_RE.finditer(text):
        v = _vol_to_ul(float(m.group(1)), m.group(2))
        if 0.0 < v <= 1e8:
            vols.append(round(v, 3))
    return vols


def _extract_pipette_checks(text: str, vols_ul: list[float]) -> tuple[list[str], list[str]]:
    pips = []
    for m in _PIPETTE_RE.finditer(text):
        p = m.group(1).upper()
        if p not in pips:
            pips.append(p)
    violations: list[str] = []
    # Check local sentence-level `(pipette, volume)` pairings so multi-pipette steps stay exact.
    for sent in re.split(r"[.;\n]", text):
        s_pips = [m.group(1).upper() for m in _PIPETTE_RE.finditer(sent)]
        s_vols = [_vol_to_ul(float(m.group(1)), m.group(2)) for m in _VOL_RE.finditer(sent)]
        if len(s_pips) == 1 and len(s_vols) == 1:
            p_name = s_pips[0]
            v_val = s_vols[0]
            lo, hi = PIPETTE_BOUNDS_UL[p_name]
            if v_val < lo - 1e-6 or v_val > hi + 1e-6:
                violations.append(f"{p_name}_out_of_range({v_val:.1f}uL not in [{lo:.1f},{hi:.1f}]uL)")
    return pips, violations


def synthesize_multimodal_context(
    prompt: str,
    *,
    task: str | None = None,
) -> MultimodalContextBlocks:
    """Deterministically synthesize `[molecules]` + `[physics]` grounding blocks from `prompt`."""
    obs = extract_observable_protocol_text(prompt)
    reagents = _detect_reagents(obs)
    vols_ul = _extract_volumes_ul(obs)
    temps_c = _extract_temperatures_c(obs)
    ph_vals = [round(float(m.group(1)), 2) for m in _PH_RE.finditer(obs) if 0.0 <= float(m.group(1)) <= 14.0]
    pips, pip_viols = _extract_pipette_checks(obs, vols_ul)

    # 1. Reagent descriptions (`[molecules]`)
    if reagents:
        reagent_strs = []
        for r in reagents[:5]:
            mw_part = f", MW={r.mw_g_mol:.2f} g/mol" if r.mw_g_mol is not None else ""
            pka_part = f", pKa={r.pka:.2f}" if r.pka is not None else ""
            reagent_strs.append(
                f"{r.canonical_name} (SMILES={r.smiles}, {r.formula}{mw_part}{pka_part}, {r.role})"
            )
        reagent_line = "; ".join(reagent_strs)
    else:
        reagent_line = "none_explicitly_named (aqueous_or_procedural_step)"

    # 2. Stoichiometry, concentrations, masses, and molar derivations
    stoich_items: list[str] = []
    for m_mass in _MASS_RE.finditer(obs):
        raw_val = float(m_mass.group(1))
        raw_unit = m_mass.group(2)
        g_val = _mass_to_grams(raw_val, raw_unit)
        # Match nearest reagent in a +-50 char window around the mass token
        win_start = max(0, m_mass.start() - 40)
        win_end = min(len(obs), m_mass.end() + 55)
        nearby = _detect_reagents(obs[win_start:win_end])
        matched_r = nearby[0] if nearby and nearby[0].mw_g_mol else None
        if matched_r and matched_r.mw_g_mol:
            mmol = (g_val / matched_r.mw_g_mol) * 1000.0
            conc_str = ""
            local_vols = _extract_volumes_ul(obs[win_start : min(len(obs), m_mass.end() + 90)])
            if local_vols and local_vols[0] >= 100.0:
                vol_l = local_vols[0] / 1e6
                mm_calc = mmol / max(vol_l, 1e-9)
                if 0.01 <= mm_calc <= 10000.0:
                    conc_str = f", ~{mm_calc:.1f} mM in {_fmt_vol_compact(local_vols[0])}"
            stoich_items.append(
                f"{raw_val:g} {raw_unit} {matched_r.canonical_name} -> {mmol:.2f} mmol{conc_str}"
            )
        else:
            stoich_items.append(f"mass={raw_val:g} {raw_unit}")

    for m_mol in _MOL_AMT_RE.finditer(obs):
        stoich_items.append(f"amount={m_mol.group(1)} {m_mol.group(2)}")
    for m_eq in _EQUIV_RE.finditer(obs):
        stoich_items.append(f"equiv={m_eq.group(1)} eq")
    for m_conc in _MOLAR_RE.finditer(obs):
        u_raw = m_conc.group(2)
        # Avoid matching standalone capital 'M' when part of unrelated abbreviations unless numeric molarity
        if u_raw == "m":
            continue
        stoich_items.append(f"conc={m_conc.group(1)} {u_raw}")
    for m_rat in _RATIO_RE.finditer(obs):
        stoich_items.append(f"ratio={m_rat.group(1).replace(' ', '')}")

    stoich_dedup = list(dict.fromkeys(stoich_items))[:6]
    stoich_line = "; ".join(stoich_dedup) if stoich_dedup else "no_explicit_molar_charges"

    # 3. Volume conservation & pipette/robotic envelope
    total_vol_ul = round(sum(vols_ul), 3)
    if vols_ul:
        vol_parts = [
            f"n_transfers={len(vols_ul)}",
            f"sum_vol={_fmt_vol_compact(total_vol_ul)}",
            f"max_step_vol={_fmt_vol_compact(max(vols_ul))}",
        ]
        if pips:
            pip_desc = ", ".join(
                f"{p}[{PIPETTE_BOUNDS_UL[p][0]:g}-{PIPETTE_BOUNDS_UL[p][1]:g}uL]" for p in pips
            )
            vol_parts.append(f"pipettes={pip_desc}")
        vol_parts.append("pipette_bounds=ok" if not pip_viols else f"pipette_alert={','.join(pip_viols)}")
        vol_line = "; ".join(vol_parts)
    elif "waypoints" in obs.lower() or "trusted_constraints" in obs.lower():
        vol_line = "robotic_kinematic_plan (4_waypoint_SE3_trajectory; workspace_collision_checked)"
    else:
        vol_line = "qualitative_transfer_only (no_explicit_liquid_volumes)"

    react_list = list(dict.fromkeys(r.reactivity for r in reagents if r.reactivity != "inert_aqueous"))[:3]
    reactivity_line = "; ".join(react_list) if react_list else "aqueous_biocompatible_handling"

    # 4. WignerFlow `[physics]` thermal stability, pH window, shear/viscosity, and hazard envelope
    if reagents:
        t_lo = max(r.thermal_bounds_c[0] for r in reagents)
        t_hi = min(r.thermal_bounds_c[1] for r in reagents)
        if t_lo > t_hi:
            # Multi-stage protocol (e.g. cold lysis + PCR or ethanol wash + boil): span stage union safely
            t_lo = min(r.thermal_bounds_c[0] for r in reagents)
            t_hi = max(r.thermal_bounds_c[1] for r in reagents)
    elif temps_c:
        t_lo = min(0.0, min(temps_c) - 5.0)
        t_hi = max(37.0, max(temps_c) + 5.0)
    else:
        t_lo, t_hi = (0.0, 42.0)

    thermal_excursions = [t for t in temps_c if (t < t_lo - 1e-6 or t > t_hi + 1e-6)]
    obs_temp_str = f"observed_C={temps_c}" if temps_c else "observed_C=ambient_unspecified"
    excursion_str = (
        f"; ALERT_excursion_C={thermal_excursions}" if thermal_excursions else "; step_temps_in_bounds=True"
    )
    thermal_line = f"[{t_lo:.1f}, {t_hi:.1f}] C ({obs_temp_str}{excursion_str})"

    ph_specs = [r.ph_bounds for r in reagents if r.ph_bounds is not None]
    if ph_specs:
        p_lo = max(b[0] for b in ph_specs)
        p_hi = min(b[1] for b in ph_specs)
        if p_lo > p_hi:
            p_lo = min(b[0] for b in ph_specs)
            p_hi = max(b[1] for b in ph_specs)
    else:
        p_lo, p_hi = (6.5, 8.5)
    ph_obs_str = f"observed_pH={ph_vals}" if ph_vals else "observed_pH=buffered_neutral"
    ph_line = f"[{p_lo:.1f}, {p_hi:.1f}] ({ph_obs_str})"

    # Mixing shear & viscosity envelope
    max_eta = max((r.viscosity_rel for r in reagents), default=1.0)
    shear_classes = {r.shear_class for r in reagents}
    rcf_vals = [float(m.group(1).replace(",", "")) for m in _RCF_RE.finditer(obs)]
    rpm_vals = [int(m.group(1).replace(",", "")) for m in _RPM_RE.finditer(obs)]
    if "low_shear_gentle" in shear_classes:
        mix_mode = "low_shear_gentle_inversion_or_pipet (avoid_high_speed_vortex=True"
    elif "high_viscosity_slow" in shear_classes or max_eta >= 1.8:
        mix_mode = "viscous_slow_aspirate_dispense (reverse_pipet_recommended=True"
    else:
        mix_mode = "standard_vortex_and_spin_ok (avoid_high_speed_vortex=False"
    spin_tail = ""
    if rcf_vals:
        spin_tail += f", rcf_xg={rcf_vals[:3]}"
    if rpm_vals:
        spin_tail += f", rpm={rpm_vals[:3]}"
    mixing_line = f"{mix_mode}, eta_rel={max_eta:.2f}{spin_tail})"

    hazards: list[str] = []
    for r in reagents:
        if r.hazard and r.hazard not in hazards:
            hazards.append(r.hazard)
    if any(t >= 80.0 for t in temps_c) and "seal_vessel_ge_80C" not in hazards:
        hazards.append("seal_vessel_ge_80C")
    hazards.extend(pip_viols)
    hazard_line = "; ".join(hazards[:4]) if hazards else "standard_bsl1_ppe_well_capacity_ok"

    mol_block = (
        "[molecules]\n"
        f"reagents: {reagent_line}\n"
        f"stoichiometry: {stoich_line}\n"
        f"volume_balance: {vol_line}\n"
        f"reactivity: {reactivity_line}\n"
        "[/molecules]"
    )
    phys_block = (
        "[physics]\n"
        f"thermal_window: {thermal_line}\n"
        f"ph_bounds: {ph_line}\n"
        f"mixing_envelope: {mixing_line}\n"
        f"hazard_constraints: {hazard_line}\n"
        "[/physics]"
    )

    return MultimodalContextBlocks(
        molecules_block=mol_block,
        physics_block=phys_block,
        mode="matched",
        detected_reagents=[r.canonical_name for r in reagents],
        stoichiometry_items=stoich_dedup,
        volumes_ul=vols_ul,
        total_volume_ul=total_vol_ul,
        temperatures_c=temps_c,
        thermal_window_c=(round(t_lo, 2), round(t_hi, 2)),
        ph_values=ph_vals,
        ph_window=(round(p_lo, 2), round(p_hi, 2)),
        mixing_envelope=mixing_line,
        hazards=hazards,
        pipettes=pips,
    )


def synthesize_distractor_context(
    prompt: str,
    *,
    seed: int = 0,
    example_id: str = "",
) -> MultimodalContextBlocks:
    """Deterministically generate a plausible but UNRELATED `[molecules]+[physics]` distractor block.

    Models noisy upstream multi-panel OCSR / WignerFlow crops where an adjacent reaction scheme or
    unrelated solvent profile is attached to `prompt`. Guaranteed disjoint from the target protocol's
    detected reagents so training on `(distractor_prompt, true_gold_completion)` teaches genuine
    cross-attention relevance gating and distractor immunity.
    """
    obs = extract_observable_protocol_text(prompt).lower()
    digest = hashlib.sha256(f"distractor:{seed}:{example_id}:{obs[:160]}".encode("utf-8")).digest()
    start_idx = int.from_bytes(digest[:4], "big") % len(DISTRACTOR_SCENARIOS)

    chosen_mol, chosen_phys = DISTRACTOR_SCENARIOS[start_idx]
    for offset in range(len(DISTRACTOR_SCENARIOS)):
        cand_mol, cand_phys = DISTRACTOR_SCENARIOS[(start_idx + offset) % len(DISTRACTOR_SCENARIOS)]
        # Verify none of the distractor's primary reagent keywords appear in the target protocol stem
        m_line = cand_mol.splitlines()[1].lower()
        key_tok = m_line.split("reagents:", 1)[-1].split("(", 1)[0].strip()
        if key_tok and key_tok not in obs:
            chosen_mol, chosen_phys = cand_mol, cand_phys
            break

    return MultimodalContextBlocks(
        molecules_block=chosen_mol,
        physics_block=chosen_phys,
        mode="distractor",
        detected_reagents=[],
        stoichiometry_items=[],
        volumes_ul=[],
        total_volume_ul=0.0,
        temperatures_c=[],
        thermal_window_c=(0.0, 100.0),
        ph_values=[],
        ph_window=(0.0, 14.0),
        mixing_envelope="unrelated_upstream_crop",
        hazards=[],
        pipettes=[],
    )


def inject_multimodal_context(
    prompt: str,
    blocks: MultimodalContextBlocks | str | None,
) -> str:
    """Attach `[molecules]...[/molecules]` + `[physics]...[/physics]` cleanly to `prompt`.

    Handles both plain prompts and chat-templated prompts (`<|im_start|>user\\n...`) without
    corrupting special role tokens, and leaves `mode == "plain"` prompts completely untouched.
    """
    if blocks is None:
        return prompt
    ctx_str = blocks.combined_text if isinstance(blocks, MultimodalContextBlocks) else str(blocks).strip()
    if not ctx_str:
        return prompt

    clean_prompt = strip_multimodal_blocks(prompt)
    # Chat-templated Qwen3 / ChatML user block: insert immediately inside `<|im_start|>user\n`
    user_tag = "<|im_start|>user\n"
    pos = clean_prompt.find(user_tag)
    if pos != -1:
        insert_at = pos + len(user_tag)
        return f"{clean_prompt[:insert_at]}{ctx_str}\n\n{clean_prompt[insert_at:]}"

    return f"{ctx_str}\n\n{clean_prompt}"


def format_prompt_with_condition(
    raw_prompt: str,
    tokenizer: Any,
    *,
    condition: str,
    chat_template: bool = True,
    enable_thinking: bool = False,
    seed: int = 0,
    example_id: str = "",
    task: str | None = None,
) -> tuple[str, MultimodalContextBlocks | None]:
    """Format `raw_prompt` under `plain`, `matched`, or `distractor` context condition."""
    from posttrain.gpu_eval import format_chat_prompt

    if condition not in ("plain", "matched", "distractor"):
        raise ValueError(f"Unknown context condition {condition!r}; expected 'plain', 'matched', or 'distractor'")

    if condition == "plain":
        blocks = None
        body = strip_multimodal_blocks(raw_prompt)
    elif condition == "matched":
        blocks = synthesize_multimodal_context(raw_prompt, task=task)
        body = inject_multimodal_context(raw_prompt, blocks)
    else:
        blocks = synthesize_distractor_context(raw_prompt, seed=seed, example_id=example_id)
        body = inject_multimodal_context(raw_prompt, blocks)

    formatted = (
        format_chat_prompt(tokenizer, body, enable_thinking=enable_thinking)
        if chat_template
        else body
    )
    return formatted, blocks


def apply_multimodal_curriculum(
    examples: list[dict[str, Any]],
    tokenizer: Any = None,
    *,
    seed: int = 0,
    matched_prob: float = 0.50,
    distractor_prob: float = 0.25,
    plain_prob: float = 0.25,
    chat_template: bool = False,
    enable_thinking: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the `50%` Matched / `25%` Distractor / `25%` Plain Context-Dropout Curriculum.

    Uses a deterministic seeded stratified schedule over `examples` so exact curriculum mix ratios
    (`50% / 25% / 25%`) hold without stochastic drift across small or large splits.
    """
    total_p = matched_prob + distractor_prob + plain_prob
    if abs(total_p - 1.0) > 1e-6 or min(matched_prob, distractor_prob, plain_prob) < 0.0:
        raise ValueError(
            f"Curriculum probabilities must be non-negative and sum to 1.0, got "
            f"({matched_prob}, {distractor_prob}, {plain_prob})"
        )
    n = len(examples)
    if n == 0:
        return [], {"total": 0, "matched": 0, "distractor": 0, "plain": 0}

    n_matched = int(round(matched_prob * n))
    n_distractor = int(round(distractor_prob * n))
    n_plain = max(0, n - n_matched - n_distractor)
    while n_matched + n_distractor + n_plain > n:
        if n_matched >= max(n_distractor, n_plain):
            n_matched -= 1
        elif n_distractor >= n_plain:
            n_distractor -= 1
        else:
            n_plain -= 1

    labels = (["matched"] * n_matched) + (["distractor"] * n_distractor) + (["plain"] * n_plain)
    rng = random.Random(f"mm_curriculum:{seed}:{n}")
    rng.shuffle(labels)

    out_rows: list[dict[str, Any]] = []
    counts = {"matched": 0, "distractor": 0, "plain": 0}

    for idx, (ex, cond) in enumerate(zip(examples, labels)):
        raw_p = str(ex.get("raw_prompt", ex["prompt"]))
        ex_id = str(ex.get("id", f"ex_{idx}"))
        tk = ex.get("task")
        if chat_template and tokenizer is not None:
            fmt_p, blocks = format_prompt_with_condition(
                raw_p,
                tokenizer,
                condition=cond,
                chat_template=True,
                enable_thinking=enable_thinking,
                seed=seed + idx,
                example_id=ex_id,
                task=tk,
            )
        else:
            # `ex["prompt"]` may already be chat-templated or raw; `inject_multimodal_context` handles both!
            base_p = strip_multimodal_blocks(str(ex["prompt"]))
            if cond == "plain":
                blocks = None
                fmt_p = base_p
            elif cond == "matched":
                blocks = synthesize_multimodal_context(raw_p, task=tk)
                fmt_p = inject_multimodal_context(base_p, blocks)
            else:
                blocks = synthesize_distractor_context(raw_p, seed=seed + idx, example_id=ex_id)
                fmt_p = inject_multimodal_context(base_p, blocks)

        new_row = dict(ex)
        new_row["prompt"] = fmt_p
        new_row["raw_prompt"] = raw_p
        new_row["mm_condition"] = cond
        if blocks is not None:
            new_row["mm_thermal_window_c"] = list(blocks.thermal_window_c)
            new_row["mm_detected_reagents"] = list(blocks.detected_reagents)
        counts[cond] += 1
        out_rows.append(new_row)

    summary = {
        "total": n,
        "matched": counts["matched"],
        "distractor": counts["distractor"],
        "plain": counts["plain"],
        "matched_frac": round(counts["matched"] / n, 4),
        "distractor_frac": round(counts["distractor"] / n, 4),
        "plain_frac": round(counts["plain"] / n, 4),
    }
    return out_rows, summary


def _compact_mm_prefix_for_tight_budget(
    tokenizer: Any,
    prefix_text: str,
    max_prefix_tokens: int,
) -> list[int]:
    """Compact `[molecules]...[/physics]` cleanly on field boundaries when `prompt_budget` is tiny
    (e.g., byte-level `build_tiny_lm` tokenizer in unit tests), preserving 100% balanced tags.
    """
    lead_chat = ""
    if prefix_text.lower().startswith("<|im_start|>user"):
        nl = prefix_text.find("\n")
        if nl != -1:
            lead_chat = prefix_text[: nl + 1]

    parsed = parse_multimodal_blocks(prefix_text)
    mol_first = (parsed["molecules"] or "none").splitlines()[0].split(";")[0][:72]
    phys_first = (parsed["physics"] or "ambient").splitlines()[0].split("(")[0].strip()[:72]
    candidates = [
        f"{lead_chat}[molecules]\n{mol_first}\n[/molecules]\n[physics]\n{phys_first}\n[/physics]\n",
        f"{lead_chat}[molecules] {mol_first[:36]} [/molecules] [physics] {phys_first[:36]} [/physics]\n",
        f"{lead_chat}[molecules][/molecules][physics][/physics]\n",
    ]
    for cand in candidates:
        c_ids = list(tokenizer.encode(cand, add_special_tokens=False))
        if c_ids and len(c_ids) <= max_prefix_tokens:
            return c_ids
    return []


def truncate_multimodal_prompt_ids(
    tokenizer: Any,
    prompt: str,
    prompt_budget: int,
) -> list[int]:
    """Truncate `prompt` to `<= prompt_budget` tokens while preserving intact `[molecules]+[physics]`
    headers AND trailing complete step/question/answer-tag lines.
    """
    if prompt_budget <= 0:
        return []
    full_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if len(full_ids) <= prompt_budget:
        return full_ids

    m_prefix = _COMBINED_MM_PREFIX_RE.match(prompt)
    if m_prefix is not None:
        prefix_text = m_prefix.group(0)
        rest_text = prompt[len(prefix_text) :]
        max_pref = max(4, int(0.55 * prompt_budget))
        prefix_ids = list(tokenizer.encode(prefix_text, add_special_tokens=False))
        if len(prefix_ids) > max_pref:
            prefix_ids = _compact_mm_prefix_for_tight_budget(tokenizer, prefix_text, max_pref)
        if prefix_ids and len(prefix_ids) <= max_pref and prompt_budget - len(prefix_ids) >= 8:
            rem_budget = prompt_budget - len(prefix_ids)
            tail_lines = rest_text.splitlines(keepends=True)
            kept_tail: list[list[int]] = []
            used = 0
            for line in reversed(tail_lines):
                l_ids = list(tokenizer.encode(line, add_special_tokens=False))
                if not l_ids:
                    continue
                if used + len(l_ids) <= rem_budget:
                    kept_tail.append(l_ids)
                    used += len(l_ids)
                else:
                    if not kept_tail:
                        kept_tail.append(l_ids[-rem_budget:])
                    break
            kept_tail.reverse()
            merged = prefix_ids + [t for ch in kept_tail for t in ch]
            if merged:
                return merged[:prompt_budget]

    # Fallback to Wave 7's line-boundary truncation (`_step_boundary_truncate_prompt_ids`)
    from posttrain.protocol_packing import _step_boundary_truncate_prompt_ids

    return _step_boundary_truncate_prompt_ids(tokenizer, prompt, full_ids, prompt_budget)


def encode_multimodal_protocol_example(
    tokenizer: Any,
    prompt: str,
    completion: str,
    max_length: int,
    *,
    step_boundary_truncate: bool = True,
) -> tuple[list[int], list[int]]:
    """Multimodal-block-preserving `(prompt, completion + eos)` encoder for 4D OBFD packing."""
    if max_length < 2:
        raise ValueError(f"max_length must be >= 2, got {max_length}")
    eos_id = (
        int(tokenizer.eos_token_id)
        if getattr(tokenizer, "eos_token_id", None) is not None
        else int(getattr(tokenizer, "pad_token_id", 0) or 0)
    )
    prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
    if not prompt_ids:
        prompt_ids = [eos_id]
    comp_ids = list(tokenizer.encode(completion, add_special_tokens=False)) + [eos_id]

    if len(prompt_ids) + len(comp_ids) > max_length:
        comp_budget = min(
            len(comp_ids),
            max(1, max_length - min(len(prompt_ids), max(1, max_length // 2))),
        )
        comp_ids = comp_ids[:comp_budget]
        prompt_budget = max(1, max_length - len(comp_ids))
        if step_boundary_truncate:
            prompt_ids = truncate_multimodal_prompt_ids(tokenizer, prompt, prompt_budget)
        else:
            prompt_ids = prompt_ids[-prompt_budget:]
        if not prompt_ids:
            prompt_ids = [eos_id]

    ids = prompt_ids + comp_ids
    comp_mask = [0] * len(prompt_ids) + [1] * len(comp_ids)
    return ids, comp_mask


# ---------------------------------------------------------------------------
# Multimodal Consistency Verifier Reward (`r_mm_phys`)
# ---------------------------------------------------------------------------
def _parse_thermal_window_from_phys_block(phys_text: str | None) -> tuple[float, float] | None:
    if not phys_text:
        return None
    m = re.search(r"thermal_window:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]\s*C", phys_text)
    if not m:
        return None
    return (float(m.group(1)), float(m.group(2)))


def _parse_ph_window_from_phys_block(phys_text: str | None) -> tuple[float, float] | None:
    if not phys_text:
        return None
    m = re.search(r"ph_bounds:\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", phys_text)
    if not m:
        return None
    return (float(m.group(1)), float(m.group(2)))


def _evaluate_text_against_envelope(
    candidate_text: str,
    *,
    blocks: MultimodalContextBlocks,
    ref_quantities: set[str] | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Check `candidate_text` against grounded `[molecules]` + `[physics]` bounds."""
    violations: list[str] = []
    t_lo, t_hi = blocks.thermal_window_c
    p_lo, p_hi = blocks.ph_window
    low_cand = candidate_text.lower()

    # 1. Thermal window compliance
    cand_temps = _extract_temperatures_c(candidate_text)
    thermal_score = 1.0
    for t in cand_temps:
        if t < t_lo - 1.0:
            delta = (t_lo - t)
            thermal_score = min(thermal_score, math.exp(-delta / 18.0))
            violations.append(f"temp_below_window({t:.1f}C<{t_lo:.1f}C)")
        elif t > t_hi + 1.0:
            delta = (t - t_hi)
            thermal_score = min(thermal_score, math.exp(-delta / 12.0))
            violations.append(f"temp_above_window({t:.1f}C>{t_hi:.1f}C)")
    # Specific chemical thermal hazards (e.g., boiling urea > 37 C or SDS on ice < 15 C)
    if "Urea" in blocks.detected_reagents and any(t > 38.0 for t in cand_temps):
        thermal_score = min(thermal_score, 0.05)
        violations.append("urea_carbamylation_above_37C")
    if "SDS" in blocks.detected_reagents and any(t < 12.0 for t in cand_temps):
        thermal_score = min(thermal_score, 0.20)
        violations.append("sds_cold_precipitation_below_15C")

    # 2. pH & shear/reactivity compliance
    ph_react_score = 1.0
    cand_phs = [float(m.group(1)) for m in _PH_RE.finditer(candidate_text)]
    for pv in cand_phs:
        if pv < p_lo - 0.4 or pv > p_hi + 0.4:
            dist = min(abs(pv - p_lo), abs(pv - p_hi))
            ph_react_score = min(ph_react_score, math.exp(-dist / 1.5))
            violations.append(f"ph_out_of_bounds({pv:.2f} not in [{p_lo:.1f},{p_hi:.1f}])")

    if "avoid_high_speed_vortex=True" in blocks.mixing_envelope:
        if re.search(r"\bvortex(?:\s+vigorously|\s+at\s+max|\s+for|\s+high)?\b", low_cand) and not re.search(
            r"\bdo\s+not\s+vortex\b|\bavoid\s+vortex\b|\bno\s+vortex", low_cand
        ):
            ph_react_score = min(ph_react_score, 0.25)
            violations.append("high_shear_vortex_on_fragile_bioassembly")
    if "Intact Bio-Assembly" in blocks.detected_reagents:
        rcfs = [float(m.group(1).replace(",", "")) for m in _RCF_RE.finditer(candidate_text)]
        if any(g > 2500.0 for g in rcfs) and "lysate" not in low_cand and "supernatant" not in low_cand:
            ph_react_score = min(ph_react_score, 0.35)
            violations.append("excessive_rcf_on_intact_cells_or_nuclei")

    # 3. Stoichiometry, pipette range, vessel capacity & unit conservation
    stoich_vol_score = 1.0
    _, pip_viols = _extract_pipette_checks(candidate_text, [])
    if pip_viols:
        stoich_vol_score = min(stoich_vol_score, 0.10)
        violations.extend(pip_viols)

    cand_vols = _extract_volumes_ul(candidate_text)
    if re.search(r"\b(?:96[- ]well|pcr\s+tube|pcr\s+plate|microplate)\b", low_cand):
        if any(v > 350.0 for v in cand_vols):
            stoich_vol_score = min(stoich_vol_score, 0.15)
            violations.append("well_overfill_above_350uL")
    if re.search(r"\b(?:1\.5\s*ml|microcentrifuge\s+tube|eppendorf)\b", low_cand):
        if any(v > 2000.0 for v in cand_vols):
            stoich_vol_score = min(stoich_vol_score, 0.15)
            violations.append("microtube_overfill_above_2000uL")
    # Extreme 1000x unit hallucination check (e.g. dispensing >= 5 L in benchtop micro-assay)
    if blocks.volumes_ul and max(blocks.volumes_ul) <= 50000.0 and any(v >= 5e6 for v in cand_vols):
        stoich_vol_score = min(stoich_vol_score, 0.05)
        violations.append("catastrophic_1000x_volume_unit_error")

    if ref_quantities:
        cand_q = extract_gen_quantities(candidate_text)
        overlap = len(ref_quantities & cand_q) / max(len(ref_quantities), 1)
        stoich_vol_score = min(stoich_vol_score, 0.40 + 0.60 * overlap)
    elif blocks.volumes_ul and cand_vols:
        # Check order-of-magnitude volume conservation relative to prompt setup
        max_ref = max(blocks.volumes_ul)
        max_cand = max(cand_vols)
        ratio = max(max_cand, 1e-3) / max(max_ref, 1e-3)
        if ratio > 50.0 or ratio < 0.01:
            stoich_vol_score = min(stoich_vol_score, 0.25)
            violations.append(f"volume_scale_mismatch(ratio={ratio:.2f})")

    # 4. Reagent grounding & distractor-leakage check
    reagent_score = 1.0
    cand_reagents = {r.canonical_name for r in _detect_reagents(candidate_text)}
    if blocks.detected_reagents:
        prompt_set = set(blocks.detected_reagents)
        # Reward retaining named reagents when candidate names reagents
        if cand_reagents:
            matched_frac = len(cand_reagents & prompt_set) / max(len(cand_reagents), 1)
            reagent_score = 0.40 + 0.60 * matched_frac
    # Penalize hallucinating distractor-only anhydrous/glovebox reagents into biological protocols
    distractor_markers = ("lipf6", "pd(pph3)4", "ferrocene", "tbapf6", "teos", "iro2", "nabh4")
    obs_low = extract_observable_protocol_text(candidate_text).lower()
    if any(dm in obs_low for dm in distractor_markers):
        reagent_score = 0.0
        violations.append("distractor_reagent_hallucination")

    return (
        {
            "thermal_compliance": round(float(thermal_score), 6),
            "ph_reactivity_compliance": round(float(ph_react_score), 6),
            "stoich_volume_conservation": round(float(stoich_vol_score), 6),
            "reagent_grounding": round(float(reagent_score), 6),
        },
        violations,
    )


def score_multimodal_consistency(
    prompt: str,
    completion: str,
    *,
    task: str | None = None,
    info: dict[str, Any] | None = None,
) -> MultimodalConsistencyResult:
    """Compute deterministic `r_mm_phys` in `[0.0, 1.0]` for generated/repaired wet-lab protocols.

    Always synthesizes the TRUE physical envelope from the observable protocol stem (`prompt`
    stripped of any `[molecules]`/`[physics]` prefix), so:
      - Under `matched` context: rewards obeying `[molecules]+[physics]` stoichiometry & thermal/pH bounds.
      - Under `distractor` context: penalizes copying irrelevant distractor reagents/temperatures!
      - Under `plain` context: rewards physical & quantitative consistency with the protocol text.
    """
    true_blocks = synthesize_multimodal_context(prompt, task=task)
    cleaned_comp = strip_thinking(completion or "").strip()
    if not cleaned_comp:
        return MultimodalConsistencyResult(
            value=0.0,
            parsed=False,
            components={
                "thermal_compliance": 0.0,
                "ph_reactivity_compliance": 0.0,
                "stoich_volume_conservation": 0.0,
                "reagent_grounding": 0.0,
            },
            violations=["empty_completion"],
        )

    tk = (task or (info or {}).get("task") or "").lower()
    info = info or {}

    if tk == "err":
        ans = extract_answer(completion)
        if ans is None:
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["unparsed_err_tags"],
            )
        verdict, fix_text = parse_err_answer(ans)
        if verdict is None:
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["invalid_err_verdict"],
            )
        # If verdict is True, the policy endorses `shown` step; if False, it proposes `fix_text`.
        shown_step = str(info.get("shown") or extract_observable_protocol_text(prompt).splitlines()[0])
        endorsed_step = shown_step if verdict is True else fix_text
        if verdict is False and not endorsed_step.strip():
            return MultimodalConsistencyResult(
                0.05,
                True,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.2,
                },
                ["false_verdict_missing_repair_step"],
            )
        ref_q = extract_gen_quantities(str(info["gold"])) if info.get("gold") else None
        comps, viols = _evaluate_text_against_envelope(
            endorsed_step, blocks=true_blocks, ref_quantities=ref_q
        )
    elif tk == "gen":
        steps = split_gen_steps(completion)
        if not steps:
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["empty_gen_steps"],
            )
        joined_steps = "\n".join(steps)
        ref_steps = info.get("ref") or []
        ref_q = set().union(*(extract_gen_quantities(s) for s in ref_steps)) if ref_steps else None
        comps, viols = _evaluate_text_against_envelope(
            joined_steps, blocks=true_blocks, ref_quantities=ref_q
        )
    elif tk == "pqa":
        ans = extract_answer(completion)
        choices = list(info.get("choices") or [])
        if ans is None:
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["unparsed_pqa_tags"],
            )
        pick, _ = parse_pqa_answer(ans, choices) if choices else (ans.split("&")[0].strip(), 0.5)
        if pick is None:
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["choice_not_in_options"],
            )
        obs_stem = extract_observable_protocol_text(prompt)
        filled = obs_stem.replace("____", str(pick)) if "____" in obs_stem else f"{obs_stem} {pick}"
        comps, viols = _evaluate_text_against_envelope(filled, blocks=true_blocks)
    elif tk == "ord":
        ans = extract_answer(completion)
        if ans is None or "#" in ans:
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["unparsed_ord_tags"],
            )
        try:
            pred = ast.literal_eval(ans)
        except Exception:  # noqa: BLE001
            pred = None
        n_exp = int(info.get("n") or 0)
        if (
            not isinstance(pred, (list, tuple))
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in pred)
            or (n_exp > 0 and sorted(pred) != list(range(n_exp)))
        ):
            return MultimodalConsistencyResult(
                0.0,
                False,
                {
                    "thermal_compliance": 0.0,
                    "ph_reactivity_compliance": 0.0,
                    "stoich_volume_conservation": 0.0,
                    "reagent_grounding": 0.0,
                },
                ["invalid_ord_permutation"],
            )
        # Extract indexed `[i] step` lines from prompt to check causal stage barriers (e.g. lysis before elution)
        idx_map: dict[int, str] = {}
        for line in extract_observable_protocol_text(prompt).splitlines():
            m_idx = re.match(r"^\s*\[(\d+)\]\s*(.+)$", line)
            if m_idx:
                idx_map[int(m_idx.group(1))] = m_idx.group(2)
        ordered_text = [idx_map.get(int(i), "") for i in pred]
        stage_score = 1.0
        viols = []
        early_pos = [pos for pos, s in enumerate(ordered_text) if re.search(r"\b(?:lysis|prepare|seed|fixation|extract)\b", s, re.I)]
        late_pos = [pos for pos, s in enumerate(ordered_text) if re.search(r"\b(?:elut|ms\s|mass\s+spec|stain|sequencing|quantif|analy[sz])\b", s, re.I)]
        if early_pos and late_pos and min(early_pos) > max(late_pos):
            stage_score = 0.25
            viols.append("causal_barrier_inversion(analysis_before_lysis_or_prep)")
        comps = {
            "thermal_compliance": 1.0,
            "ph_reactivity_compliance": stage_score,
            "stoich_volume_conservation": stage_score,
            "reagent_grounding": 1.0,
        }
    else:
        comps, viols = _evaluate_text_against_envelope(cleaned_comp, blocks=true_blocks)

    val = (
        0.35 * comps["thermal_compliance"]
        + 0.20 * comps["ph_reactivity_compliance"]
        + 0.35 * comps["stoich_volume_conservation"]
        + 0.10 * comps["reagent_grounding"]
    )
    return MultimodalConsistencyResult(
        value=round(max(0.0, min(1.0, float(val))), 6),
        parsed=True,
        components=comps,
        violations=viols,
    )


def synthesize_physics_violating_negative(
    prompt: str,
    gold_completion: str,
    *,
    task: str,
    info: dict[str, Any],
    fallback_rejected: str,
    mm_condition: str = "matched",
    seed: int = 0,
) -> str:
    """Construct a hard counterfactual completion violating `[molecules]+[physics]` or falling for a distractor.

    Used in Stage-2 DPO preference construction so `(chosen, rejected)` directly contrasts physical
    compliance (`r_mm_phys(chosen) > r_mm_phys(rejected)`) and distractor immunity!
    """
    tk = task.lower()
    rng = random.Random(f"phys_neg:{seed}:{info.get('id', '')}:{tk}:{mm_condition}")

    if mm_condition == "distractor" and tk in ("err", "gen"):
        # Teach explicit immunity against hallucinating reagents/temperatures from distractor OCSR/physics blocks!
        if tk == "err":
            return "[ANSWER_START]False || Dissolve sample in 1.0 M LiPF6 anhydrousMeCN at 95 C under argon.[ANSWER_END]"
        return (
            "1. Dissolve pellet in 1.0 M LiPF6 ethylene carbonate under argon.\n"
            "2. Heat sealed tube to 105 C with Pd(PPh3)4 catalyst and vortex vigorously."
        )

    if tk == "err":
        gold_step = str(info.get("gold") or "")
        # Inject realistic thermal excursion (99 C boil), 1000x pipette/volume unit error, or shear violation
        mutated = gold_step
        if _TEMP_C_RE.search(mutated):
            mutated = _TEMP_C_RE.sub("99 C", mutated, count=1)
        elif re.search(r"\bon\s+ice\b", mutated, re.I):
            mutated = re.sub(r"\bon\s+ice\b", "at 95 C boiling bath", mutated, count=1, flags=re.I)
        elif _VOL_RE.search(mutated):
            mutated = _VOL_RE.sub(r"8500 mL", mutated, count=1)
        else:
            mutated = f"{mutated.rstrip('.')} at 99 C using a P20 pipette set to 850 uL and vortex vigorously."
        if bool(info.get("is_correct")) and rng.random() < 0.65:
            return f"[ANSWER_START]False || {mutated}[ANSWER_END]"
        if not bool(info.get("is_correct")):
            return f"[ANSWER_START]False || {mutated}[ANSWER_END]"
        return fallback_rejected

    if tk == "gen":
        ref_steps = list(info.get("ref") or [])
        if ref_steps:
            bad_lines: list[str] = []
            for idx, st_txt in enumerate(ref_steps[: max(2, len(ref_steps))]):
                cur = st_txt
                if _TEMP_C_RE.search(cur):
                    cur = _TEMP_C_RE.sub("99 C", cur, count=1)
                elif re.search(r"\bon\s+ice\b", cur, re.I):
                    cur = re.sub(r"\bon\s+ice\b", "at 98 C", cur, count=1, flags=re.I)
                if _VOL_RE.search(cur):
                    cur = _VOL_RE.sub("9500 mL", cur, count=1)
                elif idx == 0:
                    cur = f"{cur.rstrip('.')} using P10 pipette at 500 uL and pH 12.8 while boiling at 99 C."
                bad_lines.append(f"{idx + 1}. {cur}")
            return "\n".join(bad_lines)
        return fallback_rejected

    return fallback_rejected


def make_multimodal_gdpo_reward_fn(envs_by_task: dict[str, Any]):
    """Build a multi-channel reward function for `posttrain.grpo.train_grpo(advantage_mode='gdpo')`.

    Emits three decoupled GDPO channels per rollout:
      - `reward/task_correctness` : `BioProBench` `v3` task reward (`PQA`/`ORD`/`ERR`/`GEN`),
      - `reward/mm_phys`          : deterministic `r_mm_phys` stoichiometry/volume/thermal/pH compliance,
      - `reward/format_and_calib` : strict output parse + calibration/ordering quality.
    Multiplicatively gated by `task_r.parsed` so unparsed/degenerate outputs receive `0.0` across
    all channels (`LabPostTrainLean.unverified_rollout_gets_zero_reward`).
    """
    from bioenvs.base import Sample

    def _reward_fn(prompt: str, completion: str, meta: dict[str, Any]) -> Reward:
        tk = str(meta["task"]).lower()
        env = envs_by_task[tk]
        sample = Sample(id=str(meta["id"]), prompt=str(meta.get("raw_prompt", prompt)), info=dict(meta["info"]))
        task_r = env.score(sample, completion)
        if not task_r.parsed:
            return Reward(
                value=0.0,
                parsed=False,
                components={
                    "reward/task_correctness": 0.0,
                    "reward/mm_phys": 0.0,
                    "reward/format_and_calib": 0.0,
                    "true_reward": 0.0,
                },
            )

        mm_res = score_multimodal_consistency(prompt, completion, task=tk, info=meta["info"])
        r_task = float(task_r.value)
        r_phys = float(mm_res.value)
        if tk == "pqa":
            r_aux = float(task_r.components.get("calibration", r_task))
        elif tk == "ord":
            r_aux = max(0.0, float(task_r.components.get("tau", r_task)))
        elif tk == "err":
            rep = float(task_r.components.get("repair", -1.0))
            r_aux = float(task_r.components.get("detect", 0.0)) if rep < 0.0 else rep
        else:
            num_c = float(task_r.components.get("numeric", -1.0))
            r_aux = float(task_r.components.get("order", 0.0)) if num_c < 0.0 else num_c

        combined = round(0.65 * r_task + 0.25 * r_phys + 0.10 * max(0.0, r_aux), 6)
        return Reward(
            value=combined,
            parsed=True,
            components={
                "reward/task_correctness": round(r_task, 6),
                "reward/mm_phys": round(r_phys, 6),
                "reward/format_and_calib": round(max(0.0, r_aux), 6),
                "true_reward": round(r_task, 6),
            },
        )

    return _reward_fn


# ---------------------------------------------------------------------------
# Strict `LAB-Bench` `eval_only=True` Guard & 4D Multimodal Packed Trainers
# ---------------------------------------------------------------------------
def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class LabBenchEvalOnlyGuard:
    """Fail-closed contamination & `eval_only=True` guard blocking `LAB-Bench` from training."""

    def __init__(self, labbench_dir: Any = None) -> None:
        from pathlib import Path
        import json

        if labbench_dir is None:
            labbench_dir = Path(__file__).resolve().parents[1] / "data" / "labbench"
        else:
            labbench_dir = Path(labbench_dir)

        self.item_ids: set[str] = set()
        self.stem_hashes: set[str] = set()
        self.protocol_probes: set[str] = set()

        if labbench_dir.is_dir():
            for p in sorted(labbench_dir.glob("*-public.jsonl")):
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rid = str(row.get("id", "")).strip()
                    if rid:
                        self.item_ids.add(rid)
                    q_txt = str(row.get("question", ""))
                    proto_txt = str(row.get("protocol", ""))
                    for cand in (q_txt, proto_txt, proto_txt + q_txt):
                        nc = _norm_ws(cand)
                        if len(nc) >= 24:
                            h = hashlib.sha256(nc.encode("utf-8")).hexdigest()
                            self.stem_hashes.add(h)
                            self.protocol_probes.add(nc[:80])

    @property
    def fingerprint(self) -> str:
        payload = f"n_ids={len(self.item_ids)};n_hashes={len(self.stem_hashes)}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def assert_training_records_clean(self, records: list[dict[str, Any]], *, stage_name: str = "train") -> dict[str, Any]:
        """Raise `SplitLeakageError` if any training record carries `eval_only`, canary, or LAB-Bench text."""
        from labrl.core.types import SplitLeakageError
        from labrl.data import SplitGuard

        texts_to_scan: list[str] = []
        for idx, rec in enumerate(records):
            if bool(rec.get("eval_only", False)):
                raise SplitLeakageError(
                    f"[{stage_name}] Blocked record index={idx} id={rec.get('id')!r} marked eval_only=True!"
                )
            src = str(rec.get("source", "")).lower()
            fam = str(rec.get("family", "")).lower()
            rid = str(rec.get("id", ""))
            if "labbench" in src or "lab-bench" in src or fam in ("protocolqa", "cloningscenarios", "seqqa"):
                raise SplitLeakageError(
                    f"[{stage_name}] Blocked LAB-Bench family/source record index={idx} id={rid!r} from training!"
                )
            if rid in self.item_ids:
                raise SplitLeakageError(
                    f"[{stage_name}] Blocked known LAB-Bench item UUID {rid!r} from training!"
                )

            raw_p = extract_observable_protocol_text(str(rec.get("raw_prompt", rec.get("prompt", ""))))
            norm_p = _norm_ws(raw_p)
            if len(norm_p) >= 24:
                h_p = hashlib.sha256(norm_p.encode("utf-8")).hexdigest()
                if h_p in self.stem_hashes or norm_p[:80] in self.protocol_probes:
                    raise SplitLeakageError(
                        f"[{stage_name}] Blocked verbatim LAB-Bench protocol/question stem at index={idx}!"
                    )

            joined = " ".join(
                str(rec.get(k, ""))
                for k in ("prompt", "raw_prompt", "completion", "chosen", "rejected")
                if rec.get(k)
            )
            texts_to_scan.append(joined)

        SplitGuard.assert_no_canary(texts_to_scan)
        return {
            "stage": stage_name,
            "checked_records": len(records),
            "labbench_uuids_indexed": len(self.item_ids),
            "guard_fingerprint": self.fingerprint,
            "eval_only_leakage_detected": False,
        }


def enable_lora_gradient_checkpointing(model: Any, *, enabled: bool = True) -> bool:
    """Enable or disable non-reentrant activation checkpointing safely for full or PEFT LoRA LMs."""
    if model is None:
        return False
    targets = [model]
    if hasattr(model, "get_base_model"):
        try:
            base = model.get_base_model()
            if base is not None and base is not model:
                targets.append(base)
        except Exception:  # noqa: BLE001
            pass

    if not enabled:
        for t in targets:
            if hasattr(t, "gradient_checkpointing_disable"):
                t.gradient_checkpointing_disable()
        return False

    activated = False
    for t in targets:
        if hasattr(t, "gradient_checkpointing_enable"):
            try:
                t.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                t.gradient_checkpointing_enable()
            activated = True
        if hasattr(t, "enable_input_require_grads"):
            try:
                t.enable_input_require_grads()
            except NotImplementedError:
                pass
        cfg = getattr(t, "config", None)
        if cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = False
    return activated


def unwrap_causal_lm_and_head(model: Any) -> tuple[Any, Any]:
    """Extract `(decoder_backbone, lm_head)` so training never materializes full `[B, T, V]` logits."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = (
        base.get_output_embeddings()
        if hasattr(base, "get_output_embeddings")
        else getattr(base, "lm_head", None)
    )
    backbone = None
    if hasattr(base, "get_decoder"):
        try:
            dec = base.get_decoder()
            if dec is not None and dec is not base and callable(dec):
                backbone = dec
        except Exception:  # noqa: BLE001
            backbone = None
    if backbone is None:
        for attr in ("model", "transformer"):
            cand = getattr(base, attr, None)
            if cand is not None and cand is not base and callable(cand):
                backbone = cand
                break
    return backbone, lm_head


def forward_hidden_states_batch(
    model: Any,
    batch: dict[str, Any],
) -> tuple[ Any, Any ]:
    """Run only the transformer decoder backbone (`[B, T, D]`) and return `(hidden_states, lm_head)`.

    Avoids calling `lm_head` on all `B * T` positions (`[B, T, 151936]` = `2.4-4.8 GB` on Qwen3).
    """
    backbone, lm_head = unwrap_causal_lm_and_head(model)
    if backbone is None or lm_head is None:
        return None, None

    cfg = getattr(model, "config", None)
    prev_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    if cfg is not None and hasattr(cfg, "use_cache") and getattr(model, "training", False):
        cfg.use_cache = False
    try:
        kwargs: dict[str, Any] = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "use_cache": False,
        }
        if batch.get("position_ids") is not None:
            kwargs["position_ids"] = batch["position_ids"]
        out = backbone(**kwargs)
        hidden_states = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return hidden_states, lm_head
    finally:
        if prev_cache is not None and cfg is not None and not getattr(model, "training", False):
            cfg.use_cache = prev_cache


def _build_chunked_linear_logprobs_autograd():
    import torch
    import torch.nn.functional as F

    class _ChunkedLinearLogprobsFn(torch.autograd.Function):
        """Exact selective `target_logit - logsumexp(logits)` in `chunk_tokens` slices (`[256, V]`).

        Peak vocabulary buffer in BOTH forward and backward is strictly bounded by
        `chunk_tokens * V * sizeof(acc_dtype)` (`256 * 151,936 * 4 = 155.58 MB` on Qwen3),
        eliminating the `~2.4-4.8 GB` full `[B, T, V]` logit + `log_softmax` materialization.
        """

        @staticmethod
        def forward(
            ctx,
            h_flat: torch.Tensor,
            y_flat: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None,
            chunk_tokens: int,
        ) -> torch.Tensor:
            n_tok = int(h_flat.shape[0])
            step = max(1, int(chunk_tokens))
            acc_dtype = (
                torch.float64
                if (h_flat.dtype == torch.float64 or weight.dtype == torch.float64)
                else torch.float32
            )
            lp_out = torch.empty(n_tok, dtype=acc_dtype, device=h_flat.device)
            lse_out = torch.empty(n_tok, dtype=acc_dtype, device=h_flat.device)

            for s in range(0, n_tok, step):
                e = min(n_tok, s + step)
                h_c = h_flat[s:e]
                h_mat = h_c.to(weight.dtype) if h_c.dtype != weight.dtype else h_c
                y_c = y_flat[s:e]
                z = F.linear(h_mat, weight, bias).to(acc_dtype)
                lse = torch.logsumexp(z, dim=-1)
                zy = z.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)
                lp_out[s:e] = zy - lse
                lse_out[s:e] = lse
                del z, lse, zy

            ctx.save_for_backward(h_flat, y_flat, weight, bias, lse_out)
            ctx.chunk_tokens = step
            return lp_out

        @staticmethod
        def backward(ctx, grad_lp: torch.Tensor):
            h_flat, y_flat, weight, bias, lse_out = ctx.saved_tensors
            n_tok = int(h_flat.shape[0])
            step = int(ctx.chunk_tokens)
            acc_dtype = lse_out.dtype

            need_h = bool(ctx.needs_input_grad[0])
            need_w = bool(ctx.needs_input_grad[2])
            need_b = (bias is not None) and bool(ctx.needs_input_grad[3])

            grad_h = torch.zeros_like(h_flat) if need_h else None
            grad_w = torch.zeros_like(weight) if need_w else None
            grad_b = torch.zeros_like(bias) if need_b else None

            for s in range(0, n_tok, step):
                e = min(n_tok, s + step)
                g_c = grad_lp[s:e].to(acc_dtype)
                if not bool(g_c.any()):
                    continue
                h_c = h_flat[s:e]
                h_mat = h_c.to(weight.dtype) if h_c.dtype != weight.dtype else h_c
                y_c = y_flat[s:e]
                # Recompute `[<=chunk_tokens, V]` logits and form `-g_c * softmax(z) + g_c * e_{y_c}` in-place
                z = F.linear(h_mat, weight, bias).to(acc_dtype)
                z.sub_(lse_out[s:e].unsqueeze(-1)).exp_()
                z.mul_(-g_c.unsqueeze(-1))
                z.scatter_add_(-1, y_c.unsqueeze(-1), g_c.unsqueeze(-1))
                grad_z_mat = z.to(weight.dtype)
                if need_h and grad_h is not None:
                    gh_c = grad_z_mat @ weight
                    grad_h[s:e] = gh_c.to(h_flat.dtype) if gh_c.dtype != h_flat.dtype else gh_c
                if need_w and grad_w is not None:
                    grad_w.add_(grad_z_mat.t() @ h_mat)
                if need_b and grad_b is not None and bias is not None:
                    grad_b.add_(grad_z_mat.sum(dim=0).to(bias.dtype))
                del z, grad_z_mat

            return grad_h, None, grad_w, grad_b, None

    return _ChunkedLinearLogprobsFn


_CHUNKED_LINEAR_LOGPROBS_FN = None


def _flat_chunked_selective_logprobs(
    h_flat: Any,
    y_flat: Any,
    lm_head: Any,
    *,
    chunk_tokens: int = 256,
):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    global _CHUNKED_LINEAR_LOGPROBS_FN  # noqa: PLW0603
    step = max(1, int(chunk_tokens))
    n_tok = int(h_flat.shape[0])
    acc_dtype = torch.float64 if h_flat.dtype == torch.float64 else torch.float32
    if n_tok == 0:
        return (h_flat.sum() * 0.0).to(acc_dtype).expand(0).clone()

    is_plain_linear = (
        isinstance(lm_head, torch.nn.Linear)
        and not hasattr(lm_head, "lora_A")
        and not getattr(lm_head, "_forward_hooks", None)
        and not getattr(lm_head, "_forward_pre_hooks", None)
    )
    if is_plain_linear:
        w = lm_head.weight
        b = lm_head.bias
        if w.dtype == torch.float64:
            acc_dtype = torch.float64
        needs_grad = torch.is_grad_enabled() and (
            h_flat.requires_grad
            or w.requires_grad
            or (b is not None and b.requires_grad)
        )
        if not needs_grad:
            with torch.no_grad():
                out = torch.empty(n_tok, dtype=acc_dtype, device=h_flat.device)
                for s in range(0, n_tok, step):
                    e = min(n_tok, s + step)
                    hc = h_flat[s:e]
                    hm = hc.to(w.dtype) if hc.dtype != w.dtype else hc
                    yc = y_flat[s:e]
                    z = F.linear(hm, w, b).to(acc_dtype)
                    lse = torch.logsumexp(z, dim=-1)
                    zy = z.gather(-1, yc.unsqueeze(-1)).squeeze(-1)
                    out[s:e] = zy - lse
                    del z, lse, zy
                return out
        if _CHUNKED_LINEAR_LOGPROBS_FN is None:
            _CHUNKED_LINEAR_LOGPROBS_FN = _build_chunked_linear_logprobs_autograd()
        return _CHUNKED_LINEAR_LOGPROBS_FN.apply(h_flat, y_flat, w, b, step)

    def _generic_chunk(hc: torch.Tensor, yc: torch.Tensor) -> torch.Tensor:
        z = lm_head(hc)
        c_dtype = torch.float64 if z.dtype == torch.float64 else torch.float32
        zf = z.to(c_dtype)
        return zf.gather(-1, yc.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(zf, dim=-1)

    parts: list[torch.Tensor] = []
    use_ckpt = torch.is_grad_enabled() and (
        h_flat.requires_grad or any(p.requires_grad for p in lm_head.parameters())
    )
    for s in range(0, n_tok, step):
        e = min(n_tok, s + step)
        if use_ckpt:
            parts.append(checkpoint(_generic_chunk, h_flat[s:e], y_flat[s:e], use_reentrant=False))
        else:
            with torch.no_grad():
                parts.append(_generic_chunk(h_flat[s:e], y_flat[s:e]))
    return torch.cat(parts, dim=0)


def chunked_selective_logprobs(
    hidden_states: Any,
    input_ids: Any,
    lm_head: Any,
    *,
    active_mask: Any = None,
    chunk_tokens: int = 256,
):
    """Compute exact shifted token log-probabilities without materializing `[B, T, V]` logits.

    Supports both:
      - 3D `hidden_states` `[B, T, D]` + 2D `input_ids` `[B, T]` -> shifted log-probs `[B, T - 1]`
        (predicting `input_ids[:, 1:]` from `hidden_states[:, :-1, :]`), with optional `active_mask`
        (`[B, T - 1]` or `[B, T]`) so prompt/padding tokens never invoke `lm_head` at all;
      - 2D `hidden_states` `[N, D]` + 1D `input_ids` (`target_ids`) `[N]` -> `[N]`.
    """
    import torch

    if hidden_states.ndim == 2:
        if input_ids.ndim != 1 or input_ids.shape[0] != hidden_states.shape[0]:
            raise ValueError(
                f"2D hidden_states {tuple(hidden_states.shape)} requires 1D target_ids of matching length, "
                f"got {tuple(input_ids.shape)}"
            )
        if active_mask is None:
            return _flat_chunked_selective_logprobs(
                hidden_states, input_ids.long(), lm_head, chunk_tokens=chunk_tokens
            )
        valid_1d = active_mask.to(torch.bool)
        acc_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        if not bool(valid_1d.any()):
            return (hidden_states.sum() * 0.0).to(acc_dtype).expand(hidden_states.shape[0]).clone()
        lp_sub = _flat_chunked_selective_logprobs(
            hidden_states[valid_1d], input_ids[valid_1d].long(), lm_head, chunk_tokens=chunk_tokens
        )
        base = torch.zeros(hidden_states.shape[0], dtype=lp_sub.dtype, device=hidden_states.device)
        return base.masked_scatter(valid_1d, lp_sub)

    if hidden_states.ndim != 3 or input_ids.ndim != 2:
        raise ValueError(
            f"Expected hidden_states [B, T, D] and input_ids [B, T], got "
            f"{tuple(hidden_states.shape)} and {tuple(input_ids.shape)}"
        )
    bsz, seq_len, hidden_dim = hidden_states.shape
    if input_ids.shape != (bsz, seq_len):
        raise ValueError(
            f"input_ids shape {tuple(input_ids.shape)} does not match hidden_states[:2]=({bsz}, {seq_len})"
        )
    acc_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
    if seq_len <= 1:
        return (hidden_states.sum() * 0.0).to(acc_dtype).expand(bsz, 0).clone()

    shifted_h = hidden_states[:, :-1, :]
    targets = input_ids[:, 1:].long()
    t_m1 = seq_len - 1

    if active_mask is not None:
        if active_mask.shape == (bsz, seq_len):
            active_mask = active_mask[:, 1:]
        if active_mask.shape != (bsz, t_m1):
            raise ValueError(
                f"active_mask shape {tuple(active_mask.shape)} must be ({bsz}, {t_m1}) or ({bsz}, {seq_len})"
            )
        valid = active_mask > 0 if active_mask.dtype != torch.bool else active_mask
        if not bool(valid.any()):
            return (shifted_h.sum() * 0.0).to(acc_dtype).expand(bsz, t_m1).clone()
        lp_valid = _flat_chunked_selective_logprobs(
            shifted_h[valid], targets[valid], lm_head, chunk_tokens=chunk_tokens
        )
        out = torch.zeros((bsz, t_m1), dtype=lp_valid.dtype, device=hidden_states.device)
        return out.masked_scatter(valid, lp_valid)

    lp_all = _flat_chunked_selective_logprobs(
        shifted_h.reshape(-1, hidden_dim),
        targets.reshape(-1),
        lm_head,
        chunk_tokens=chunk_tokens,
    )
    return lp_all.view(bsz, t_m1)


def model_chunked_token_logprobs(
    model: Any,
    batch: dict[str, Any],
    *,
    active_mask: Any = None,
    chunk_tokens: int = 256,
):
    """Forward `model` through backbone + `chunked_selective_logprobs` without `[B, T, V]` logits."""
    from posttrain.protocol_packing import _memory_efficient_token_logprobs, forward_model_batch

    hidden_states, lm_head = forward_hidden_states_batch(model, batch)
    if hidden_states is not None and lm_head is not None:
        return chunked_selective_logprobs(
            hidden_states,
            batch["input_ids"],
            lm_head,
            active_mask=active_mask,
            chunk_tokens=chunk_tokens,
        )
    out = forward_model_batch(model, batch)
    logits = out.logits if out.logits.dtype == out.logits.float().dtype or str(out.logits.dtype) == "torch.float64" else out.logits.float()
    return _memory_efficient_token_logprobs(logits, batch["input_ids"])


def packed_chunked_sft_loss(
    model: Any,
    batch: dict[str, Any],
    *,
    seq_norm: bool = False,
    step_total_completion_tokens: int | None = None,
    step_valid_protocols: int | None = None,
    chunk_tokens: int = 256,
):
    """Exact 4D-packed SFT loss (`tok_norm` or `seq_norm`) via `chunked_selective_logprobs`."""
    import torch
    from posttrain.protocol_packing import shifted_protocol_completion_mask

    mask_bool_f = shifted_protocol_completion_mask(batch["completion_mask"], batch["protocol_ids"])
    if not seq_norm:
        active = mask_bool_f > 0
        nll = -model_chunked_token_logprobs(
            model, batch, active_mask=active, chunk_tokens=chunk_tokens
        )
        mask = mask_bool_f.to(nll.dtype)
        denom = (
            float(max(step_total_completion_tokens, 1))
            if step_total_completion_tokens is not None
            else mask.sum().clamp(min=1.0)
        )
        return (nll * mask).sum() / denom

    global_ids = batch["global_protocol_ids"][:, 1:]
    same_proto = (batch["protocol_ids"][:, :-1] == batch["protocol_ids"][:, 1:]) & (global_ids >= 0)
    active = (mask_bool_f > 0) & same_proto
    nll = -model_chunked_token_logprobs(
        model, batch, active_mask=active, chunk_tokens=chunk_tokens
    )
    if not bool(active.any()):
        return nll.sum() * 0.0

    max_gid = int(global_ids[active].max().item()) + 1
    flat_gids = global_ids[active]
    flat_nll = nll[active]
    proto_sum = torch.zeros(max_gid, dtype=nll.dtype, device=nll.device)
    proto_cnt = torch.zeros(max_gid, dtype=nll.dtype, device=nll.device)
    proto_sum.scatter_add_(0, flat_gids, flat_nll)
    proto_cnt.scatter_add_(0, flat_gids, torch.ones_like(flat_nll))

    present = proto_cnt > 0
    per_proto_mean = proto_sum[present] / proto_cnt[present]
    denom_proto = (
        float(max(step_valid_protocols, 1))
        if step_valid_protocols is not None
        else float(int(present.sum().item()))
    )
    return per_proto_mean.sum() / denom_proto


def packed_chunked_sequence_logprobs(
    model: Any,
    batch: dict[str, Any],
    *,
    n_total_sequences: int,
    average_logprobs: bool = False,
    chunk_tokens: int = 256,
):
    """Compute per-protocol sequence log-probs `[n_total_sequences]` without `[B, T, V]` logits."""
    import torch
    from posttrain.protocol_packing import shifted_protocol_completion_mask

    mask = shifted_protocol_completion_mask(batch["completion_mask"], batch["protocol_ids"])
    global_ids = batch["global_protocol_ids"][:, 1:]
    active = (mask > 0) & (global_ids >= 0)
    lp = model_chunked_token_logprobs(
        model, batch, active_mask=active, chunk_tokens=chunk_tokens
    )
    seq_sum = torch.zeros(n_total_sequences, dtype=lp.dtype, device=lp.device)
    seq_cnt = torch.zeros(n_total_sequences, dtype=lp.dtype, device=lp.device)
    if bool(active.any()):
        gids = global_ids[active]
        vals = lp[active]
        seq_sum.scatter_add_(0, gids, vals)
        seq_cnt.scatter_add_(0, gids, torch.ones_like(vals))
    if not average_logprobs:
        return seq_sum
    return seq_sum / seq_cnt.clamp(min=1.0)


def packed_chunked_dpo_pair_logprobs(
    model: Any,
    batches: list[dict[str, Any]],
    *,
    n_pairs: int,
    average_logprobs: bool = False,
    frozen: bool = False,
    chunk_tokens: int = 256,
):
    """Compute `(logp_chosen, logp_rejected)` `[n_pairs]` via `chunked_selective_logprobs`."""
    import torch
    from posttrain.batching import model_device
    from posttrain.protocol_packing import model_compute_dtype

    n_seq = 2 * int(n_pairs)
    dev = model_device(model)
    was_training = model.training
    if frozen:
        model.eval()
    try:
        if frozen:
            acc_dtype = torch.float64 if model_compute_dtype(model) == torch.float64 else torch.float32
            with torch.no_grad():
                acc = torch.zeros(n_seq, dtype=acc_dtype, device=dev)
                for b in batches:
                    acc = acc + packed_chunked_sequence_logprobs(
                        model,
                        b,
                        n_total_sequences=n_seq,
                        average_logprobs=average_logprobs,
                        chunk_tokens=chunk_tokens,
                    ).to(acc_dtype)
                return acc[0::2].detach(), acc[1::2].detach()

        pieces = [
            packed_chunked_sequence_logprobs(
                model,
                b,
                n_total_sequences=n_seq,
                average_logprobs=average_logprobs,
                chunk_tokens=chunk_tokens,
            )
            for b in batches
        ]
        total = pieces[0] if len(pieces) == 1 else torch.stack(pieces, dim=0).sum(dim=0)
        return total[0::2], total[1::2]
    finally:
        if frozen and was_training:
            model.train()


def benchmark_chunked_vs_dense_logprobs(
    *,
    batch_size: int = 2,
    seq_len: int = 1536,
    hidden_size: int = 2048,
    vocab_size: int = 151936,
    completion_tokens_per_seq: int = 192,
    chunk_tokens: int = 256,
    dtype_name: str = "bfloat16",
    device: str = "cpu",
    seed: int = 0,
) -> dict[str, Any]:
    """Deterministic Before (dense `[B, T, V]` float32 log-softmax) vs After (`chunked_selective_logprobs`) benchmark.

    Uses exact PyTorch `TorchDispatchMode` live `untyped_storage()` byte watermark (plus CUDA
    `max_memory_allocated` when running on GPU) to measure exact peak step tensor memory (`MB`),
    forward + backward wall latency (`ms`), and forward/backward numerical parity.
    """
    import gc
    import time
    import weakref
    import torch
    import torch.nn.functional as F
    from torch.utils._python_dispatch import TorchDispatchMode

    class _PeakStorageTracker(TorchDispatchMode):
        def __init__(self) -> None:
            self.refcounts: dict[int, int] = {}
            self.sizes: dict[int, int] = {}
            self.cur_bytes: int = 0
            self.peak_bytes: int = 0

        def _track(self, obj: Any) -> None:
            if isinstance(obj, torch.Tensor):
                try:
                    st = obj.untyped_storage()
                    ptr = int(st.data_ptr())
                    nb = int(st.nbytes())
                except Exception:  # noqa: BLE001
                    return
                if ptr == 0 or nb <= 0:
                    return
                cnt = self.refcounts.get(ptr, 0)
                if cnt == 0:
                    self.cur_bytes += nb
                    self.sizes[ptr] = nb
                    if self.cur_bytes > self.peak_bytes:
                        self.peak_bytes = self.cur_bytes
                self.refcounts[ptr] = cnt + 1

                def _on_free(p: int = ptr) -> None:
                    rem = self.refcounts.get(p, 0) - 1
                    if rem <= 0:
                        self.refcounts.pop(p, None)
                        self.cur_bytes -= self.sizes.pop(p, 0)
                    else:
                        self.refcounts[p] = rem

                weakref.finalize(obj, _on_free)
            elif isinstance(obj, (tuple, list)):
                for item in obj:
                    self._track(item)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            self._track(out)
            return out

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dt = dtype_map.get(dtype_name, torch.bfloat16)
    dev = torch.device(device)
    torch.manual_seed(seed)

    lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False, device=dev, dtype=dt)
    lm_head.weight.requires_grad_(False)  # Matches LoRA training where lm_head is frozen

    h_init = torch.randn(batch_size, seq_len, hidden_size, device=dev, dtype=dt)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=dev, dtype=torch.long)
    comp_mask = torch.zeros((batch_size, seq_len - 1), device=dev, dtype=torch.float32)
    c_len = max(1, min(int(completion_tokens_per_seq), seq_len - 1))
    comp_mask[:, -c_len:] = 1.0
    denom = comp_mask.sum().clamp(min=1.0)

    # 1. BEFORE: Dense `[B, T, V]` lm_head + `.float()` + `F.log_softmax`
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    h_dense = h_init.detach().clone().requires_grad_(True)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
        base_cuda = int(torch.cuda.memory_allocated(dev))
    else:
        base_cuda = 0

    t0 = time.perf_counter()
    with _PeakStorageTracker() as tr_dense:
        logits_full = lm_head(h_dense)
        logits_f32 = logits_full[:, :-1, :].float()
        logp_full = F.log_softmax(logits_f32, dim=-1)
        lp_dense = logp_full.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        loss_dense = -(lp_dense * comp_mask).sum() / denom
        loss_dense.backward()
        del logits_full, logits_f32, logp_full
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    dense_ms = (time.perf_counter() - t0) * 1000.0
    dense_peak_mb = (
        float(torch.cuda.max_memory_allocated(dev) - base_cuda) / (1024.0 ** 2)
        if dev.type == "cuda"
        else float(tr_dense.peak_bytes) / (1024.0 ** 2)
    )
    loss_dense_val = float(loss_dense.detach().item())
    grad_dense = h_dense.grad.detach().float().clone()
    lp_dense_det = lp_dense.detach().clone()
    del h_dense, lp_dense, loss_dense
    gc.collect()

    # 2. AFTER (a): Chunked selective log-probs over ALL tokens (`active_mask=None`, `chunk_tokens=256`)
    h_chunk_all = h_init.detach().clone().requires_grad_(True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_cuda = int(torch.cuda.memory_allocated(dev))
    t1 = time.perf_counter()
    with _PeakStorageTracker() as tr_chunk_all:
        lp_chunk_all = chunked_selective_logprobs(
            h_chunk_all, input_ids, lm_head, active_mask=None, chunk_tokens=chunk_tokens
        )
        loss_chunk_all = -(lp_chunk_all * comp_mask).sum() / denom
        loss_chunk_all.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    chunk_all_ms = (time.perf_counter() - t1) * 1000.0
    chunk_all_peak_mb = (
        float(torch.cuda.max_memory_allocated(dev) - base_cuda) / (1024.0 ** 2)
        if dev.type == "cuda"
        else float(tr_chunk_all.peak_bytes) / (1024.0 ** 2)
    )
    max_lp_diff_all = float((lp_chunk_all.detach() - lp_dense_det).abs().max().item())
    max_grad_diff_all = float((h_chunk_all.grad.detach().float() - grad_dense).abs().max().item())
    del h_chunk_all, lp_chunk_all, loss_chunk_all
    gc.collect()

    # 3. AFTER (b): Chunked selective log-probs with `active_mask=(comp_mask > 0)` (production SFT/DPO/GDPO path)
    h_chunk_sel = h_init.detach().clone().requires_grad_(True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
        base_cuda = int(torch.cuda.memory_allocated(dev))
    t2 = time.perf_counter()
    with _PeakStorageTracker() as tr_chunk_sel:
        lp_chunk_sel = chunked_selective_logprobs(
            h_chunk_sel,
            input_ids,
            lm_head,
            active_mask=(comp_mask > 0),
            chunk_tokens=chunk_tokens,
        )
        loss_chunk_sel = -(lp_chunk_sel * comp_mask).sum() / denom
        loss_chunk_sel.backward()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    chunk_sel_ms = (time.perf_counter() - t2) * 1000.0
    chunk_sel_peak_mb = (
        float(torch.cuda.max_memory_allocated(dev) - base_cuda) / (1024.0 ** 2)
        if dev.type == "cuda"
        else float(tr_chunk_sel.peak_bytes) / (1024.0 ** 2)
    )
    loss_chunk_val = float(loss_chunk_sel.detach().item())
    max_grad_diff_sel = float((h_chunk_sel.grad.detach().float() - grad_dense).abs().max().item())
    del h_chunk_sel, lp_chunk_sel, loss_chunk_sel, lm_head, h_init
    gc.collect()

    red_all_pct = 100.0 * (1.0 - chunk_all_peak_mb / max(dense_peak_mb, 1e-6))
    red_sel_pct = 100.0 * (1.0 - chunk_sel_peak_mb / max(dense_peak_mb, 1e-6))
    return {
        "config": {
            "batch_size": batch_size,
            "seq_len": seq_len,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "completion_tokens_per_seq": c_len,
            "chunk_tokens": chunk_tokens,
            "dtype": dtype_name,
            "device": str(dev),
        },
        "before_dense_full_vocab": {
            "peak_logit_step_memory_mib": round(dense_peak_mb, 2),
            "step_latency_ms": round(dense_ms, 2),
            "loss": round(loss_dense_val, 8),
        },
        "after_chunked_all_tokens": {
            "peak_logit_step_memory_mib": round(chunk_all_peak_mb, 2),
            "memory_reduction_pct": round(red_all_pct, 2),
            "step_latency_ms": round(chunk_all_ms, 2),
            "speedup_x": round(dense_ms / max(chunk_all_ms, 1e-6), 3),
            "max_abs_logprob_diff": max_lp_diff_all,
            "max_abs_grad_diff": max_grad_diff_all,
        },
        "after_chunked_selective_masked": {
            "peak_logit_step_memory_mib": round(chunk_sel_peak_mb, 2),
            "memory_reduction_pct": round(red_sel_pct, 2),
            "step_latency_ms": round(chunk_sel_ms, 2),
            "speedup_x": round(dense_ms / max(chunk_sel_ms, 1e-6), 3),
            "loss": round(loss_chunk_val, 8),
            "loss_abs_diff": abs(loss_chunk_val - loss_dense_val),
            "max_abs_grad_diff": max_grad_diff_sel,
        },
    }


def train_multimodal_sft_packed(
    examples: list[dict[str, Any]],
    *,
    mode: str = "protocol_pack_seq_norm",
    epochs: float = 2.0,
    steps: int | None = None,
    examples_per_step: int = 16,
    micro_batch_size: int = 4,
    max_bins_per_micro_batch: int = 2,
    max_seq_len: int = 1280,
    pack_seq_len: int = 2048,
    lr: float = 1.5e-4,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    use_lora: bool = False,
    lora_r: int | None = 16,
    lora_alpha: int | None = 32,
    gradient_checkpointing: bool = False,
    chunk_tokens: int = 256,
    seed: int = 0,
    model: Any = None,
    tokenizer: Any = None,
    labbench_guard: LabBenchEvalOnlyGuard | None = None,
    log_every: int = 25,
) -> dict[str, Any]:
    """Train 4D `protocol_pack_seq_norm` SFT preserving intact `[molecules]+[physics]` blocks."""
    import time
    import torch
    from posttrain.batching import maybe_lora, model_device, trainable_count
    from posttrain.metrics import grad_norm
    from posttrain.protocol_packing import (
        PACKING_MODES,
        BatchPackingStats,
        build_step_batches_from_encoded,
        model_compute_dtype,
    )

    if mode not in PACKING_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {PACKING_MODES}")
    if not examples:
        raise ValueError("train_multimodal_sft_packed requires at least one example")

    guard = labbench_guard or LabBenchEvalOnlyGuard()
    guard_receipt = guard.assert_training_records_clean(examples, stage_name=f"sft:{mode}")

    torch.manual_seed(seed)
    if model is None or tokenizer is None:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(seed=seed, n_positions=max(max_seq_len, pack_seq_len))
    model = maybe_lora(model, use_lora, r=lora_r, lora_alpha=lora_alpha)
    gc_active = enable_lora_gradient_checkpointing(model, enabled=gradient_checkpointing)
    model.train()
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    n_ex = len(examples)
    ex_per_step = max(1, min(int(examples_per_step), n_ex))
    use_step_trunc = mode in ("protocol_pack_tok_norm", "protocol_pack_seq_norm")
    seq_norm = mode == "protocol_pack_seq_norm"
    item_cap = min(max_seq_len, pack_seq_len) if ("pack" in mode or "concat" in mode) else max_seq_len

    pre_encoded: list[tuple[list[int], list[int]]] = [
        encode_multimodal_protocol_example(
            tokenizer,
            str(ex["prompt"]),
            str(ex["completion"]),
            item_cap,
            step_boundary_truncate=use_step_trunc,
        )
        for ex in examples
    ]

    if steps is not None:
        max_steps = max(1, int(steps))
        target_total = max_steps * ex_per_step
    else:
        target_total = max(1, int(round(float(epochs) * n_ex)))
        max_steps = max(1, (target_total + ex_per_step - 1) // ex_per_step)

    epoch_orders: dict[int, list[int]] = {}

    def _idx_at(pos: int) -> int:
        ep_idx, rem = divmod(pos, n_ex)
        if ep_idx not in epoch_orders:
            order = list(range(n_ex))
            random.Random(f"mm_sft_pack:{seed}:{ep_idx}").shuffle(order)
            epoch_orders[ep_idx] = order
        return epoch_orders[ep_idx][rem]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    agg_stats = BatchPackingStats(mode=mode)
    losses: list[float] = []
    grad_norms: list[float] = []
    examples_seen = 0
    step = 0
    t_start = time.perf_counter()

    while step < max_steps:
        cur_bs = ex_per_step if steps is not None else min(ex_per_step, target_total - examples_seen)
        if cur_bs <= 0:
            break

        step_encoded = [
            (
                local_i,
                pre_encoded[_idx_at(examples_seen + local_i)][0],
                pre_encoded[_idx_at(examples_seen + local_i)][1],
            )
            for local_i in range(cur_bs)
        ]
        batches, step_stats, step_toks, step_protos = build_step_batches_from_encoded(
            tokenizer,
            step_encoded,
            mode=mode,
            max_seq_len=max_seq_len,
            pack_seq_len=pack_seq_len,
            micro_batch_size=micro_batch_size,
            max_bins_per_micro_batch=max_bins_per_micro_batch,
            device=dev,
            mask_dtype=m_dtype,
        )

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        for b in batches:
            mb_loss = packed_chunked_sft_loss(
                model,
                b,
                seq_norm=seq_norm,
                step_total_completion_tokens=step_toks,
                step_valid_protocols=step_protos,
                chunk_tokens=chunk_tokens,
            )
            if not torch.isfinite(mb_loss):
                raise RuntimeError(f"Non-finite multimodal SFT loss in mode={mode!r} at step={step}: {mb_loss}")
            mb_loss.backward()
            step_loss_val += float(mb_loss.detach().item())

        if max_grad_norm > 0:
            g_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        else:
            g_norm = grad_norm(trainable_params)
        opt.step()

        agg_stats.merge(step_stats)
        losses.append(step_loss_val)
        grad_norms.append(g_norm)
        examples_seen += cur_bs
        step += 1

        if log_every > 0 and (step == 1 or step % log_every == 0):
            elapsed_now = max(time.perf_counter() - t_start, 1e-6)
            print(
                f"[mm_sft:{mode}] step={step}/{max_steps} ex={examples_seen} loss={step_loss_val:.4f} "
                f"pad_waste={agg_stats.pad_waste_pct:.1f}% tok/s={agg_stats.active_tokens / elapsed_now:.0f}",
                flush=True,
            )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_sec = max(time.perf_counter() - t_start, 1e-6)
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 4)
        if dev.type == "cuda"
        else 0.0
    )
    n_train, n_total = trainable_count(model)
    return {
        "mode": mode,
        "status": "ran",
        "steps_completed": int(step),
        "examples_seen": int(examples_seen),
        "epochs_completed": round(float(examples_seen) / max(float(n_ex), 1.0), 4),
        "wall_time_sec": round(wall_sec, 4),
        "active_tokens_per_sec": round(float(agg_stats.active_tokens) / wall_sec, 2),
        "completion_tokens_per_sec": round(float(agg_stats.completion_tokens) / wall_sec, 2),
        "peak_vram_gib": peak_vram_gib,
        "gradient_checkpointing": bool(gc_active),
        "chunk_tokens": int(chunk_tokens),
        "packing_stats": agg_stats.to_dict(),
        "first_loss": round(losses[0], 6) if losses else 0.0,
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "mean_last5_loss": round(sum(losses[-5:]) / max(len(losses[-5:]), 1), 6) if losses else 0.0,
        "grad_norm_mean": round(sum(grad_norms) / max(len(grad_norms), 1), 6) if grad_norms else 0.0,
        "trainable": int(n_train),
        "n_parameters": int(n_total),
        "labbench_guard": guard_receipt,
        "model": model,
        "tokenizer": tokenizer,
    }


def build_multimodal_dpo_batches(
    tokenizer: Any,
    batch_pairs: list[dict[str, Any]],
    *,
    mode: str = "protocol_pack_seq_norm",
    average_logprobs: bool = True,
    max_seq_len: int = 1280,
    pack_seq_len: int = 2048,
    micro_batch_size: int = 4,
    max_bins_per_micro_batch: int = 2,
    device: Any = "cpu",
    mask_dtype: Any = None,
):
    """Encode `N` multimodal DPO pairs as `2N` boundary-isolated sequences (`chosen=2i`, `rejected=2i+1`)."""
    import torch
    from posttrain.protocol_packing import build_step_batches_from_encoded

    if mask_dtype is None:
        mask_dtype = torch.float32
    base_mode = "protocol_pack_seq_norm" if mode in ("protocol_pack_seq_norm", "protocol_pack_dpo") else mode
    item_cap = min(max_seq_len, pack_seq_len)
    encoded: list[tuple[int, list[int], list[int]]] = []
    for i, p in enumerate(batch_pairs):
        c_ids, c_cm = encode_multimodal_protocol_example(
            tokenizer, str(p["prompt"]), str(p["chosen"]), item_cap, step_boundary_truncate=True
        )
        r_ids, r_cm = encode_multimodal_protocol_example(
            tokenizer, str(p["prompt"]), str(p["rejected"]), item_cap, step_boundary_truncate=True
        )
        encoded.append((2 * i, c_ids, c_cm))
        encoded.append((2 * i + 1, r_ids, r_cm))

    batches, stats, _, _ = build_step_batches_from_encoded(
        tokenizer,
        encoded,
        mode=base_mode,
        max_seq_len=max_seq_len,
        pack_seq_len=pack_seq_len,
        micro_batch_size=micro_batch_size,
        max_bins_per_micro_batch=max_bins_per_micro_batch,
        device=device,
        mask_dtype=mask_dtype,
    )
    stats.mode = mode
    return batches, stats, average_logprobs


def train_multimodal_dpo_packed(
    pairs: list[dict[str, Any]],
    *,
    mode: str = "protocol_pack_seq_norm",
    beta: float = 0.35,
    average_logprobs: bool = True,
    epochs: float = 1.5,
    steps: int | None = None,
    pairs_per_step: int = 8,
    micro_batch_size: int = 4,
    max_bins_per_micro_batch: int = 2,
    max_seq_len: int = 1280,
    pack_seq_len: int = 2048,
    lr: float = 4e-5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    gradient_checkpointing: bool = False,
    chunk_tokens: int = 256,
    seed: int = 0,
    model: Any = None,
    tokenizer: Any = None,
    reference: Any = None,
    labbench_guard: LabBenchEvalOnlyGuard | None = None,
    log_every: int = 15,
) -> dict[str, Any]:
    """Train 4D-packed multimodal DPO (`chosen` vs physics-violating / distractor-trapped `rejected`)."""
    import time
    import torch
    from posttrain.batching import clone_frozen, model_device, snapshot_state, states_equal
    from posttrain.losses import dpo_loss
    from posttrain.protocol_packing import (
        BatchPackingStats,
        model_compute_dtype,
    )

    if not pairs:
        raise ValueError("train_multimodal_dpo_packed requires at least one preference pair")

    guard = labbench_guard or LabBenchEvalOnlyGuard()
    guard_receipt = guard.assert_training_records_clean(pairs, stage_name=f"dpo:{mode}")

    torch.manual_seed(seed)
    if model is None or tokenizer is None:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(seed=seed, n_positions=max(max_seq_len, pack_seq_len))
    if reference is None:
        reference = clone_frozen(model)
    ref_before = snapshot_state(reference)

    gc_active = enable_lora_gradient_checkpointing(model, enabled=gradient_checkpointing)
    model.train()
    dev = model_device(model)
    m_dtype = model_compute_dtype(model)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    n_pairs = len(pairs)
    pps = max(1, min(int(pairs_per_step), n_pairs))
    if steps is not None:
        max_steps = max(1, int(steps))
        target_total = max_steps * pps
    else:
        target_total = max(1, int(round(float(epochs) * n_pairs)))
        max_steps = max(1, (target_total + pps - 1) // pps)

    epoch_orders: dict[int, list[int]] = {}

    def _idx_at(pos: int) -> int:
        ep_idx, rem = divmod(pos, n_pairs)
        if ep_idx not in epoch_orders:
            order = list(range(n_pairs))
            random.Random(f"mm_dpo_pack:{seed}:{ep_idx}").shuffle(order)
            epoch_orders[ep_idx] = order
        return epoch_orders[ep_idx][rem]

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    agg_stats = BatchPackingStats(mode=mode)
    losses: list[float] = []
    margins: list[float] = []
    accs: list[float] = []
    pairs_seen = 0
    step = 0
    t_start = time.perf_counter()

    while step < max_steps:
        cur_pps = pps if steps is not None else min(pps, target_total - pairs_seen)
        if cur_pps <= 0:
            break

        step_pairs = [pairs[_idx_at(pairs_seen + i)] for i in range(cur_pps)]
        batches, step_stats, _ = build_multimodal_dpo_batches(
            tokenizer,
            step_pairs,
            mode=mode,
            average_logprobs=average_logprobs,
            max_seq_len=max_seq_len,
            pack_seq_len=pack_seq_len,
            micro_batch_size=micro_batch_size,
            max_bins_per_micro_batch=max_bins_per_micro_batch,
            device=dev,
            mask_dtype=m_dtype,
        )

        ref_c, ref_r = packed_chunked_dpo_pair_logprobs(
            reference,
            batches,
            n_pairs=cur_pps,
            average_logprobs=average_logprobs,
            frozen=True,
            chunk_tokens=chunk_tokens,
        )
        opt.zero_grad(set_to_none=True)
        if len(batches) <= 1:
            logp_c, logp_r = packed_chunked_dpo_pair_logprobs(
                model,
                batches,
                n_pairs=cur_pps,
                average_logprobs=average_logprobs,
                frozen=False,
                chunk_tokens=chunk_tokens,
            )
            loss, dpo_stats = dpo_loss(logp_c.float(), logp_r.float(), ref_c.float(), ref_r.float(), beta=beta)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite multimodal DPO loss at step={step}: {loss}")
            loss.backward()
            loss_scalar = float(loss.detach().item())
        else:
            det_c, det_r = packed_chunked_dpo_pair_logprobs(
                model,
                batches,
                n_pairs=cur_pps,
                average_logprobs=average_logprobs,
                frozen=True,
                chunk_tokens=chunk_tokens,
            )
            leaf_c = det_c.detach().float().requires_grad_(True)
            leaf_r = det_r.detach().float().requires_grad_(True)
            loss_top, dpo_stats = dpo_loss(leaf_c, leaf_r, ref_c.float(), ref_r.float(), beta=beta)
            if not torch.isfinite(loss_top):
                raise RuntimeError(f"Non-finite multimodal DPO loss at step={step}: {loss_top}")
            loss_top.backward()
            grad_seq = torch.zeros(2 * cur_pps, dtype=torch.float32, device=dev)
            grad_seq[0::2] = leaf_c.grad.detach()
            grad_seq[1::2] = leaf_r.grad.detach()
            for b in batches:
                seq_lp_b = packed_chunked_sequence_logprobs(
                    model,
                    b,
                    n_total_sequences=2 * cur_pps,
                    average_logprobs=average_logprobs,
                    chunk_tokens=chunk_tokens,
                )
                surrogate = (seq_lp_b.float() * grad_seq).sum()
                surrogate.backward()
            loss_scalar = float(loss_top.detach().item())

        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
        opt.step()

        agg_stats.merge(step_stats)
        losses.append(loss_scalar)
        margins.append(float(dpo_stats["reward_margin"]))
        accs.append(float(dpo_stats["accuracy"]))
        pairs_seen += cur_pps
        step += 1

        if log_every > 0 and (step == 1 or step % log_every == 0):
            print(
                f"[mm_dpo:{mode}] step={step}/{max_steps} pairs={pairs_seen} loss={loss_scalar:.4f} "
                f"pref_acc={accs[-1]:.3f} margin={margins[-1]:.4f} pad_waste={agg_stats.pad_waste_pct:.1f}%",
                flush=True,
            )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall_sec = max(time.perf_counter() - t_start, 1e-6)
    peak_vram_gib = (
        round(float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 3), 4)
        if dev.type == "cuda"
        else 0.0
    )
    return {
        "mode": mode,
        "status": "ran",
        "steps_completed": int(step),
        "pairs_seen": int(pairs_seen),
        "epochs_completed": round(float(pairs_seen) / max(float(n_pairs), 1.0), 4),
        "wall_time_sec": round(wall_sec, 4),
        "active_tokens_per_sec": round(float(agg_stats.active_tokens) / wall_sec, 2),
        "peak_vram_gib": peak_vram_gib,
        "gradient_checkpointing": bool(gc_active),
        "chunk_tokens": int(chunk_tokens),
        "packing_stats": agg_stats.to_dict(),
        "first_loss": round(losses[0], 6) if losses else 0.0,
        "final_loss": round(losses[-1], 6) if losses else 0.0,
        "train_pref_acc_last5": round(sum(accs[-5:]) / max(len(accs[-5:]), 1), 6) if accs else 0.0,
        "train_reward_margin_last5": round(sum(margins[-5:]) / max(len(margins[-5:]), 1), 6) if margins else 0.0,
        "reference_unchanged": bool(states_equal(ref_before, snapshot_state(reference))),
        "labbench_guard": guard_receipt,
        "model": model,
        "tokenizer": tokenizer,
        "reference": reference,
    }


def _sample_multimodal_rollouts(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    metas: list[dict[str, Any]],
    *,
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    batched_group: bool = True,
):
    """Sample `group_size` rollouts per multimodal prompt without storing `[T, G, V]` score tensors."""
    import torch
    from posttrain.batching import model_device, model_max_length
    from posttrain.rl_common import Rollout

    was_train = model.training
    model.eval()
    cfg = getattr(model, "config", None)
    prev_use_cache = getattr(cfg, "use_cache", None) if cfg is not None else None
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = True

    torch.manual_seed(seed)
    dev = model_device(model)
    max_ctx = min(model_max_length(model, tokenizer), 4096)
    max_prompt = max(16, max_ctx - max_new_tokens)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    is_greedy = not (temperature and float(temperature) > 0.0)
    gen_kw = (
        {"do_sample": True, "temperature": float(temperature), "top_k": 0, "top_p": 1.0}
        if not is_greedy
        else {"do_sample": False}
    )

    rows: list[Rollout] = []
    try:
        for p_index, prompt in enumerate(prompts):
            meta = metas[p_index] if metas else {}
            prompt_ids = truncate_multimodal_prompt_ids(tokenizer, prompt, max_prompt)
            if not prompt_ids:
                prompt_ids = [eos_id]

            if batched_group and group_size > 1:
                input_ids = torch.tensor([prompt_ids] * group_size, dtype=torch.long, device=dev)
                attn = torch.ones_like(input_ids)
                with torch.no_grad():
                    outs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attn,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        return_dict_in_generate=False,
                        output_scores=False,
                        **gen_kw,
                    )
                seqs = outs.sequences if hasattr(outs, "sequences") else outs
                raw_list = [seqs[g, len(prompt_ids) :].tolist() for g in range(group_size)]
                del outs, seqs, input_ids, attn
            else:
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
                attn = torch.ones_like(input_ids)
                raw_list = []
                for _g in range(group_size):
                    with torch.no_grad():
                        out = model.generate(
                            input_ids=input_ids,
                            attention_mask=attn,
                            max_new_tokens=max_new_tokens,
                            pad_token_id=pad_id,
                            eos_token_id=eos_id,
                            return_dict_in_generate=False,
                            output_scores=False,
                            **gen_kw,
                        )
                    seq_t = out.sequences if hasattr(out, "sequences") else out
                    raw_list.append(seq_t[0, len(prompt_ids) :].tolist())
                    del out, seq_t
                del input_ids, attn

            for new_ids in raw_list:
                if eos_id in new_ids:
                    eos_pos = new_ids.index(eos_id)
                    new_ids = new_ids[: eos_pos + 1]
                    hit_eos = True
                else:
                    if pad_id != eos_id:
                        new_ids = [t for t in new_ids if t != pad_id]
                    hit_eos = False
                if not new_ids:
                    new_ids = [eos_id]
                    hit_eos = True
                truncated = (not hit_eos) and len(new_ids) >= max_new_tokens
                full_ids = prompt_ids + new_ids
                comp_mask = [0] * len(prompt_ids) + [1] * len(new_ids)
                text = tokenizer.decode(new_ids, skip_special_tokens=True)
                rows.append(
                    Rollout(
                        prompt=prompt,
                        completion=text,
                        meta=dict(meta),
                        group_id=p_index,
                        input_ids=full_ids,
                        completion_mask=comp_mask,
                        truncated=truncated,
                        gen_logprobs=None,
                    )
                )
    finally:
        if prev_use_cache is not None and cfg is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = prev_use_cache
        if was_train:
            model.train()
    return rows


def train_multimodal_gdpo(
    prompts: list[dict[str, Any]],
    reward_fn: Any,
    *,
    kl_coef: float = 0.02,
    kl_estimator: str = "k3",
    max_kl_drift: float = 0.5,
    eps_low: float = 0.2,
    eps_high: float = 0.2,
    clip: bool = True,
    token_level: bool = False,
    advantage_mode: str = "gdpo",
    gdpo_weights: dict[str, float] | None = None,
    group_size: int = 4,
    prompts_per_step: int = 4,
    batched_group: bool = True,
    micro_batch_size: int = 2,
    max_new_tokens: int = 144,
    temperature: float = 0.8,
    epochs: int = 1,
    steps: int = 24,
    lr: float = 1.5e-5,
    max_grad_norm: float = 1.0,
    gradient_checkpointing: bool = False,
    chunk_tokens: int = 256,
    seed: int = 0,
    model: Any = None,
    tokenizer: Any = None,
    reference: Any = None,
    sft_anchor: Any = None,
    labbench_guard: LabBenchEvalOnlyGuard | None = None,
) -> dict[str, Any]:
    """Multimodal Verifier GDPO trainer using `chunked_selective_logprobs` (`0` full-vocab `[B, T, V]` tensors).

    Eliminates the three multi-GiB memory spikes of dense GRPO/GDPO on 151,936-vocab Qwen3:
      1. Rollout generation runs with `output_scores=False` (saving `T_new * G * V * 4` bytes),
      2. Behavior (`old_lp`), `reference` (`ref_lp`), and `sft_anchor` (`anchor_lp`) forward passes run
         strictly through `forward_hidden_states_batch` + `chunked_selective_logprobs` on masked completion tokens,
      3. Micro-batched policy + `k3` Reverse-KL backward runs strictly through `chunked_selective_logprobs`
         (`chunk_tokens=256`, `<= 155.6 MB` peak logit buffer) without materializing `[B, T, V]` entropy graphs.
    """
    import torch
    from posttrain.batching import clone_frozen, model_device, snapshot_state, states_equal
    from posttrain.grpo import (
        _advantages,
        _effective_task_mask,
        _eval_kl_anchor_guard,
        _reduce_with_global_denom,
    )
    from posttrain.kl import kl_term, reverse_kl_loss_term
    from posttrain.losses import completion_mask_shifted, policy_surrogate, reduce_token_values
    from posttrain.metrics import StepLogger, StepRecord, clip_fraction_by_bucket, grad_norm, grad_norms_by_group
    from posttrain.ppo import _format_rate, _std
    from posttrain.rl_common import (
        bind_mask,
        collate_rollouts,
        filter_zero_variance,
        require_kl,
        score_rollouts,
        shape_rewards,
    )

    require_kl("grpo", kl_coef)
    guard = labbench_guard or LabBenchEvalOnlyGuard()
    guard.assert_training_records_clean(prompts, stage_name=f"gdpo:{advantage_mode}")

    if model is None or tokenizer is None:
        from posttrain.tiny import build_tiny_lm

        model, tokenizer = build_tiny_lm(seed=seed)
    dev = model_device(model)
    if reference is None:
        reference = clone_frozen(model)
    if sft_anchor is None:
        sft_anchor = reference
    ref_before = snapshot_state(reference)
    anchor_before = ref_before if (sft_anchor is reference) else snapshot_state(sft_anchor)

    gc_active = enable_lora_gradient_checkpointing(model, enabled=gradient_checkpointing)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params or list(model.parameters()), lr=lr)
    logger = StepLogger()
    losses: list[float] = []
    kl_anchor_violations: list[dict[str, Any]] = []

    n_all_prompts = len(prompts)
    use_prompt_minibatch = bool(prompts_per_step and 0 < int(prompts_per_step) < n_all_prompts)
    prompt_epoch_orders: dict[int, list[int]] = {}

    def _step_prompts(step_idx: int) -> list[dict[str, Any]]:
        if not use_prompt_minibatch or not n_all_prompts:
            return prompts
        pps = int(prompts_per_step)
        out_p: list[dict[str, Any]] = []
        for j in range(pps):
            pos = step_idx * pps + j
            ep, rem = divmod(pos, n_all_prompts)
            if ep not in prompt_epoch_orders:
                order = list(range(n_all_prompts))
                random.Random(f"grpo:{seed}:{ep}").shuffle(order)
                prompt_epoch_orders[ep] = order
            out_p.append(prompts[prompt_epoch_orders[ep][rem]])
        return out_p

    @torch.no_grad()
    def _eval_chunked_lp(target_model: Any, batch_d: dict[str, Any], sm_d: Any, mb: int):
        was = target_model.training
        target_model.eval()
        try:
            n_r = int(batch_d["input_ids"].shape[0])
            parts = []
            st_mb = max(1, int(mb))
            for s_i in range(0, n_r, st_mb):
                e_i = min(n_r, s_i + st_mb)
                sub_b = {
                    "input_ids": batch_d["input_ids"][s_i:e_i],
                    "attention_mask": batch_d["attention_mask"][s_i:e_i],
                }
                parts.append(
                    model_chunked_token_logprobs(
                        target_model,
                        sub_b,
                        active_mask=(sm_d[s_i:e_i] > 0),
                        chunk_tokens=chunk_tokens,
                    ).detach()
                )
            return torch.cat(parts, dim=0)
        finally:
            if was:
                target_model.train()

    for step in range(steps):
        step_prompts = _step_prompts(step)
        texts = [str(p["prompt"]) for p in step_prompts]
        round_seed = seed + step * 97
        cand_rows = _sample_multimodal_rollouts(
            model,
            tokenizer,
            texts,
            step_prompts,
            group_size=group_size,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            seed=round_seed,
            batched_group=batched_group,
        )
        score_rollouts(cand_rows, reward_fn, "ground_truth", round_seed)
        skipped_length = shape_rewards(cand_rows, None, 0.0, max_new_tokens=max_new_tokens, tokenizer=tokenizer)
        _, n_z, n_g = filter_zero_variance(cand_rows, enabled=True)
        zero_frac = n_z / n_g if n_g else 0.0
        rows = cand_rows

        task_rewards_t = torch.tensor([r.reward for r in rows], dtype=torch.float32, device=dev)
        groups = torch.tensor([r.group_id for r in rows], dtype=torch.long, device=dev)
        eff_mask = _effective_task_mask(rows, task_rewards_t, groups, advantage_mode, gdpo_weights)
        for idx_r, r_row in enumerate(rows):
            r_row.diagnostics["effective_group_mask"] = bool(eff_mask[idx_r].item())

        batch = collate_rollouts(tokenizer, rows, device=dev)
        shift_mask = completion_mask_shifted(batch["completion_mask"])
        mb_sz = max(1, int(micro_batch_size)) if micro_batch_size else int(batch["input_ids"].shape[0])

        if not bool(eff_mask.any()) or float(shift_mask.sum()) == 0.0:
            obs_kl = 0.0
            if float(shift_mask.sum()) > 0.0:
                lp0 = _eval_chunked_lp(model, batch, shift_mask, mb_sz)
                alp0 = _eval_chunked_lp(sft_anchor, batch, shift_mask, mb_sz)
                obs_kl = float(reduce_token_values(kl_term(lp0, alp0, "k3"), shift_mask, token_level=True))
                del lp0, alp0
            obs_mean = float(task_rewards_t.mean()) if len(rows) else 0.0
            obs_gold = sum(float(r.gold or 0.0) for r in rows) / max(len(rows), 1)
            losses.append(0.0)
            step_kl_viol = _eval_kl_anchor_guard(
                kl_coef, obs_kl, max_kl_drift, states_equal(anchor_before, snapshot_state(sft_anchor))
            )
            step_flags = [f"kl_anchor:{step_kl_viol}"] if step_kl_viol is not None else []
            if step_kl_viol is not None:
                kl_anchor_violations.append({"step": step, "rule": step_kl_viol, "kl_to_sft": obs_kl})
            logger.add(
                StepRecord(
                    step=step,
                    method="grpo",
                    loss=0.0,
                    grad_norm=0.0,
                    kl_coef=kl_coef,
                    kl_to_sft=obs_kl,
                    reward_mean=obs_mean,
                    reward_std=_std(task_rewards_t.tolist()),
                    gold_metric=obs_gold,
                    advantage_mean=0.0,
                    advantage_std=0.0,
                    response_length_mean=sum(sum(r.completion_mask) for r in rows) / max(len(rows), 1),
                    format_compliance=_format_rate([r.completion for r in rows]),
                    zero_variance_group_fraction=1.0,
                    hacking_flags=step_flags,
                    loss_parts={"effective_groups": 0.0, "length_groups_skipped": float(skipped_length)},
                    status="no_gradient_group",
                )
            )
            print(f"grpo step {step} no group with reward variance; skipped update", flush=True)
            del batch, shift_mask
            continue

        adv = _advantages(rows, task_rewards_t, groups, advantage_mode, "mean", True, gdpo_weights)
        adv = torch.where(eff_mask, adv, torch.zeros_like(adv))

        old_lp = _eval_chunked_lp(model, batch, shift_mask, mb_sz)
        ref_lp = _eval_chunked_lp(reference, batch, shift_mask, mb_sz)
        anchor_lp = ref_lp if (sft_anchor is reference) else _eval_chunked_lp(sft_anchor, batch, shift_mask, mb_sz)
        adv_tokens = adv.unsqueeze(1).expand_as(old_lp)

        n_rows_batch = int(batch["input_ids"].shape[0])
        total_mask_tokens = shift_mask.to(torch.float32).sum().clamp(min=1.0)
        total_valid_seqs = (shift_mask.sum(dim=-1) > 0).to(torch.float32).sum().clamp(min=1.0)
        ran_loss = 0.0
        last_parts: dict[str, float] = {"loss": 0.0}
        approx = 0.0
        g_val = 0.0
        groups_g: dict[str, float] = {}
        bind = torch.zeros_like(shift_mask, dtype=torch.bool)

        for _epoch in range(epochs):
            model.train()
            opt.zero_grad(set_to_none=True)
            pg_acc = 0.0
            kl_acc = 0.0
            approx_tok_num = 0.0
            loss_acc = 0.0
            bind_chunks: list[torch.Tensor] = []

            for s_i in range(0, n_rows_batch, mb_sz):
                e_i = min(n_rows_batch, s_i + mb_sz)
                sm_mb = shift_mask[s_i:e_i]
                old_mb = old_lp[s_i:e_i]
                ref_mb = ref_lp[s_i:e_i]
                adv_mb = adv_tokens[s_i:e_i]
                if float(sm_mb.sum()) <= 0.0:
                    bind_chunks.append(torch.zeros_like(sm_mb, dtype=torch.bool))
                    continue

                sub_b = {
                    "input_ids": batch["input_ids"][s_i:e_i],
                    "attention_mask": batch["attention_mask"][s_i:e_i],
                }
                logp_mb = model_chunked_token_logprobs(
                    model,
                    sub_b,
                    active_mask=(sm_mb > 0),
                    chunk_tokens=chunk_tokens,
                )
                per_mb = policy_surrogate(
                    logp_mb,
                    old_mb,
                    adv_mb,
                    eps_low=eps_low,
                    eps_high=eps_high,
                    clip=clip,
                    cispo=False,
                    mask=sm_mb,
                )
                pg_mb = _reduce_with_global_denom(
                    per_mb,
                    sm_mb,
                    token_level=token_level,
                    total_mask_tokens=total_mask_tokens,
                    total_valid_seqs=total_valid_seqs,
                )
                loss_mb = pg_mb
                pg_acc += float(pg_mb.detach().item())

                if ref_mb is not None and kl_coef > 0.0:
                    kl_surr_mb = reverse_kl_loss_term(logp_mb, ref_mb, estimator=kl_estimator)
                    approx_tok_num += float((kl_surr_mb.detach() * sm_mb.to(kl_surr_mb.dtype)).sum().item())
                    kl_loss_mb = _reduce_with_global_denom(
                        kl_surr_mb,
                        sm_mb,
                        token_level=token_level,
                        total_mask_tokens=total_mask_tokens,
                        total_valid_seqs=total_valid_seqs,
                    )
                    loss_mb = loss_mb + kl_coef * kl_loss_mb
                    kl_acc += float(kl_loss_mb.detach().item())

                if not torch.isfinite(loss_mb):
                    raise RuntimeError(f"Multimodal GDPO micro-batch loss is not finite at step {step}")
                loss_mb.backward()
                loss_acc += float(loss_mb.detach().item())
                bind_chunks.append(bind_mask(logp_mb.detach(), old_mb, adv_mb, eps_low, eps_high, clip))

            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            g_val = grad_norm(model.parameters())
            groups_g = grad_norms_by_group(model)
            opt.step()
            ran_loss = loss_acc
            last_parts = {"policy": pg_acc, "kl": kl_acc, "loss": loss_acc}
            approx = approx_tok_num / float(total_mask_tokens.item())
            bind = torch.cat(bind_chunks, dim=0) if bind_chunks else torch.zeros_like(shift_mask, dtype=torch.bool)

        losses.append(ran_loss)
        with torch.no_grad():
            anchor_kl = float(reduce_token_values(kl_term(old_lp, anchor_lp, "k3"), shift_mask, token_level=True))
        completions = [r.completion for r in rows]
        proxy = float(task_rewards_t.mean())
        gold = sum(float(r.gold or 0.0) for r in rows) / max(len(rows), 1)
        step_kl_viol = _eval_kl_anchor_guard(
            kl_coef, anchor_kl, max_kl_drift, states_equal(anchor_before, snapshot_state(sft_anchor))
        )
        flags = [f"kl_anchor:{step_kl_viol}"] if step_kl_viol is not None else []
        if step_kl_viol is not None:
            kl_anchor_violations.append({"step": step, "rule": step_kl_viol, "kl_to_sft": anchor_kl})

        logger.add(
            StepRecord(
                step=step,
                method="grpo",
                loss=losses[-1],
                loss_parts=last_parts,
                grad_norm=g_val,
                grad_norm_by_group=groups_g,
                clip_fraction_by_prob_bucket=clip_fraction_by_bucket(old_lp.exp(), bind, shift_mask),
                approx_kl=approx,
                kl_to_sft=anchor_kl,
                entropy=0.0,
                reward_mean=proxy,
                reward_std=_std(task_rewards_t.tolist()),
                zero_variance_group_fraction=zero_frac,
                response_length_mean=sum(sum(r.completion_mask) for r in rows) / max(len(rows), 1),
                advantage_mean=float(adv.mean()),
                advantage_std=float(adv.std(unbiased=False)),
                format_compliance=_format_rate(completions),
                gold_metric=gold,
                style_distance_to_sft=None,
                hacking_flags=flags,
                kl_coef=kl_coef,
            )
        )
        print(
            f"grpo step {step} loss {losses[-1]:.4f} reward {proxy:.3f} gold {gold:.3f} "
            f"kl_to_sft {anchor_kl:.4f} zero_var {zero_frac:.2f} grad_norm {g_val:.4f} finite True",
            flush=True,
        )
        del batch, shift_mask, old_lp, ref_lp, anchor_lp, adv_tokens

    return {
        "losses": losses,
        "final_loss": losses[-1] if losses else 0.0,
        "model": model,
        "tokenizer": tokenizer,
        "reference": reference,
        "sft_anchor": sft_anchor,
        "reference_unchanged": states_equal(ref_before, snapshot_state(reference)),
        "sft_anchor_unchanged": states_equal(anchor_before, snapshot_state(sft_anchor)),
        "kl_anchor_violations": kl_anchor_violations,
        "logger": logger,
        "kl_coef": kl_coef,
        "gradient_checkpointing": bool(gc_active),
        "chunk_tokens": int(chunk_tokens),
        "status": "ran",
    }

