"""
AgriGenius - Agricultural Expert System Module (Unit 1 AIML Theory Syllabus)
===========================================================================
Implements Knowledge Representation and Rule-Based Forward Chaining Inference:
1. Knowledge Base: Encodes domain expertise, crop taxonomies, pathogen profiles,
   and cultural management practices.
2. Inference Engine: Forward chaining rule engine matching plant facts against
   agricultural rules to deduce risk levels and recommended actions.
3. Decision Support: Explains rule firings and why specific actions are advised.
"""

import os
import json
from typing import Dict, Any, List, Optional


class AgriculturalExpertSystem:
    """
    Rule-Based Expert System for Plant Disease Diagnosis & Agricultural Management.
    Aligns with Unit 1 (Knowledge Representation & Rule-Based Reasoning).
    """

    def __init__(self, disease_info_path: str = "data/disease_information.json",
                 treatment_db_path: str = "data/treatment_database.json"):
        self.disease_info_path = disease_info_path
        self.treatment_db_path = treatment_db_path
        self.knowledge_base = self._load_json(disease_info_path)
        self.treatment_base = self._load_json(treatment_db_path)
        self.rules = self._initialize_rules()

    def _load_json(self, path: str) -> Dict[str, Any]:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _initialize_rules(self) -> List[Dict[str, Any]]:
        """
        Defines IF-THEN production rules for agricultural inference.
        """
        return [
            {
                "id": "RULE_01_HEALTHY_CONFIRMATION",
                "condition": lambda facts: facts.get("is_healthy", False),
                "conclusion": {
                    "action_priority": "Normal Maintenance",
                    "advisory": "Plant shows healthy physiological vigor. No pathogenic intervention needed.",
                    "irrigation_protocol": "Maintain standard soil moisture regimen; avoid prolonged leaf dampness.",
                    "escalation_level": "Low (Routine Scouting)"
                }
            },
            {
                "id": "RULE_02_CRITICAL_EPIDEMIC_PATHOGEN",
                "condition": lambda facts: (
                    not facts.get("is_healthy", True) and
                    any(crit in facts.get("disease", "").lower() for crit in ["late blight", "greening", "mosaic virus", "curl virus"])
                ),
                "conclusion": {
                    "action_priority": "EMERGENCY / HIGH SPREAD RISK",
                    "advisory": "High epidemic potential. Pathogen can decimate plot within 7-14 days or vector to nearby fields.",
                    "irrigation_protocol": "Strictly suspend all overhead sprinklers; switch to drip/furrow irrigation.",
                    "escalation_level": "Immediate Agricultural Extension Officer / KVK Consultation Required"
                }
            },
            {
                "id": "RULE_03_BACTERIAL_MANAGEMENT",
                "condition": lambda facts: "bacterial" in facts.get("pathogen", "").lower(),
                "conclusion": {
                    "action_priority": "High Sanitation Required",
                    "advisory": "Bacterial infection spreads rapidly via water splash, wind-blown rain, and pruning shears.",
                    "sanitation_rule": "Sterilize tools with 70% ethanol or 10% bleach between cutting plants. Remove infected foliage in dry weather only.",
                    "escalation_level": "Moderate-High"
                }
            },
            {
                "id": "RULE_04_FUNGAL_MOISTURE_CONTROL",
                "condition": lambda facts: "fungal" in facts.get("pathogen", "").lower(),
                "conclusion": {
                    "action_priority": "Canopy & Aeration Adjustment",
                    "advisory": "Fungal spore germination is directly correlated with leaf wetness duration.",
                    "cultural_rule": "Prune dense lower branches to facilitate horizontal air circulation; apply protective biological fungicides early.",
                    "escalation_level": "Moderate"
                }
            },
            {
                "id": "RULE_05_VIRAL_VECTOR_CONTROL",
                "condition": lambda facts: "viral" in facts.get("pathogen", "").lower(),
                "conclusion": {
                    "action_priority": "Vector Eradication & Rogueing",
                    "advisory": "Plant viruses have no curative chemical sprays. Control vector insects (whiteflies, aphids, thrips).",
                    "cultural_rule": "Uproot and burn severely infected viral plants (rogueing) to protect adjacent rows.",
                    "escalation_level": "High"
                }
            },
            {
                "id": "RULE_06_LOW_CONFIDENCE_WARNING",
                "condition": lambda facts: facts.get("confidence", 1.0) < 0.65,
                "conclusion": {
                    "action_priority": "Cautionary Verification",
                    "advisory": "Model confidence is below safe operating threshold (< 65%). Visual features may be ambiguous.",
                    "escalation_level": "Field confirmation by an agronomist recommended before applying treatments."
                }
            }
        ]

    def forward_chain(self, facts: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes forward chaining inference engine.
        Matches working memory facts against production rules.
        """
        fired_rules = []
        deductions = {}

        for rule in self.rules:
            try:
                if rule["condition"](facts):
                    fired_rules.append(rule["id"])
                    deductions.update(rule["conclusion"])
            except Exception:
                continue

        disease_key = facts.get("class_name", "")
        disease_profile = self.knowledge_base.get(disease_key, {})
        treatment_profile = self.treatment_base.get(disease_key, {})

        return {
            "facts": facts,
            "fired_rules": fired_rules,
            "inferred_advisory": deductions,
            "disease_profile": disease_profile,
            "treatment_profile": treatment_profile
        }
