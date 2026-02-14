# ==============================
# Backend: Rule-Based Expert System
# ==============================

class Rule:
    def __init__(self, conditions, conclusion):
        """
        conditions: list of facts required
        conclusion: fact inferred if conditions are met
        """
        self.conditions = conditions
        self.conclusion = conclusion

    def match_score(self, facts):
        """
        Calculate the percentage of conditions met by the given facts.
        Returns: float (0.0 to 1.0)
        """
        if not self.conditions:
            return 0.0
        
        matched_count = sum(1 for condition in self.conditions if condition in facts)
        return matched_count / len(self.conditions)


class ExpertSystem:
    def __init__(self):
        self.facts = set()          # Known facts
        self.rules = []             # Rule base
        self.inference_log = []     # Reasoning steps

    def add_fact(self, fact):
        """Add a new fact"""
        self.facts.add(fact)

    def add_rule(self, rule):
        """Add a new rule"""
        self.rules.append(rule)

    def forward_chaining(self):
        """
        Strict forward chaining: Identifies facts that are 100% matched.
        Used for inferring intermediate symptoms (e.g., coughing -> respiratory_symptoms).
        """
        self.inference_log = []
        new_fact_added = True

        while new_fact_added:
            new_fact_added = False
            for rule in self.rules:
                # Standard strict matching for intermediate facts
                if all(condition in self.facts for condition in rule.conditions):
                    if rule.conclusion not in self.facts:
                        self.facts.add(rule.conclusion)
                        self.inference_log.append(
                            f"Strict Rule Applied: IF {rule.conditions} THEN {rule.conclusion}"
                        )
                        new_fact_added = True

    def diagnose(self, threshold=0.3):
        """
        Probabilistic diagnosis: Returns list of possible diagnoses with confidence scores.
        Only returns conclusions that are NOT already facts (to distinguish final diagnoses).
        """
        diagnoses = []
        
        # We only want to score "leaf" rules that lead to a named disease or condition,
        # not intermediate symptom groups (like "respiratory_symptoms").
        # Simple heuristic: If the conclusion is NOT used as a condition in any other rule, it's likely a diagnosis.
        # However, looking at the rules, "flu", "cold", etc. are final.
        # Better approach: Score ALL rules, but filter out those that are already facts.
        
        for rule in self.rules:
            # Skip if conclusion is already a known fact (e.g. intermediate symptoms like "respiratory_symptoms")
            # implicitly handled by the logic below? No, we might want to see "Flu" even if not 100% matched.
             
            score = rule.match_score(self.facts)
            
            if score >= threshold:
                diagnoses.append({
                    "diagnosis": rule.conclusion,
                    "confidence": score * 100,
                    "conditions": rule.conditions,
                    "matched": [c for c in rule.conditions if c in self.facts],
                    "missing": [c for c in rule.conditions if c not in self.facts]
                })
        
        # Determine strict facts vs potential diagnoses
        # We filter out intermediate "grouping" rules if they are already fully satisfied facts
        # But for diseases, we want to see them even if partial.
        
        # Let's refine: Filter out recommendations for now, just focus on diseases
        disease_diagnoses = [
            d for d in diagnoses 
            if not d['diagnosis'].startswith("Recommendation:") 
            and d['diagnosis'] not in ["respiratory_symptoms", "gastro_symptoms"] # Exclude intermediate groups
        ]
        
        # Sort by confidence (descending)
        disease_diagnoses.sort(key=lambda x: x['confidence'], reverse=True)
        
        return disease_diagnoses

    def get_recommendations(self, diagnosed_diseases):
        """
        Get recommendations for the top diagnosed diseases.
        """
        recommendations = []
        for rule in self.rules:
            if rule.conclusion.startswith("Recommendation:"):
                # Check if the condition (disease) for this recommendation is in our diagnosed list
                # The condition for a recommendation rule is usually just [disease_name]
                if any(d['diagnosis'] in rule.conditions for d in diagnosed_diseases):
                     recommendations.append(rule.conclusion)
        return list(set(recommendations)) # Deduplicate

    def reset(self):
        """Clear facts and inference log"""
        self.facts = set()
        self.inference_log = []

# ==============================
# Define Knowledge Base (Rules)
# ==============================

def create_medical_expert_system():
    es = ExpertSystem()

    # --- RULES (Relaxed Logic) ---

    # 1. Respiratory Issues
    # Level 1: Symptom Grouping (Any one is enough to flag the group)
    es.add_rule(Rule(["cough"], "respiratory_symptoms"))
    es.add_rule(Rule(["sneezing"], "respiratory_symptoms"))
    es.add_rule(Rule(["runny_nose"], "respiratory_symptoms"))
    es.add_rule(Rule(["shortness_of_breath"], "respiratory_symptoms"))
    es.add_rule(Rule(["wheezing"], "respiratory_symptoms"))
    es.add_rule(Rule(["sore_throat"], "respiratory_symptoms"))

    # Level 2: Diagnosis (Flexible combinations)
    # Flu: Needs respiratory symptoms + fever + body pain OR sore throat
    es.add_rule(Rule(["respiratory_symptoms", "fever", "body_pain"], "flu"))
    es.add_rule(Rule(["respiratory_symptoms", "fever", "sore_throat"], "flu"))
    es.add_rule(Rule(["respiratory_symptoms", "fever", "headache"], "flu")) # Common variant
    
    # Common Cold: Respiratory + no high fever usually
    es.add_rule(Rule(["respiratory_symptoms", "sneezing", "runny_nose"], "cold"))

    # Pneumonia: Respiratory + fever + chest pain/phlegm
    es.add_rule(Rule(["respiratory_symptoms", "fever", "chest_pain"], "pneumonia"))
    es.add_rule(Rule(["respiratory_symptoms", "fever", "phlegm"], "pneumonia"))
    
    # Allergy: Respiratory + itchy eyes (distinctive)
    es.add_rule(Rule(["respiratory_symptoms", "itchy_eyes"], "allergy"))
    es.add_rule(Rule(["sneezing", "itchy_eyes"], "allergy"))

    # Asthma: Wheezing is a strong indicator
    es.add_rule(Rule(["wheezing"], "asthma"))
    es.add_rule(Rule(["shortness_of_breath", "chest_pain"], "asthma"))

    # 2. Digestive Issues
    # Level 1: Symptom Grouping
    es.add_rule(Rule(["nausea"], "gastro_symptoms"))
    es.add_rule(Rule(["vomiting"], "gastro_symptoms"))
    es.add_rule(Rule(["diarrhea"], "gastro_symptoms"))
    es.add_rule(Rule(["abdominal_pain"], "gastro_symptoms"))
    es.add_rule(Rule(["bloating"], "gastro_symptoms"))
    es.add_rule(Rule(["heartburn"], "gastro_symptoms"))

    # Level 2: Diagnosis
    # Food Poisoning: Gastro + sudden onset/fever
    es.add_rule(Rule(["gastro_symptoms", "fever", "nausea"], "food_poisoning"))
    es.add_rule(Rule(["gastro_symptoms", "vomiting", "abdominal_pain"], "food_poisoning"))
    
    # Gastroenteritis: Gastro + dehydration/diarrhea
    es.add_rule(Rule(["gastro_symptoms", "dehydration"], "gastroenteritis"))
    es.add_rule(Rule(["diarrhea", "vomiting"], "gastroenteritis"))
    
    # Acid Reflux: Heartburn is key
    es.add_rule(Rule(["heartburn"], "acid_reflux"))
    es.add_rule(Rule(["bloating", "abdominal_pain"], "acid_reflux")) # Potential indicator

    # 3. Viral / Systemic Infections
    # Dengue: Fever + Rash + Joint Pain/Headache
    es.add_rule(Rule(["fever", "rash", "joint_pain"], "dengue"))
    es.add_rule(Rule(["fever", "headache", "joint_pain"], "dengue"))
    
    # Malaria: Fever + Chills + Sweating
    es.add_rule(Rule(["fever", "chills"], "malaria"))
    es.add_rule(Rule(["fever", "sweating"], "malaria"))
    
    # Measles: Fever + Rash + Cough/Red Eyes
    es.add_rule(Rule(["fever", "rash", "cough"], "measles"))
    es.add_rule(Rule(["fever", "rash", "red_eyes"], "measles"))
    
    # Mononucleosis: Fever + Swollen Glands + Fatigue
    es.add_rule(Rule(["fever", "swollen_glands"], "mononucleosis"))
    es.add_rule(Rule(["fatigue", "swollen_glands"], "mononucleosis"))

    # 4. Neurological / General
    # Migraine: Headache + Light Sensitivity/Nausea
    es.add_rule(Rule(["headache", "sensitivity_to_light"], "migraine"))
    es.add_rule(Rule(["headache", "nausea"], "migraine"))
    
    # Meningitis: Fever + Headache + Stiff Neck (Classic triad)
    es.add_rule(Rule(["fever", "headache", "stiff_neck"], "meningitis"))
    es.add_rule(Rule(["fever", "stiff_neck"], "meningitis")) # Close enough for warning

    # --- RECOMMENDATIONS (Forward Chaining to Action) ---
    
    es.add_rule(Rule(["flu"], "Recommendation: Rest, drink fluids, take antivirals if prescribed."))
    es.add_rule(Rule(["cold"], "Recommendation: Rest, hydration, over-the-counter cold meds."))
    es.add_rule(Rule(["allergy"], "Recommendation: Avoid allergens, consider antihistamines."))
    es.add_rule(Rule(["pneumonia"], "Recommendation: See a doctor immediately! Antibiotics may be needed."))
    es.add_rule(Rule(["asthma"], "Recommendation: Use inhaler if prescribed, avoid triggers."))
    
    es.add_rule(Rule(["food_poisoning"], "Recommendation: Stay hydrated, rest, avoid solid foods initially."))
    es.add_rule(Rule(["gastroenteritis"], "Recommendation: Oral rehydration salts, rest."))
    es.add_rule(Rule(["acid_reflux"], "Recommendation: Avoid spicy foods, don't lie down after eating."))
    
    es.add_rule(Rule(["dengue"], "Recommendation: Monitor platelets, hydration, no aspirin! See a doctor."))
    es.add_rule(Rule(["malaria"], "Recommendation: Seek immediate medical attention for antimalarial treatment."))
    es.add_rule(Rule(["mononucleosis"], "Recommendation: Rest, fluids, avoid strenuous activity."))
    es.add_rule(Rule(["measles"], "Recommendation: Isolate patient, vitamin A, supportive care."))
    
    es.add_rule(Rule(["migraine"], "Recommendation: Rest in a dark room, pain relief."))
    es.add_rule(Rule(["meningitis"], "Recommendation: EMERGENCY! Hospital immediately."))

    return es
