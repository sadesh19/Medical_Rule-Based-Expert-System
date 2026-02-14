import unittest
from expert_system_backend import ExpertSystem, Rule, create_medical_expert_system

class TestExpertSystem(unittest.TestCase):
    def setUp(self):
        self.es = ExpertSystem()

    def test_add_fact(self):
        self.es.add_fact("fever")
        self.assertIn("fever", self.es.facts)

    def test_add_rule(self):
        rule = Rule(["fever"], "sick")
        self.es.add_rule(rule)
        self.assertIn(rule, self.es.rules)

    def test_reasoning_logic(self):
        # Rule: IF fever THEN sick
        self.es.add_rule(Rule(["fever"], "sick"))
        self.es.add_fact("fever")
        self.es.forward_chaining()
        self.assertIn("sick", self.es.facts)
        self.assertTrue(any("sick" in step for step in self.es.inference_log))

    def test_multistep_inference(self):
        # Rule 1: IF A THEN B
        # Rule 2: IF B THEN C
        self.es.add_rule(Rule(["A"], "B"))
        self.es.add_rule(Rule(["B"], "C"))
        
        self.es.add_fact("A")
        self.es.forward_chaining()
        
        self.assertIn("B", self.es.facts)
        self.assertIn("C", self.es.facts)
        
        # Check order of inference in logs
        log_str = "\n".join(self.es.inference_log)
        self.assertLess(log_str.find("THEN B"), log_str.find("THEN C"))

    def test_reset(self):
        self.es.add_fact("fever")
        self.es.reset()
        self.assertEqual(len(self.es.facts), 0)
        self.assertEqual(len(self.es.inference_log), 0)

class TestExpertSystemExtended(unittest.TestCase):
    def setUp(self):
        # Create an instance with the expanded rules
        self.es = create_medical_expert_system()

    def test_flu_chain(self):
        # cough, sneezing, runny_nose -> respiratory_symptoms
        # respiratory_symptoms + sore_throat + fever -> flu
        # flu -> specific recommendation
        symptoms = ["cough", "sneezing", "runny_nose", "sore_throat", "fever"]
        for s in symptoms:
            self.es.add_fact(s)
        
        self.es.forward_chaining()
        
        self.assertIn("respiratory_symptoms", self.es.facts)
        self.assertIn("flu", self.es.facts)
        # Check for any recommendation containing "antivirals"
        self.assertTrue(any("Recommendation" in f and "antivirals" in f for f in self.es.facts))

    def test_pneumonia_chain(self):
        # cough, shortness_of_breath, chest_pain -> respiratory_symptoms
        # respiratory_symptoms + fever + phlegm -> pneumonia
        # pneumonia -> recommendation
        symptoms = ["cough", "shortness_of_breath", "chest_pain", "fever", "phlegm"]
        for s in symptoms:
            self.es.add_fact(s)
            
        self.es.forward_chaining()
        
        self.assertIn("respiratory_symptoms", self.es.facts)
        self.assertIn("pneumonia", self.es.facts)
        self.assertTrue(any("EMERGENCY" not in f and "See a doctor" in f for f in self.es.facts))

    def test_meningitis_emergency(self):
        # fever, headache, stiff_neck -> meningitis
        # meningitis -> EMERGENCY recommendation
        symptoms = ["fever", "headache", "stiff_neck"]
        for s in symptoms:
            self.es.add_fact(s)
            
        self.es.forward_chaining()
        
        self.assertIn("meningitis", self.es.facts)
        self.assertTrue(any("EMERGENCY" in f for f in self.es.facts))

    def test_unknown_condition(self):
        # Random symptoms that don't match a full rule
        symptoms = ["fever", "sneezing"] # Missing enough for flu or others
        for s in symptoms:
            self.es.add_fact(s)
            
        self.es.forward_chaining()
        
        # Should NOT infer complex diseases
        self.assertNotIn("flu", self.es.facts)
        self.assertNotIn("pneumonia", self.es.facts)

class TestExpertSystemRelaxed(unittest.TestCase):
    def setUp(self):
        self.es = create_medical_expert_system()

    def test_gastro_partial_match(self):
        # User's case: Bloating + Headache + Dehydration
        # Should trigger: 
        # 1. bloating -> gastro_symptoms
        # 2. gastro_symptoms + dehydration -> gastroenteritis
        
        symptoms = ["bloating", "headache", "dehydration"]
        for s in symptoms:
            self.es.add_fact(s)
            
        self.es.forward_chaining()
        
        self.assertIn("gastro_symptoms", self.es.facts)
        self.assertIn("gastroenteritis", self.es.facts)
        self.assertTrue(any("Oral rehydration" in f for f in self.es.facts))

    def test_flu_flexible_match(self):
        # Case A: Respiratory + Fever + Body Pain
        self.es.reset()
        for s in ["cough", "fever", "body_pain"]:
            self.es.add_fact(s)
        self.es.forward_chaining()
        self.assertIn("flu", self.es.facts)

        # Case B: Respiratory + Fever + Sore Throat
        self.es.reset()
        for s in ["runny_nose", "fever", "sore_throat"]:
            self.es.add_fact(s)
        self.es.forward_chaining()
        self.assertIn("flu", self.es.facts)

    def test_food_poisoning_flexible(self):
        # Case: Vomiting + Abdominal Pain + Gastro (inferred)
        self.es.reset()
        for s in ["vomiting", "abdominal_pain"]:
            self.es.add_fact(s)
        self.es.forward_chaining()
        
        self.assertIn("gastro_symptoms", self.es.facts) # active via vomiting
        self.assertIn("food_poisoning", self.es.facts)

class TestProbabilisticDiagnosis(unittest.TestCase):
    def setUp(self):
        # Use the actual factory function to get the real rules
        self.es = create_medical_expert_system()

    def test_partial_match_flu(self):
        self.es.reset()
        # Flu rules: 
        # ["respiratory_symptoms", "fever", "body_pain"] -> flu
        # ["respiratory_symptoms", "fever", "sore_throat"] -> flu
        # ["respiratory_symptoms", "fever", "headache"] -> flu
        
        # Add symptoms for a partial match (missing one component)
        # Note: respiratory_symptoms is inferred from cough
        self.es.add_fact("cough") 
        self.es.add_fact("fever")
        # Missing: body_pain, sore_throat, or headache
        
        self.es.forward_chaining() # separate strict inference
        diagnoses = self.es.diagnose(threshold=0.1)
        
        # We expect "flu" to appear with ~66% confidence (2/3 conditions met: respiratory_symptoms + fever)
        flu_diagnosis = next((d for d in diagnoses if d['diagnosis'] == "flu"), None)
        
        self.assertIsNotNone(flu_diagnosis, "Flu should be diagnosed even with partial symptoms")
        self.assertAlmostEqual(flu_diagnosis['confidence'], 66.66666666, delta=1.0)
        # print(f"\nTest 1 (Partial Flu): {flu_diagnosis['diagnosis']} - {flu_diagnosis['confidence']:.2f}%")

    def test_perfect_match_malaria(self):
        self.es.reset()
        # Malaria: ["fever", "chills"] or ["fever", "sweating"]
        self.es.add_fact("fever")
        self.es.add_fact("chills")
        
        self.es.forward_chaining()
        diagnoses = self.es.diagnose()
        
        malaria_diagnosis = next((d for d in diagnoses if d['diagnosis'] == "malaria"), None)
        self.assertIsNotNone(malaria_diagnosis)
        self.assertEqual(malaria_diagnosis['confidence'], 100.0)
        # print(f"Test 2 (Perfect Malaria): {malaria_diagnosis['diagnosis']} - {malaria_diagnosis['confidence']:.2f}%")

    def test_low_match_ignored(self):
        self.es.reset()
        # Just fever. Should match 1/3 for Flu (33%) but maybe 1/2 for Malaria (50%)
        self.es.add_fact("fever")
        
        self.es.forward_chaining()
        diagnoses = self.es.diagnose(threshold=0.6) # High threshold
        
        # Malaria (50%) and Flu (33%) should be filtered out
        self.assertEqual(len(diagnoses), 0, "Should have no diagnoses above 60% with just fever")
        # print("Test 3 (Low Match Filtered): Passed")

if __name__ == '__main__':
    unittest.main()
