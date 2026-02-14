import tkinter as tk
from expert_system_backend import create_medical_expert_system


# Create Expert System instance from backend
es = create_medical_expert_system()

class ExpertGUI:
    def __init__(self, master):
        self.master = master
        master.title("Medical Expert System")
        master.geometry("700x550")
        master.config(bg="#f0f2f5")

        # Frame for symptom selection
        self.symptom_frame = tk.LabelFrame(master, text="Select Your Symptoms",
                                           font=("Helvetica", 14, "bold"), bg="#f0f2f5")
        self.symptom_frame.pack(padx=15, pady=10, fill="both", expand=False)

        # Scrollable frame for symptoms
        self.canvas = tk.Canvas(self.symptom_frame, bg="#f0f2f5", height=200)
        self.scrollbar = tk.Scrollbar(self.symptom_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg="#f0f2f5")

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Symptoms list
        # Symptoms list
        self.symptoms = sorted([
            "fever", "cough", "runny_nose", "sneezing", "sore_throat",
            "shortness_of_breath", "chest_pain", "phlegm", "wheezing",
            "nausea", "vomiting", "diarrhea", "abdominal_pain", "bloating",
            "heartburn", "rash", "joint_pain", "chills", "sweating",
            "headache", "swollen_glands", "fatigue", "red_eyes",
            "sensitivity_to_light", "stiff_neck", "itchy_eyes", "dehydration"
        ])

        # Create checkbuttons
        self.vars = {}
        for symptom in self.symptoms:
            var = tk.IntVar()
            cb = tk.Checkbutton(self.scrollable_frame, text=symptom.replace("_", " ").title(),
                                variable=var, font=("Helvetica", 12), bg="#f0f2f5")
            cb.pack(anchor="w", pady=2)
            self.vars[symptom] = var

        # Diagnose button
        self.submit_btn = tk.Button(master, text="Diagnose", command=self.run_system,
                                    bg="#4CAF50", fg="white", font=("Helvetica", 14, "bold"),
                                    activebackground="#45a049", padx=10, pady=5)
        self.submit_btn.pack(pady=10)

        # Results frame
        self.result_frame = tk.LabelFrame(master, text="Diagnosis & Reasoning",
                                          font=("Helvetica", 14, "bold"), bg="#f0f2f5")
        self.result_frame.pack(padx=15, pady=10, fill="both", expand=True)

        # Scrollable text area
        self.result_text = tk.Text(self.result_frame, wrap="word", font=("Helvetica", 12), bg="#ffffff")
        self.result_text.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        self.result_scrollbar = tk.Scrollbar(self.result_frame, command=self.result_text.yview)
        self.result_scrollbar.pack(side="right", fill="y")
        self.result_text.config(yscrollcommand=self.result_scrollbar.set)

    def run_system(self):
        # Reset backend facts and inference log
        es.reset()

        # Add selected symptoms
        for symptom, var in self.vars.items():
            if var.get() == 1:
                es.add_fact(symptom)

        # Run forward chaining for intermediate facts (like "respiratory_symptoms")
        es.forward_chaining()

        # Run probabilistic diagnosis
        diagnoses = es.diagnose(threshold=0.2) # lower threshold to show possibilities

        # Display results
        self.result_text.delete("1.0", tk.END)
        
        if not diagnoses:
            self.result_text.insert(tk.END, "No specific diagnosis found based on symptoms.\n")
            self.result_text.insert(tk.END, "Please select more symptoms or consult a doctor.\n")
        else:
            self.result_text.insert(tk.END, "=== Probabilistic Diagnosis ===\n\n", "header")
            
            for d in diagnoses:
                conf = d['confidence']
                name = d['diagnosis'].replace('_', ' ').title()
                
                # Color code based on confidence
                tag = "high" if conf > 75 else "med" if conf > 40 else "low"
                
                self.result_text.insert(tk.END, f"{name}: {conf:.1f}%\n", tag)
                
                # Show missing symptoms if confidence is high but not 100%
                if 50 < conf < 100 and d['missing']:
                    missing_str = ", ".join([str(m).replace('_', ' ') for m in d['missing']])
                    self.result_text.insert(tk.END, f"  (Missing: {missing_str})\n", "small")

            # Get recommendations for top diagnoses
            top_diagnoses = [d for d in diagnoses if d['confidence'] > 40]
            recommendations = es.get_recommendations(top_diagnoses)
            
            if recommendations:
                self.result_text.insert(tk.END, "\n=== Recommendations ===\n\n", "header")
                for rec in recommendations:
                    self.result_text.insert(tk.END, f"- {rec}\n")

        self.result_text.insert(tk.END, "\n=== Reasoning Path (Inference Log) ===\n\n", "header")
        for step in es.inference_log:
            self.result_text.insert(tk.END, f"{step}\n")

        # Configure tags for styling
        self.result_text.tag_config("header", font=("Helvetica", 12, "bold", "underline"))
        self.result_text.tag_config("high", foreground="red", font=("Helvetica", 12, "bold"))
        self.result_text.tag_config("med", foreground="orange")
        self.result_text.tag_config("low", foreground="gray")
        self.result_text.tag_config("small", font=("Helvetica", 10, "italic"), foreground="#555")

# Run the GUI
root = tk.Tk()
app = ExpertGUI(root)
root.mainloop()
