"""Builds the healthcare knowledge graph used in Task B.

The graph was written from general clinical knowledge (common essential
medicines, chronic conditions, symptoms, anatomy and tests, plus the
well-known look-alike/sound-alike drug-name pairs from the ISMP list),
independently of the evaluation sentences. It deliberately contains
entities that never appear in the evaluation set, and the evaluation set
deliberately contains entities that are NOT in the graph.

Node attributes
    type     : Drug | Disease | Symptom | BodyPart | Test | DrugClass
    labels   : {"en": [...], "es": [...]}  preferred label first
    aliases  : abbreviations / brand names (language independent)
Relationship types (6)
    TREATS (Drug -> Disease/Symptom), SYMPTOM_OF (Symptom -> Disease),
    AFFECTS (Disease -> BodyPart), PART_OF (BodyPart -> BodyPart),
    IS_A (Drug -> DrugClass), DIAGNOSED_BY (Disease -> Test)

    python kg/build_kg.py      # writes data/kg/healthcare_kg.json (+ .graphml, .png)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(os.path.dirname(HERE), "data", "kg")

# id: (type, en labels, es labels, aliases)
NODES = {
    # ---- drugs ------------------------------------------------------------
    "metformin":     ("Drug", ["metformin"], ["metformina"], ["Glucophage"]),
    "insulin":       ("Drug", ["insulin"], ["insulina"], []),
    "lisinopril":    ("Drug", ["lisinopril"], ["lisinopril"], ["Zestril"]),
    "amlodipine":    ("Drug", ["amlodipine"], ["amlodipino"], ["Norvasc"]),
    "atorvastatin":  ("Drug", ["atorvastatin"], ["atorvastatina"], ["Lipitor"]),
    "paracetamol":   ("Drug", ["paracetamol", "acetaminophen"], ["paracetamol"], ["Tylenol", "APAP"]),
    "ibuprofen":     ("Drug", ["ibuprofen"], ["ibuprofeno"], ["Advil", "Motrin"]),
    "aspirin":       ("Drug", ["aspirin"], ["aspirina"], ["ASA"]),
    "amoxicillin":   ("Drug", ["amoxicillin"], ["amoxicilina"], ["Amoxil"]),
    "azithromycin":  ("Drug", ["azithromycin"], ["azitromicina"], ["Zithromax"]),
    "celecoxib":     ("Drug", ["celecoxib"], ["celecoxib"], ["Celebrex"]),
    "citalopram":    ("Drug", ["citalopram"], ["citalopram"], ["Celexa"]),
    "fosphenytoin":  ("Drug", ["fosphenytoin"], ["fosfenitoína"], ["Cerebyx"]),
    "lamotrigine":   ("Drug", ["lamotrigine"], ["lamotrigina"], ["Lamictal"]),
    "terbinafine":   ("Drug", ["terbinafine"], ["terbinafina"], ["Lamisil"]),
    "hydroxyzine":   ("Drug", ["hydroxyzine"], ["hidroxicina"], ["Atarax"]),
    "hydralazine":   ("Drug", ["hydralazine"], ["hidralazina"], ["Apresoline"]),
    "cetirizine":    ("Drug", ["cetirizine"], ["cetirizina"], ["Zyrtec"]),
    "alprazolam":    ("Drug", ["alprazolam"], ["alprazolam"], ["Xanax"]),
    "ranitidine":    ("Drug", ["ranitidine"], ["ranitidina"], ["Zantac"]),
    "omeprazole":    ("Drug", ["omeprazole"], ["omeprazol"], ["Prilosec"]),
    "salbutamol":    ("Drug", ["salbutamol", "albuterol"], ["salbutamol"], ["Ventolin"]),
    "warfarin":      ("Drug", ["warfarin"], ["warfarina"], ["Coumadin"]),
    "sumatriptan":   ("Drug", ["sumatriptan"], ["sumatriptán"], ["Imitrex"]),
    # ---- drug classes -----------------------------------------------------
    "nsaid":         ("DrugClass", ["NSAID", "anti-inflammatory"], ["antiinflamatorio"], ["NSAIDs", "AINE"]),
    "antibiotic":    ("DrugClass", ["antibiotic"], ["antibiótico"], []),
    "antihypertensive": ("DrugClass", ["antihypertensive"], ["antihipertensivo"], []),
    "antidepressant": ("DrugClass", ["antidepressant"], ["antidepresivo"], ["SSRI"]),
    "anticonvulsant": ("DrugClass", ["anticonvulsant", "antiepileptic"], ["anticonvulsivo"], []),
    "antihistamine": ("DrugClass", ["antihistamine"], ["antihistamínico"], []),
    "statin":        ("DrugClass", ["statin"], ["estatina"], []),
    "analgesic":     ("DrugClass", ["analgesic", "painkiller"], ["analgésico"], []),
    # ---- diseases ---------------------------------------------------------
    "diabetes":      ("Disease", ["diabetes", "diabetes mellitus"], ["diabetes"], ["DM", "T2DM"]),
    "hypertension":  ("Disease", ["hypertension", "high blood pressure"], ["hipertensión", "presión alta"], ["HTN"]),
    "hypercholesterolemia": ("Disease", ["hypercholesterolemia", "high cholesterol"], ["colesterol alto", "hipercolesterolemia"], []),
    "arthritis":     ("Disease", ["arthritis", "osteoarthritis"], ["artritis", "artrosis"], ["OA"]),
    "depression":    ("Disease", ["depression"], ["depresión"], ["MDD"]),
    "epilepsy":      ("Disease", ["epilepsy", "seizures", "seizure"], ["epilepsia", "convulsiones"], []),
    "anxiety":       ("Disease", ["anxiety", "panic disorder"], ["ansiedad"], ["GAD"]),
    "allergy":       ("Disease", ["allergy", "allergies", "hay fever"], ["alergia", "alergias"], []),
    "fungal_infection": ("Disease", ["fungal infection", "onychomycosis", "athlete's foot"], ["infección por hongos", "onicomicosis"], []),
    "gerd":          ("Disease", ["acid reflux", "reflux", "ulcer"], ["reflujo", "úlcera"], ["GERD"]),
    "asthma":        ("Disease", ["asthma"], ["asma"], []),
    "pneumonia":     ("Disease", ["pneumonia"], ["neumonía"], []),
    "bacterial_infection": ("Disease", ["infection", "bacterial infection"], ["infección"], []),
    "migraine":      ("Disease", ["migraine"], ["migraña"], []),
    "myocardial_infarction": ("Disease", ["myocardial infarction", "heart attack"], ["infarto"], ["MI", "AMI"]),
    "atrial_fibrillation": ("Disease", ["atrial fibrillation"], ["fibrilación auricular"], ["AFib", "AF"]),
    "crohns":        ("Disease", ["crohn's disease", "crohn's", "ileitis"], ["enfermedad de crohn"], []),
    "pelvic_fracture": ("Disease", ["pelvic fracture", "fracture"], ["fractura"], []),
    "bph":           ("Disease", ["benign prostatic hyperplasia", "enlarged prostate"], ["hiperplasia prostática"], ["BPH"]),
    # ---- symptoms ---------------------------------------------------------
    "fever":         ("Symptom", ["fever"], ["fiebre"], []),
    "headache":      ("Symptom", ["headache"], ["dolor de cabeza", "cefalea"], []),
    "pain":          ("Symptom", ["pain"], ["dolor"], []),
    "cough":         ("Symptom", ["cough"], ["tos"], []),
    "chest_pain":    ("Symptom", ["chest pain"], ["dolor torácico", "dolor de pecho"], []),
    "joint_pain":    ("Symptom", ["joint pain", "stiffness"], ["dolor articular"], []),
    "itching":       ("Symptom", ["itching", "pruritus", "rash"], ["picazón", "prurito"], []),
    "wheezing":      ("Symptom", ["wheezing", "shortness of breath"], ["sibilancias", "falta de aire"], []),
    "fatigue":       ("Symptom", ["fatigue", "tiredness"], ["fatiga", "cansancio"], []),
    "heartburn":     ("Symptom", ["heartburn"], ["acidez"], []),
    "thirst":        ("Symptom", ["thirst", "frequent urination"], ["sed"], []),
    "palpitations":  ("Symptom", ["palpitations"], ["palpitaciones"], []),
    "urinary_symptoms": ("Symptom", ["urinary retention", "weak urine stream"], ["retención urinaria"], []),
    "bleeding":      ("Symptom", ["bleeding"], ["sangrado", "hemorragia"], []),
    # ---- body parts -------------------------------------------------------
    "heart":         ("BodyPart", ["heart"], ["corazón"], []),
    "lungs":         ("BodyPart", ["lungs", "lung"], ["pulmones", "pulmón"], []),
    "stomach":       ("BodyPart", ["stomach"], ["estómago"], []),
    "joints":        ("BodyPart", ["joints", "joint", "knee"], ["articulaciones", "rodilla"], []),
    "brain":         ("BodyPart", ["brain"], ["cerebro"], []),
    "pancreas":      ("BodyPart", ["pancreas"], ["páncreas"], []),
    "small_intestine": ("BodyPart", ["small intestine", "bowel", "intestine"], ["intestino delgado", "intestino"], []),
    "ileum":         ("BodyPart", ["ileum"], ["íleon"], []),
    "pelvis":        ("BodyPart", ["pelvis", "hip bone", "pelvic"], ["pelvis"], []),
    "ilium":         ("BodyPart", ["ilium"], ["ilion"], []),
    "prostate":      ("BodyPart", ["prostate"], ["próstata"], []),
    "skin":          ("BodyPart", ["skin", "nails", "toenail"], ["piel", "uñas"], []),
    "blood_vessels": ("BodyPart", ["arteries", "blood vessels"], ["arterias"], []),
    # ---- tests ------------------------------------------------------------
    "hba1c":         ("Test", ["HbA1c", "glycated hemoglobin", "blood sugar"], ["hemoglobina glicosilada", "glucosa"], ["A1C"]),
    "ecg":           ("Test", ["electrocardiogram"], ["electrocardiograma"], ["ECG", "EKG"]),
    "chest_xray":    ("Test", ["chest x-ray", "x-ray"], ["radiografía de tórax", "radiografía"], ["CXR"]),
    "lipid_panel":   ("Test", ["lipid panel", "cholesterol test"], ["perfil lipídico"], []),
    "blood_pressure_test": ("Test", ["blood pressure"], ["presión arterial"], ["BP"]),
    "colonoscopy":   ("Test", ["colonoscopy", "biopsy"], ["colonoscopia", "biopsia"], []),
    "psa_test":      ("Test", ["PSA test"], ["antígeno prostático"], ["PSA"]),
}

EDGES = [
    # TREATS
    ("metformin", "TREATS", "diabetes"), ("insulin", "TREATS", "diabetes"),
    ("lisinopril", "TREATS", "hypertension"), ("amlodipine", "TREATS", "hypertension"),
    ("hydralazine", "TREATS", "hypertension"), ("atorvastatin", "TREATS", "hypercholesterolemia"),
    ("paracetamol", "TREATS", "fever"), ("paracetamol", "TREATS", "headache"), ("paracetamol", "TREATS", "pain"),
    ("ibuprofen", "TREATS", "pain"), ("ibuprofen", "TREATS", "fever"), ("ibuprofen", "TREATS", "arthritis"),
    ("aspirin", "TREATS", "myocardial_infarction"), ("aspirin", "TREATS", "pain"),
    ("amoxicillin", "TREATS", "pneumonia"), ("amoxicillin", "TREATS", "bacterial_infection"),
    ("azithromycin", "TREATS", "pneumonia"), ("azithromycin", "TREATS", "bacterial_infection"),
    ("celecoxib", "TREATS", "arthritis"), ("celecoxib", "TREATS", "joint_pain"),
    ("citalopram", "TREATS", "depression"), ("citalopram", "TREATS", "anxiety"),
    ("fosphenytoin", "TREATS", "epilepsy"), ("lamotrigine", "TREATS", "epilepsy"),
    ("terbinafine", "TREATS", "fungal_infection"), ("hydroxyzine", "TREATS", "itching"),
    ("hydroxyzine", "TREATS", "anxiety"), ("cetirizine", "TREATS", "allergy"), ("cetirizine", "TREATS", "itching"),
    ("alprazolam", "TREATS", "anxiety"), ("ranitidine", "TREATS", "gerd"), ("ranitidine", "TREATS", "heartburn"),
    ("omeprazole", "TREATS", "gerd"), ("omeprazole", "TREATS", "heartburn"),
    ("salbutamol", "TREATS", "asthma"), ("salbutamol", "TREATS", "wheezing"),
    ("warfarin", "TREATS", "atrial_fibrillation"), ("sumatriptan", "TREATS", "migraine"),
    # SYMPTOM_OF
    ("thirst", "SYMPTOM_OF", "diabetes"), ("fatigue", "SYMPTOM_OF", "diabetes"),
    ("headache", "SYMPTOM_OF", "hypertension"), ("headache", "SYMPTOM_OF", "migraine"),
    ("joint_pain", "SYMPTOM_OF", "arthritis"), ("fatigue", "SYMPTOM_OF", "depression"),
    ("itching", "SYMPTOM_OF", "allergy"), ("itching", "SYMPTOM_OF", "fungal_infection"),
    ("heartburn", "SYMPTOM_OF", "gerd"), ("wheezing", "SYMPTOM_OF", "asthma"),
    ("cough", "SYMPTOM_OF", "asthma"), ("cough", "SYMPTOM_OF", "pneumonia"),
    ("fever", "SYMPTOM_OF", "pneumonia"), ("fever", "SYMPTOM_OF", "bacterial_infection"),
    ("chest_pain", "SYMPTOM_OF", "myocardial_infarction"), ("palpitations", "SYMPTOM_OF", "atrial_fibrillation"),
    ("pain", "SYMPTOM_OF", "pelvic_fracture"), ("pain", "SYMPTOM_OF", "crohns"),
    ("urinary_symptoms", "SYMPTOM_OF", "bph"), ("bleeding", "SYMPTOM_OF", "crohns"),
    ("fatigue", "SYMPTOM_OF", "anxiety"),
    # AFFECTS
    ("diabetes", "AFFECTS", "pancreas"), ("hypertension", "AFFECTS", "heart"),
    ("hypertension", "AFFECTS", "blood_vessels"), ("hypercholesterolemia", "AFFECTS", "blood_vessels"),
    ("myocardial_infarction", "AFFECTS", "heart"), ("atrial_fibrillation", "AFFECTS", "heart"),
    ("arthritis", "AFFECTS", "joints"), ("asthma", "AFFECTS", "lungs"), ("pneumonia", "AFFECTS", "lungs"),
    ("gerd", "AFFECTS", "stomach"), ("epilepsy", "AFFECTS", "brain"), ("migraine", "AFFECTS", "brain"),
    ("depression", "AFFECTS", "brain"), ("fungal_infection", "AFFECTS", "skin"),
    ("crohns", "AFFECTS", "ileum"), ("crohns", "AFFECTS", "small_intestine"),
    ("pelvic_fracture", "AFFECTS", "ilium"), ("pelvic_fracture", "AFFECTS", "pelvis"),
    ("bph", "AFFECTS", "prostate"), ("allergy", "AFFECTS", "skin"),
    # PART_OF
    ("ileum", "PART_OF", "small_intestine"), ("ilium", "PART_OF", "pelvis"),
    # IS_A
    ("ibuprofen", "IS_A", "nsaid"), ("celecoxib", "IS_A", "nsaid"), ("aspirin", "IS_A", "nsaid"),
    ("paracetamol", "IS_A", "analgesic"), ("ibuprofen", "IS_A", "analgesic"),
    ("amoxicillin", "IS_A", "antibiotic"), ("azithromycin", "IS_A", "antibiotic"),
    ("lisinopril", "IS_A", "antihypertensive"), ("amlodipine", "IS_A", "antihypertensive"),
    ("hydralazine", "IS_A", "antihypertensive"), ("citalopram", "IS_A", "antidepressant"),
    ("fosphenytoin", "IS_A", "anticonvulsant"), ("lamotrigine", "IS_A", "anticonvulsant"),
    ("cetirizine", "IS_A", "antihistamine"), ("hydroxyzine", "IS_A", "antihistamine"),
    ("atorvastatin", "IS_A", "statin"),
    # DIAGNOSED_BY
    ("diabetes", "DIAGNOSED_BY", "hba1c"), ("hypertension", "DIAGNOSED_BY", "blood_pressure_test"),
    ("myocardial_infarction", "DIAGNOSED_BY", "ecg"), ("atrial_fibrillation", "DIAGNOSED_BY", "ecg"),
    ("pneumonia", "DIAGNOSED_BY", "chest_xray"), ("pelvic_fracture", "DIAGNOSED_BY", "chest_xray"),
    ("hypercholesterolemia", "DIAGNOSED_BY", "lipid_panel"), ("crohns", "DIAGNOSED_BY", "colonoscopy"),
    ("bph", "DIAGNOSED_BY", "psa_test"),
]


def build():
    nodes = [{"id": k, "type": t, "labels": {"en": en, "es": es}, "aliases": al}
             for k, (t, en, es, al) in NODES.items()]
    edges = [{"source": s, "relation": r, "target": o} for s, r, o in EDGES]
    for e in edges:
        assert e["source"] in NODES and e["target"] in NODES, e
    return {"domain": "healthcare", "languages": ["en", "es"], "nodes": nodes, "edges": edges}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(HERE))
    os.makedirs(OUT_DIR, exist_ok=True)
    kg = build()
    path = os.path.join(OUT_DIR, "healthcare_kg.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(kg, fh, indent=2, ensure_ascii=False)
    from kg.knowledge_graph import KnowledgeGraph
    g = KnowledgeGraph(kg)
    print(json.dumps(g.summary()["stats"], indent=2))
    g.export_graphml(os.path.join(OUT_DIR, "healthcare_kg.graphml"))
    g.draw(os.path.join(OUT_DIR, "healthcare_kg.png"))
    print("wrote", path)
