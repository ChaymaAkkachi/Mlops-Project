import requests    # send HTTP requests from Python

URL = "http://localhost:8000"    # the address of our API

# 1. Is the API alive?
print("GET /health ->", requests.get(URL + "/health").json())

# 2. A patient with many previous hospital stays
patient1 = {"age": "[70-80)", "gender": "Female", "time_in_hospital": 9,
            "num_lab_procedures": 60, "num_procedures": 2, "num_medications": 25,
            "number_outpatient": 1, "number_emergency": 2, "number_inpatient": 4,
            "number_diagnoses": 9, "insulin": "Up", "change": "Ch", "diabetesMed": "Yes"}
r = requests.post(URL + "/predict", json=patient1)
print("POST /predict (patient 1) ->", r.status_code, r.json())

# 3. A patient with a short stay and no previous visit
patient2 = {"age": "[40-50)", "gender": "Male", "time_in_hospital": 2,
            "num_lab_procedures": 20, "num_procedures": 0, "num_medications": 5,
            "number_outpatient": 0, "number_emergency": 0, "number_inpatient": 0,
            "number_diagnoses": 3, "insulin": "No", "change": "No", "diabetesMed": "No"}
r = requests.post(URL + "/predict", json=patient2)
print("POST /predict (patient 2) ->", r.status_code, r.json())

# 4. A deliberate error: the number of days is text
bad = dict(patient1, time_in_hospital="abc")
r = requests.post(URL + "/predict", json=bad)
print("POST /predict (time_in_hospital='abc') ->", r.status_code)
print("Message :", r.json()["detail"][0]["msg"])

# 5. A second error: a value outside the allowed range
bad = dict(patient1, time_in_hospital=50)
r = requests.post(URL + "/predict", json=bad)
print("POST /predict (time_in_hospital=50) ->", r.status_code)