"""Quick demo: sends 3 example students to the API and prints the answers.

Run it while the API is running (in a second terminal):
    python3 demo.py
"""
import json
import sys
import urllib.error
import urllib.request

URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"

BASE = {"sex": "M", "age": 17, "Medu": 2, "Fedu": 2, "studytime": 1,
        "failures": 2, "absences": 15, "goout": 5, "G1": 8, "G2": 7}

CASES = [
    ("1) Weak student: studies little, 2 past failures, low grades", BASE),
    ("2) Same student with better grades (G1=15, G2=16)", {**BASE, "G1": 15, "G2": 16}),
    ("3) Wrong data: age = 99", {**BASE, "age": 99}),
]


def post(data):
    req = urllib.request.Request(
        URL + "/predict", data=json.dumps(data).encode(),
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as err:
        return err.code, json.load(err)


try:
    for title, data in CASES:
        status, body = post(data)
        print("\n" + "=" * 60)
        print(title)
        if status == 200:
            print(f"   Predicted grade : {body['predicted_grade']} / 20")
            print(f"   Will pass?      : {'YES' if body['pass_prediction'] else 'NO'}")
            print(f"   Risk level      : {body['risk_level'].upper()}")
        else:
            print(f"   Rejected by the API (HTTP {status}): {body['detail'][0]['msg']}")
    print("=" * 60)
except urllib.error.URLError:
    print(f"The API is not running at {URL}. Start it first with uvicorn.")
