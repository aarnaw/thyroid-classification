"""
Headless test of every Streamlit page (Streamlit's AppTest runs the scripts without a browser).
    python tests/test_app.py
Checks that each page renders without an exception and that the prediction page produces a result
for a real test patient of each of the four classes, plus an all-labs-missing patient.
"""
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))
PAGES = ["app.py", "pages/1_Patient_Prediction.py", "pages/2_Model_Comparison.py",
         "pages/3_Preprocessing_Analysis.py", "pages/4_Model_Explainability.py", "pages/5_Project_Information.py"]
failures = 0


def run(path):
    at = AppTest.from_file(str(APP / path), default_timeout=300)
    at.run()
    return at


for p in PAGES:
    at = run(p)
    ok = not at.exception
    failures += not ok
    print(("PASS " if ok else "FAIL ") + p + ("" if ok else f"  {at.exception}"))

# prediction page: load a real test patient of each class and press Predict
for cls in ["Normal", "Hypothyroid", "Hyperthyroid", "Other"]:
    at = run(PAGES[1])
    [b for b in at.button if b.label == f"{cls} patient"][0].click().run()
    [b for b in at.button if b.label == "Predict"][0].click().run()
    shown = [m.value for m in at.markdown if m.value.startswith("### ")]
    ok = not at.exception and bool(shown)
    failures += not ok
    print(("PASS " if ok else "FAIL ") + f"predict a {cls} test patient -> {shown[-1][4:] if shown else at.exception}")

# required inputs: nothing entered -> both age and TSH are asked for, and no prediction is made
at = run(PAGES[1])
[b for b in at.button if b.label == "Predict"][0].click().run()
err = " ".join(e.value for e in at.error)
ok = not at.exception and "Age is needed" in err and "TSH is needed" in err and not any(
    m.value.startswith("### ") for m in at.markdown)
failures += not ok
print(("PASS " if ok else "FAIL ") + "age and TSH missing -> 'This is needed' error, no prediction")

# a lab ticked as done but left empty is caught
at = run(PAGES[1])
at.number_input(key="age").set_value(50).run()
at.number_input(key="TSH").set_value(1.5).run()
at.checkbox(key="has_T3").check().run()
[b for b in at.button if b.label == "Predict"][0].click().run()
ok = any("T3" in e.value and "no value" in e.value for e in at.error)
failures += not ok
print(("PASS " if ok else "FAIL ") + "T3 ticked but empty -> asked to enter or untick it")

# unusual input: FTI far below the training range and without TT4/T4U -> two warnings, still a prediction
at = run(PAGES[1])
at.number_input(key="age").set_value(50).run()
at.number_input(key="TSH").set_value(1.5).run()
at.checkbox(key="has_FTI").check().run()
at.number_input(key="FTI").set_value(10.0).run()
[b for b in at.button if b.label == "Predict"][0].click().run()
w = " ".join(x.value for x in at.warning)
ok = not at.exception and "FTI = 10" in w and "without TT4" in w and any(m.value.startswith("### ") for m in at.markdown)
failures += not ok
print(("PASS " if ok else "FAIL ") + "extreme FTI without TT4 -> range + consistency warnings, prediction shown")

# only TSH entered -> prediction, other tests reported as not done
at = run(PAGES[1])
at.number_input(key="age").set_value(45).run()
at.number_input(key="TSH").set_value(1.2).run()
[b for b in at.button if b.label == "Predict"][0].click().run()
ok = not at.exception and any("Not done" in i.value for i in at.info) and any(m.value.startswith("### ") for m in at.markdown)
failures += not ok
print(("PASS " if ok else "FAIL ") + "only TSH entered -> prediction + 'not done' note")

at = run(PAGES[1])
at.checkbox(key="on_thyroxine").check()
[b for b in at.button if b.label == "Predict"][0].click().run()
ok = any("Out of scope" in i.value for i in at.info)
failures += not ok
print(("PASS " if ok else "FAIL ") + "treated patient -> out-of-scope message")
print(f"\n{failures} failure(s)")
sys.exit(1 if failures else 0)
