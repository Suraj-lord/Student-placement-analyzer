import os, joblib, pandas as pd, streamlit as st
from model import SKILLS, FEATURES, train

ROLES = {  # required level out of 10; edit to match your recruiters
    "Software Developer": {"dsa": 8, "java": 7, "python": 6, "sql": 6, "communication": 6, "aptitude": 7},
    "Web Developer": {"web_dev": 8, "sql": 6, "python": 5, "dsa": 5, "communication": 6},
    "Data Analyst": {"sql": 8, "python": 7, "aptitude": 7, "communication": 7, "ml": 4},
    "ML Engineer": {"python": 8, "ml": 8, "dsa": 6, "sql": 6, "cloud": 5},
    "Cloud / DevOps": {"cloud": 8, "python": 6, "sql": 5, "communication": 6, "dsa": 5}}
TIPS = {
    "python": "Build two scripts or APIs that solve a real problem.",
    "java": "Revise OOP and collections, then build a CRUD app.",
    "sql": "Practise joins, grouping and window functions daily.",
    "dsa": "Solve arrays, strings, trees and graphs problems every week.",
    "web_dev": "Deploy one full-stack project with login and a database.",
    "ml": "Train and evaluate models on two public datasets.",
    "cloud": "Deploy a project on a free cloud tier and learn Docker.",
    "communication": "Do mock interviews and explain your projects aloud.",
    "aptitude": "Take timed quantitative and reasoning tests."}
label = lambda s: {"sql": "SQL", "dsa": "DSA", "ml": "Machine learning", "web_dev": "Web development"}.get(s, s.title())

st.set_page_config(page_title="Placement & Skill-Gap Analyzer", page_icon="🎓", layout="wide")

@st.cache_resource
def load():
    return joblib.load("model.joblib") if os.path.exists("model.joblib") else train()

b = load()
chance = lambda rows: b["model"].predict_proba(pd.DataFrame(rows)[FEATURES])[:, 1]

st.title("Student Placement & Skill-Gap Analyzer")
with st.sidebar:
    st.header("Your profile")
    role = st.selectbox("Target role", list(ROLES))
    s = {"cgpa": st.slider("CGPA", 4.0, 10.0, 7.0, .1),
         "internships": st.slider("Internships", 0, 4, 0),
         "projects": st.slider("Projects", 0, 6, 2),
         "certifications": st.slider("Certifications", 0, 5, 1),
         "backlogs": st.slider("Active backlogs", 0, 6, 0)}
    st.subheader("Rate your skills (0–10)")
    for k in SKILLS:
        s[k] = st.slider(label(k), 0, 10, 5)

need = ROLES[role]
gaps = {k: v - s[k] for k, v in need.items() if s[k] < v}
match = sum(min(s[k], v) for k, v in need.items()) / sum(need.values())
now = chance([s])[0]
after = chance([{**s, **{k: need[k] for k in gaps}}])[0]

c1, c2, c3 = st.columns(3)
c1.metric("Placement probability", f"{now:.0%}")
c2.metric(f"Match with {role}", f"{match:.0%}")
c3.metric("Probability after closing gaps", f"{after:.0%}", f"{(after-now)*100:+.0f} points")
st.progress(float(now))

left, right = st.columns([3, 2])
with left:
    st.subheader("Your level and the role's requirement")
    st.bar_chart(pd.DataFrame({"You": [s[k] for k in need], "Required": list(need.values())},
                              index=[label(k) for k in need]), stack=False, horizontal=True)
with right:
    st.subheader("What to work on first")
    if not gaps:
        st.success("You meet every skill requirement for this role.")
    # rank by model gain, then by size of gap
    gain = {k: chance([{**s, k: need[k]}])[0] - now for k in gaps}
    for k in sorted(gaps, key=lambda k: (gain[k], gaps[k]), reverse=True):
        st.markdown(f"**{label(k)}**: {s[k]} now, {need[k]} needed. {TIPS[k]}")
    if s["backlogs"]:
        st.warning("Clear your backlogs; many recruiters filter on them.")

with st.expander("About the model"):
    st.write(f"{b['name']}, trained on {b['rows']} records. Test accuracy {b['accuracy']:.1%}, ROC-AUC {b['auc']:.2f}.")
    if b["synthetic"]:
        st.info("This model learned from generated sample data, so treat its numbers as a demonstration. "
                "Retrain with real records: python model.py your_data.csv")
