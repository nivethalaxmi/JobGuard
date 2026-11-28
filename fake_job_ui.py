import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


st.set_page_config(page_title="JobGuard", layout="centered")


st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0b1f3a 0%, #123a63 50%, #1e5f8a 100%);
    color: white;
}
h1, h2, h3, label, p {
    color: white !important;
}
.stTextArea textarea {
    background-color: #eaf6ff !important;
    color: #0b1f3a !important;
    border: 2px solid #7ec8ff !important;
    border-radius: 12px !important;
}
.stButton > button {
    background-color: #7ec8ff !important;
    color: #0b1f3a !important;
    font-weight: bold !important;
    border-radius: 12px !important;
    border: none !important;
}
div[data-testid="stMetric"] {
    background-color: rgba(255, 255, 255, 0.12);
    border: 1px solid #7ec8ff;
    border-radius: 12px;
    padding: 15px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training the model, please wait...")
def train():
    
    data = pd.read_csv("fake_job_postings.csv")

    
    data.info()                                   # 1) columns, types, empty values
    print(data.describe())                        # 2) summary of number columns
    print(data.isnull().sum())                    # 3) how many empty values in each column
    data = data[["description", "fraudulent"]]    # 4) keep only the 2 columns we need
    data = data.dropna()                          # 5) remove rows with empty values
    data = data.drop_duplicates()                 # 6) remove repeated job ads

    # 3. Input and output
    X_text = data["description"]
    y_raw = data["fraudulent"]

    # 4. Convert Real/Fake values to 0 and 1
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    # 5. Text conversion to 0 / 1 (Bernoulli): 1 = the word is in the ad, 0 = the word is not in the ad
    #    It reads single words and 2-word phrases like "wire transfer"
    vectorizer = CountVectorizer(binary=True, stop_words="english", ngram_range=(1, 2), min_df=5)
    X = vectorizer.fit_transform(X_text)

    # 6. Train test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 7. Model: Bernoulli Naive Bayes (Real = 0, Fake = 1)
    model = BernoulliNB(alpha=0.1)
    model.fit(X_train, y_train)

    # 8. Test prediction and scores
    y_pred = model.predict(X_test)
    scores = [accuracy_score(y_test, y_pred),
              precision_score(y_test, y_pred, zero_division=0),
              recall_score(y_test, y_pred, zero_division=0),
              f1_score(y_test, y_pred, zero_division=0)]
    cm = confusion_matrix(y_test, y_pred)

    return vectorizer, model, scores, cm


vectorizer, model, scores, cm = train()



# Title
st.title("JobGuard")
st.write("Paste your job description and check whether it is real or fake.")

# Score boxes
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{scores[0] * 100:.2f}%")
col2.metric("Precision", f"{scores[1] * 100:.2f}%")
col3.metric("Recall", f"{scores[2] * 100:.2f}%")
col4.metric("F1 Score", f"{scores[3] * 100:.2f}%")


# Clear button: empties the box
def clear_box():
    st.session_state.job_text = ""


# Job description input
job_text = st.text_area("Enter Job Description", height=250, key="job_text",
                        placeholder="Paste the job ad here, then press Ctrl + Enter")

left, right = st.columns(2)
left.button("Check this job ad", use_container_width=True)
right.button("Clear", on_click=clear_box, use_container_width=True)

# Small script: the moment you type, paste or erase in the box,
# the old result and the old graph are hidden.
components.html("""
<script>
const doc = window.parent.document;
if (!window.parent.jobguardHooked) {
    window.parent.jobguardHooked = true;
    doc.addEventListener("input", function (e) {
        if (e.target.matches(".st-key-job_text textarea")) {
            doc.querySelectorAll("[class*='st-key-result_']").forEach(function (el) {
                el.style.display = "none";
            });
        }
    }, true);
}
</script>
""", height=0)

# Every check gets its own new result box (new number), so an old hidden result never comes back
st.session_state.check_no = st.session_state.get("check_no", 0) + 1

# The result belongs to the text that is in the box right now. Empty box = nothing shown.
if job_text.strip() != "":
    with st.container(key="result_" + str(st.session_state.check_no)):
        new_text = vectorizer.transform([job_text])
        prediction = model.predict(new_text)[0]

        if prediction == 1:
            st.error("FAKE JOB")
        else:
            st.success("REAL JOB")

        # Confusion matrix graph
        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"], cbar=False)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        st.pyplot(fig)
        plt.close(fig)