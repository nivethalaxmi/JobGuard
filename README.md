# 🛡️ JobGuard – Fake Job Posting Detector

JobGuard is a machine learning web app that checks whether a job advertisement is **Real** or **Fake**. Paste a job description, and the model predicts the result instantly. It is built to help job seekers, especially freshers, avoid recruitment scams such as "pay a registration fee" or "work from home, earn per day" offers.

## ✨ Features

- Paste any job description and get a **REAL JOB / FAKE JOB** result
- Shows model scores: **Accuracy, Precision, Recall and F1 Score**
- Displays a **Confusion Matrix** heatmap for every check
- **Clear** button to reset the text box
- Clean blue themed interface built with Streamlit

## 🧠 How It Works

1. **Data loading:** reads `fake_job_postings.csv`
2. **Cleaning:** keeps the `description` and `fraudulent` columns, removes empty values and duplicate ads
3. **Text to numbers:** `CountVectorizer` (binary mode) converts each ad into 0/1 values, where 1 means the word or two-word phrase appears in the ad (for example, "wire transfer")
4. **Split:** 80% training and 20% testing, stratified so Real and Fake ads are balanced in both sets
5. **Model:** Bernoulli Naive Bayes (`BernoulliNB`) is trained to predict Real (0) or Fake (1)
6. **Prediction:** your pasted text goes through the same vectorizer and the model gives the final result

## 🛠️ Tech Stack

| Purpose | Tool |
|---|---|
| Language | Python |
| Web app | Streamlit |
| Data handling | Pandas |
| Machine learning | Scikit-learn (CountVectorizer, BernoulliNB) |
| Visualization | Matplotlib, Seaborn |

## 📂 Project Structure

```
JobGuard/
├── fake_job_ui.py          # Streamlit app (training + UI)
├── fake_job_postings.csv   # Dataset
├── requirements.txt        # Python libraries
└── README.md               # Project documentation
```

## 📊 Dataset

**Fake Job Postings (EMSCAD)** from Kaggle. It contains real and fraudulent job ads, where the `fraudulent` column is `0` for a real job and `1` for a fake job.

## 🚀 How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR-USERNAME/JobGuard.git
   cd JobGuard
   ```

2. **Install the libraries**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the app**
   ```bash
   streamlit run fake_job_ui.py
   ```

4. Open the link shown in the terminal (usually `http://localhost:8501`), paste a job description and check the result.

## 📝 Example

| Job ad text | Result |
|---|---|
| "Earn ₹50,000 per week from home. Pay a small registration fee to start." | 🚨 FAKE JOB |
| "We are hiring a Data Analyst with SQL and Python skills. Apply through our careers page." | ✅ REAL JOB |

*Results depend on the trained model and are not guaranteed for every ad.*

## ⚠️ Limitations

- The model only reads the job **description** text, so it does not check company details, salary or website links
- It is a learning project and should be used as a helper, not as the only way to confirm whether a job is genuine

## 👩‍💻 Author

**Nivetha S**
Aspiring AI/ML developer | Python • SQL • Power BI • Machine Learning
📍 Salem, Tamil Nadu

---

⭐ If you like this project, give it a star on GitHub!
