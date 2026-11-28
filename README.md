# 🛡️ JobGuard – Fake Job Posting Detector

A Streamlit web app that checks a job posting and tells you if it looks **real or fake**, using Machine Learning.

## ✨ Features
- Paste a job posting and get a Real / Fake result
- Simple blue-theme Streamlit interface
- Model trained on a public fake job postings dataset

## 🛠️ Tools Used
Python • Pandas • Machine Learning • Streamlit • Jupyter Notebook

## 📁 Project Structure
```
JobGuard/
├── README.md
├── fake_job_ui.py            # Streamlit app
├── fake_job_model.ipynb      # Model training notebook
└── (dataset - see below)
```

## 📥 Dataset
The dataset is large, so it is not stored here.
Download `fake_job_postings.csv` from Kaggle:
**"Real / Fake Job Posting Prediction"** → https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

Put the CSV in the same folder as the notebook.

## ▶️ How to Run
1. Install the packages:
   ```
   pip install streamlit pandas scikit-learn
   ```
2. Run the notebook `fake_job_model.ipynb` to train the model.
3. Start the app:
   ```
   streamlit run fake_job_ui.py
   ```

## 👩‍💻 Author
**Nivetha** – BCA Graduate | Aspiring AI / Data Developer
