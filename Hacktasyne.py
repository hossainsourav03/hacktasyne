import tkinter as tk
from tkinter import messagebox
from ttkbootstrap import Style
import ttkbootstrap as ttk
import json
import hashlib
import csv
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Files
users_file = "users.json"
predictions_file = os.path.join(os.path.expanduser("~"), "predictions.csv")
model_file = "stroke_model.joblib"   # saved model + scaler

# Utilities
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# Load users file if exists
if os.path.exists(users_file):
    with open(users_file, "r") as f:
        users = json.load(f)
else:
    users = {}

# ML: Train or load model
def create_and_train_model():
    """
    Create a simple logistic regression model trained on synthetic data
    with 10 features to match GUI inputs. Replace this training code
    with your real dataset when you have it.
    """
    # synthetic dataset: 10 features
    X, y = sklearn_make_synthetic()
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_scaled, y_train)
    # Save both scaler and model in a dict
    pipeline = {"scaler": scaler, "model": clf}
    joblib.dump(pipeline, model_file)
    return pipeline

def sklearn_make_synthetic(n_samples=2000, n_features=10, random_state=42):
    # create a simple synthetic dataset using numpy to avoid additional imports
    rng = np.random.RandomState(random_state)
    X = rng.normal(size=(n_samples, n_features))
    # create a target with some random linear combination + noise
    coef = rng.uniform(-1, 1, size=(n_features,))
    logits = X.dot(coef) + rng.normal(scale=0.5, size=n_samples)
    probs = 1 / (1 + np.exp(-logits))
    y = (probs > 0.6).astype(int)  # choose threshold to create somewhat imbalanced
    return X, y

def load_model():
    if os.path.exists(model_file):
        try:
            pipeline = joblib.load(model_file)
            # Expect pipeline to be a dict with 'scaler' and 'model'
            if "scaler" in pipeline and "model" in pipeline:
                return pipeline
        except Exception as e:
            print("Failed to load existing model, retraining:", e)
    # if model doesn't exist or failed to load, create and train
    return create_and_train_model()

pipeline = load_model()
scaler = pipeline["scaler"]
clf = pipeline["model"]

# GUI setup
style = Style("superhero")
root = style.master
root.title("Stroke Predictor")
root.geometry("450x550")

notebook = ttk.Notebook(root)
notebook.pack(expand=True, fill="both", padx=10, pady=10)

login_frame = ttk.Frame(notebook, padding=20)
register_frame = ttk.Frame(notebook, padding=20)
forgot_frame = ttk.Frame(notebook, padding=20)

notebook.add(login_frame, text="Login")
notebook.add(register_frame, text="Register")
notebook.add(forgot_frame, text="Forgot Password")

ttk.Label(login_frame, text="Login", font=("Helvetica", 24), bootstyle="Pulse").pack(pady=10)
ttk.Label(login_frame, text="Username").pack(anchor="w")
entry_username = ttk.Entry(login_frame, bootstyle="primary")
entry_username.pack(fill="x", pady=5)
ttk.Label(login_frame, text="Password").pack(anchor="w")
entry_password = ttk.Entry(login_frame, bootstyle="primary", show="*")
entry_password.pack(fill="x", pady=5)

def save_users():
    with open(users_file, "w") as f:
        json.dump(users, f)

def save_prediction(username, data, result="Pending", prob=None):
    file_exists = os.path.isfile(predictions_file)
    with open(predictions_file, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "Username", "Age", "Gender", "Hypertension", "Heart Disease",
                "Avg Glucose Level", "BMI", "Smoking Status", "Marital Status",
                "Residence", "Job", "Result", "Probability"
            ])
        writer.writerow([
            username,
            data.get("Age", ""),
            data.get("Gender", ""),
            data.get("Hypertension", ""),
            data.get("Heart Disease", ""),
            data.get("Avg Glucose Level", ""),
            data.get("BMI", ""),
            data.get("Smoking Status", ""),
            data.get("Marital Status", ""),
            data.get("Residence", ""),
            data.get("Job", ""),
            result,
            f"{prob:.4f}" if prob is not None else ""
        ])

def open_prediction_window():
    win = tk.Toplevel(root)
    win.title("Stroke Prediction")
    win.geometry("650x720")
    frame = ttk.Frame(win, padding=15)
    frame.pack(expand=True, fill="both")

    labels_entries = [
        ("Age", "entry"),
        ("Gender", ["Male", "Female", "Other"]),
        ("Hypertension", ["Yes", "No"]),
        ("Heart Disease", ["Yes", "No"]),
        ("Avg Glucose Level", "entry"),
        ("BMI", "entry"),
        ("Smoking Status", ["Non Smoker", "Formerly smokes", "Chain smoker", "Unknown"]),
        ("Marital Status", ["Married", "Not Married", "Unknown"]),
        ("Residence", ["Urban", "Rural"]),
        ("Job", ["Private", "Self-employed", "Children", "Govt. Job", "Never Worked"])
    ]

    inputs = {}
    for text, type_ in labels_entries:
        ttk.Label(frame, text=text, bootstyle="info").pack(pady=5, anchor="w")
        if type_ == "entry":
            e = ttk.Entry(frame, bootstyle="primary")
            e.pack(fill="x", pady=2)
        else:
            e = ttk.Combobox(frame, values=type_, bootstyle="primary", state="readonly")
            e.current(0)
            e.pack(fill="x", pady=2)
        inputs[text] = e

    def run_predict():
        username = entry_username.get()
        if not username:
            messagebox.showerror("Error", "Please provide username (login) before predicting.")
            return

        # read and validate inputs
        raw = {k: v.get() for k, v in inputs.items()}
        try:
            age = float(raw.get("Age", 0))
            avg_glucose = float(raw.get("Avg Glucose Level", 0))
            bmi = float(raw.get("BMI", 0))
        except ValueError:
            messagebox.showerror("Input error", "Age, Avg Glucose Level and BMI must be numbers.")
            return

        # maps
        gender_map = {'Male': 1, 'Female': 0, 'Other': 2}
        smoking_map = {'Unknown': 0, 'Formerly smokes': 1, 'Non Smoker': 2, 'Chain smoker': 3}
        marital_map = {'Married': 1, 'Not Married': 0, 'Unknown': 2}
        residence_map = {'Urban': 1, 'Rural': 0}
        job_map = {'Private': 2, 'Self-employed': 3, 'Children': 4, 'Govt. Job': 0, 'Never Worked': 1}

        # convert categorical values
        gender = gender_map.get(raw.get("Gender", "Other"), 2)
        hypertension = 1 if raw.get("Hypertension", "No") == "Yes" else 0
        heart_disease = 1 if raw.get("Heart Disease", "No") == "Yes" else 0
        smoking = smoking_map.get(raw.get("Smoking Status", "Unknown"), 0)
        marital = marital_map.get(raw.get("Marital Status", "Unknown"), 0)
        residence = residence_map.get(raw.get("Residence", "Urban"), 1)
        job = job_map.get(raw.get("Job", "Private"), 2)

        # order of features must match training
        features = np.array([
            age,
            gender,
            hypertension,
            heart_disease,
            avg_glucose,
            bmi,
            smoking,
            marital,
            residence,
            job
        ], dtype=float).reshape(1, -1)

        # scale and predict
        try:
            features_scaled = scaler.transform(features)
            prob = clf.predict_proba(features_scaled)[0][1]  # probability of class 1 (stroke)
            pred_label = "Stroke" if prob >= 0.5 else "No Stroke"
        except Exception as e:
            messagebox.showerror("Prediction error", f"Failed to predict: {e}")
            return

        # save and show
        save_prediction(username, raw, result=pred_label, prob=prob)
        messagebox.showinfo("Prediction", f"Result: {pred_label}\nProbability of stroke: {prob:.4f}")

    ttk.Button(frame, text="Predict Stroke", bootstyle="success-outline", command=run_predict).pack(pady=15)

# Login / Register logic
def login():
    u = entry_username.get()
    p = entry_password.get()
    if u in users and users[u]["password"] == hash_password(p):
        messagebox.showinfo("Login", "Success")
        open_prediction_window()
    else:
        messagebox.showerror("Error", "Invalid Login")

ttk.Button(login_frame, text="Login", bootstyle="success", command=login).pack(pady=10)

ttk.Label(register_frame, text="Register", font=("Helvetica", 20), bootstyle="pulse").pack(pady=10)
ttk.Label(register_frame, text="Username").pack(anchor="w")
reg_user = ttk.Entry(register_frame, bootstyle="primary")
reg_user.pack(fill="x", pady=5)
ttk.Label(register_frame, text="Password").pack(anchor="w")
reg_pass = ttk.Entry(register_frame, bootstyle="primary", show="*")
reg_pass.pack(fill="x", pady=5)
ttk.Label(register_frame, text="Security Question").pack(anchor="w")
reg_q = ttk.Entry(register_frame, bootstyle="primary")
reg_q.pack(fill="x", pady=5)
ttk.Label(register_frame, text="Answer").pack(anchor="w")
reg_a = ttk.Entry(register_frame, bootstyle="primary")
reg_a.pack(fill="x", pady=5)

def register():
    u = reg_user.get()
    if not u:
        messagebox.showerror("Error", "Please enter a username")
        return
    if u in users:
        messagebox.showerror("Error", "User already exists")
    else:
        users[u] = {
            "password": hash_password(reg_pass.get()),
            "question": reg_q.get(),
            "answer": reg_a.get()
        }
        save_users()
        messagebox.showinfo("Success", "Registered successfully")
        notebook.select(0)

ttk.Button(register_frame, text="Register", bootstyle="success-outline", command=register).pack(pady=15)

ttk.Label(forgot_frame, text="Reset Password", font=("Helvetica", 20), bootstyle="pulse").pack(pady=10)
ttk.Label(forgot_frame, text="Enter Username").pack(anchor="w")
fp_user = ttk.Entry(forgot_frame, bootstyle="primary")
fp_user.pack(fill="x", pady=5)

def load_question():
    name = fp_user.get()
    for widget in forgot_frame.winfo_children()[4:]:
        widget.destroy()
    if name not in users:
        messagebox.showerror("Error", "User not found")
        return
    ttk.Label(forgot_frame, text=users[name]["question"], bootstyle="warning").pack(anchor="w", pady=5)
    ans_entry = ttk.Entry(forgot_frame, bootstyle="primary")
    ans_entry.pack(fill="x", pady=5)
    ttk.Label(forgot_frame, text="New Password").pack(anchor="w")
    new_pass = ttk.Entry(forgot_frame, bootstyle="primary", show="*")
    new_pass.pack(fill="x", pady=5)
    def reset():
        if ans_entry.get() == users[name]["answer"]:
            users[name]["password"] = hash_password(new_pass.get())
            save_users()
            messagebox.showinfo("Success", "Password Reset Successfully")
        else:
            messagebox.showerror("Error", "Wrong Answer")
    ttk.Button(forgot_frame, text="Reset Password", bootstyle="success-outline", command=reset).pack(pady=10)

ttk.Button(forgot_frame, text="Next", bootstyle="primary", command=load_question).pack(pady=10)

root.mainloop()
