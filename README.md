💳 Credit Card Fraud Detection using Isolation Forest

### 👨‍💻 Author: **Khaled Waled Talat**

---

## 📘 Overview
This project demonstrates how to detect **fraudulent credit card transactions** using **anomaly detection techniques** — specifically the **Isolation Forest algorithm** from `scikit-learn`.

The goal is to identify unusual patterns (high transaction amounts, strange times) that may indicate potential fraud.

---

## 🧠 Project Highlights
- Synthetic dataset of **10,100 transactions**
- Normal vs. Fraudulent transaction simulation
- **Standardization** using `StandardScaler`
- **Isolation Forest** for anomaly detection
- **Visualization** of results with `matplotlib`

---

## 📊 Dataset Description
Since this is a simulation, the dataset is **generated programmatically**.

| Feature | Description |
|----------|--------------|
| `Amount` | Transaction amount (log-normal distribution) |
| `Time`   | Hour of the day when the transaction occurred |
| `Anomaly` | Model output → `1` = Normal, `-1` = Fraudulent |

### 🔹 Fraud Simulation Logic:
- **Normal transactions:**  
  Typical amounts and random times between 0 and 24 hours.  
- **Fraudulent transactions:**  
  Very high amounts and unusual times (late night / early morning).

---

## ⚙️ Project Workflow

### 1. Data Generation
```python
amount = np.random.lognormal(mean=4, sigma=0.5, size=10000)
time = np.random.uniform(0, 24, size=10000)

2. Fraud Injection

fraud_amount = np.random.lognormal(mean=6, sigma=1, size=100)
fraud_time = np.random.choice([np.random.uniform(0,3), np.random.uniform(22,24)], 100)

3. Data Standardization

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data)

4. Model Training — Isolation Forest

from sklearn.ensemble import IsolationForest
iso_forest = IsolationForest(contamination=0.01, random_state=42)
predictions = iso_forest.fit_predict(data_scaled)

5. Visualization

plt.scatter(data['Time'], data['Amount'], c=data['Anomaly'], cmap='viridis')
plt.title('Credit Card Fraud Detection')


---

📈 Results

Total transactions: 10,100

Detected anomalies (fraudulent): ≈ 100

Clear visual separation between normal and fraudulent points.


🖼️ Example Output Plot

The scatter plot shows transaction Amount vs. Time, colored by anomaly score:

🟢 1 → Normal transaction

🟣 -1 → Potential fraud



---

🧮 Key Learnings

Isolation Forest is powerful for unsupervised anomaly detection.

Feature scaling greatly improves the model’s sensitivity.

Visual analysis helps validate the model’s detection behavior.



---

🛠️ How to Run

1. Clone the repository:

git clone https://github.com/Khalidwalid-56/UCI-MA.git

(or your new fraud project repo)


2. Navigate to the folder:

cd CreditCard-Fraud-Detection


3. Install dependencies:

pip install numpy pandas matplotlib scikit-learn mlxtend


4. Run the script:

python fraud_detection.py




---

📦 Requirements

Python ≥ 3.8

Libraries:
numpy, pandas, matplotlib, scikit-learn, mlxtend



---

🏁 Conclusion

This project successfully simulates and detects fraudulent credit card transactions using unsupervised machine learning.
It can be extended with real-world data, additional features, and other anomaly detection algorithms such as One-Class SVM or Autoencoders.


---

📬 Contact

Khaled Waled Talat
🔗 https://github.com/Khalidwalid-56/UCI-MA.git
