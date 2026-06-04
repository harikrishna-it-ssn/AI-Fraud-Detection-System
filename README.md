# AI Fraud Detection System

## Overview

The AI Fraud Detection System is a Machine Learning-based web application designed to detect fraudulent financial transactions in real time. The system analyzes transaction details and predicts whether a transaction is legitimate or fraudulent using a trained Random Forest model.

This project combines Machine Learning, FastAPI, MongoDB, and a modern web dashboard to provide real-time fraud detection and analytics.

---

## Features

* Real-Time Fraud Detection
* Machine Learning Prediction
* Random Forest Classification Model
* AI Risk Analysis
* AI Recommendations
* MongoDB Data Storage
* Transaction History Tracking
* Fraud Analytics Dashboard
* Fraud Trend Analysis
* PDF Report Generation
* CSV Data Export
* Responsive User Interface

---

## Technologies Used

### Frontend

* HTML
* CSS
* JavaScript
* Chart.js

### Backend

* Python
* FastAPI

### Database

* MongoDB

### Machine Learning

* Scikit-Learn
* Random Forest
* Pandas
* NumPy
* Imbalanced-Learn (SMOTE)

---

## Project Structure

AI-Fraud-Detection-System/

├── index.html

├── main.py

├── train_model.py

├── fraud_model.pkl

├── requirements.txt

└── README.md

---

## Machine Learning Workflow

1. Load transaction dataset
2. Data preprocessing
3. Handle class imbalance using SMOTE
4. Train Random Forest model
5. Evaluate model performance
6. Save trained model
7. Deploy model with FastAPI
8. Predict fraud transactions in real time

---

## Input Features

* Step
* Transaction Type
* Amount
* Old Balance Origin
* New Balance Origin
* Old Balance Destination
* New Balance Destination
* Flagged Fraud

---

## API Endpoints

### Prediction

POST /predict

Predicts whether a transaction is fraudulent.

### History

GET /history

Returns all transaction history.

### Statistics

GET /stats

Returns fraud and legitimate transaction statistics.

### AI Insights

GET /ai-insights

Provides fraud analysis and recommendations.

### Fraud Trend

GET /fraud-trend

Returns fraud trend analytics.

### Export CSV

GET /export

Exports transaction history as CSV.

### Download Report

GET /download-report

Generates and downloads a PDF report.

### Clear History

DELETE /clear

Deletes all stored transaction records.

---

## Model Performance

* Accuracy: 99%+
* Precision: High
* Recall: High
* F1 Score: High

---

## Future Enhancements

* JWT Authentication
* Admin Dashboard
* User Login System
* MongoDB Atlas Integration
* Cloud Deployment
* Email Alerts
* Real-Time Monitoring

---

## Author

Harikrishna

Artificial Intelligence & Machine Learning Developer

---

## License

This project is developed for educational and learning purposes.
