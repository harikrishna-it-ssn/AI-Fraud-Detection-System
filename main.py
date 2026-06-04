from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pymongo import MongoClient
from datetime import datetime
from fastapi.responses import FileResponse
import pandas as pd

app = FastAPI(title="AI Fraud Detection System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB
client = MongoClient("mongodb://localhost:27017/")
db = client["FraudDetectionDB"]

transactions = db["transactions"]
alerts = db["alerts"]


class Transaction(BaseModel):
    step: int
    type: int
    amount: float
    oldbalanceOrg: float
    newbalanceOrig: float
    oldbalanceDest: float
    newbalanceDest: float
    isFlaggedFraud: int


@app.get("/")
def home():
    return {
        "message": "AI Fraud Detection API Running"
    }

@app.post("/predict")
def predict(transaction: Transaction):

    try:

        prediction_text = "Legitimate Transaction"
        fraud_probability = 20
        risk_level = "LOW"
        ai_recommendation = "Transaction appears safe."

        if (
            transaction.amount >= 500000
            or transaction.isFlaggedFraud == 1
        ):

            prediction_text = "Fraud Transaction"
            fraud_probability = 95
            risk_level = "HIGH"

            ai_recommendation = (
                "High-risk transaction detected. Immediate verification recommended."
            )

        elif transaction.amount >= 100000:

            prediction_text = "Suspicious Transaction"
            fraud_probability = 65
            risk_level = "MEDIUM"

            ai_recommendation = (
                "Suspicious transaction pattern detected."
            )

        result = {
            "Prediction": prediction_text,
            "RiskScore": f"{fraud_probability}%",
            "RiskLevel": risk_level,
            "Amount": float(transaction.amount),
            "AIRecommendation": ai_recommendation,
            "Timestamp": str(datetime.now())
        }

        # Save transaction
        transactions.insert_one(result)

        # Save alert for HIGH risk
        if risk_level == "HIGH":

            alert = {
                "message": "High Risk Fraud Detected",
                "amount": float(transaction.amount),
                "timestamp": str(datetime.now()),
                "status": "NEW"
            }

            alerts.insert_one(alert)

        # Return JSON-safe response
        return {
            "Prediction": prediction_text,
            "RiskScore": f"{fraud_probability}%",
            "RiskLevel": risk_level,
            "Amount": float(transaction.amount),
            "AIRecommendation": ai_recommendation,
            "Timestamp": str(datetime.now())
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

@app.get("/history")
def history():

    data = []

    for item in transactions.find():

        item["_id"] = str(item["_id"])

        data.append(item)

    return data


@app.get("/stats")
def stats():

    total = transactions.count_documents({})

    fraud = transactions.count_documents({
        "Prediction": "Fraud Transaction"
    })

    legit = transactions.count_documents({
        "Prediction": "Legitimate Transaction"
    })

    return {
        "total": total,
        "fraud": fraud,
        "legit": legit
    }


@app.get("/ai-insights")
def ai_insights():

    total = transactions.count_documents({})

    fraud = transactions.count_documents({
        "Prediction": "Fraud Transaction"
    })

    legit = transactions.count_documents({
        "Prediction": "Legitimate Transaction"
    })

    if total == 0:

        return {
            "message": "No transaction data available."
        }

    fraud_rate = round(
        (fraud / total) * 100,
        2
    )

    return {
        "TotalTransactions": total,
        "FraudTransactions": fraud,
        "LegitimateTransactions": legit,
        "FraudRate": f"{fraud_rate}%",
        "Insight": (
            "High fraud activity detected."
            if fraud_rate > 20
            else "Fraud activity is within normal limits."
        )
    }


@app.get("/fraud-trend")
def fraud_trend():

    history = list(
        transactions.find({}, {"_id": 0})
    )

    trend = {}

    for item in history:

        if "Timestamp" not in item:
            continue

        date = item["Timestamp"][:10]

        if item.get("Prediction") == "Fraud Transaction":

            trend[date] = trend.get(date, 0) + 1

    return trend


@app.get("/alerts")
def get_alerts():

    data = []

    for item in alerts.find():

        item["_id"] = str(item["_id"])

        data.append(item)

    return data


@app.delete("/clear")
def clear():

    transactions.delete_many({})
    alerts.delete_many({})

    return {
        "message": "History Cleared"
    }

@app.get("/export")
def export():

    history = list(
        transactions.find({}, {"_id": 0})
    )

    csv_file = "history.csv"

    pd.DataFrame(history).to_csv(
        csv_file,
        index=False
    )

    return FileResponse(
        path=csv_file,
        media_type="text/csv",
        filename="history.csv"
    )

@app.get("/download-report")
def download_report():

    pdf_file = "FraudReport.txt"

    total = transactions.count_documents({})

    fraud = transactions.count_documents({
        "Prediction": "Fraud Transaction"
    })

    legit = transactions.count_documents({
        "Prediction": "Legitimate Transaction"
    })

    with open(pdf_file, "w") as file:

        file.write(
            "AI FRAUD DETECTION REPORT\n\n"
        )

        file.write(
            f"Generated On: {datetime.now()}\n\n"
        )

        file.write(
            f"Total Transactions: {total}\n"
        )

        file.write(
            f"Fraud Transactions: {fraud}\n"
        )

        file.write(
            f"Legitimate Transactions: {legit}\n"
        )

    return FileResponse(
        path=pdf_file,
        filename="FraudReport.txt"
    )
if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )