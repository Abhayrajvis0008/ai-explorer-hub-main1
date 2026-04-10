"""Same competition list as `src/pages/Competitions.tsx`."""

COMPETITIONS = [
    {
        "id": 1,
        "title": "House Price Prediction",
        "desc": "Predict house prices using regression techniques. Best RMSE wins!",
        "status": "Active",
        "deadline": "Apr 30, 2026",
        "participants": 245,
        "prize": "₹50,000",
        "leaderboard": [
            {"rank": 1, "user": "DataWiz", "score": "0.912"},
            {"rank": 2, "user": "MLGuru", "score": "0.905"},
            {"rank": 3, "user": "AIFreak", "score": "0.898"},
        ],
    },
    {
        "id": 2,
        "title": "Sentiment Classification",
        "desc": "Classify tweets as positive, negative, or neutral. Accuracy metric.",
        "status": "Active",
        "deadline": "May 15, 2026",
        "participants": 180,
        "prize": "₹30,000",
        "leaderboard": [
            {"rank": 1, "user": "NLPKing", "score": "0.945"},
            {"rank": 2, "user": "TextBot", "score": "0.938"},
            {"rank": 3, "user": "SentiPro", "score": "0.931"},
        ],
    },
    {
        "id": 3,
        "title": "Image Classification",
        "desc": "Classify images from CIFAR-10. Top-1 accuracy metric.",
        "status": "Coming Soon",
        "deadline": "Jun 1, 2026",
        "participants": 0,
        "prize": "₹75,000",
        "leaderboard": [
            {"rank": 1, "user": "NLPKing", "score": "0.945"},
            {"rank": 2, "user": "TextBot", "score": "0.938"},
            {"rank": 3, "user": "SentiPro", "score": "0.931"},],
    },
    {
        "id": 4,
        "title": "Customer Churn Prediction",
        "desc": "Predict which telecom customers will churn. F1-score metric.",
        "status": "Active",
        "deadline": "May 20, 2026",
        "participants": 312,
        "prize": "₹40,000",
        "leaderboard": [
            {"rank": 1, "user": "ChurnMaster", "score": "0.872"},
            {"rank": 2, "user": "Predictor", "score": "0.865"},
            {"rank": 3, "user": "MLNinja", "score": "0.858"},
        ],
    },
    {
        "id": 5,
        "title": "Time Series Forecasting",
        "desc": "Forecast stock prices for the next 30 days. MAE metric.",
        "status": "Ended",
        "deadline": "Mar 15, 2026",
        "participants": 156,
        "prize": "₹60,000",
        "leaderboard": [
            {"rank": 1, "user": "TimeLord", "score": "2.34"},
            {"rank": 2, "user": "StockAI", "score": "2.89"},
            {"rank": 3, "user": "ForeCast", "score": "3.12"},
        ],
    },
]

STATUS_CLASS = {
    "Active": "text-green-400 bg-green-400/10",
    "Coming Soon": "text-yellow-400 bg-yellow-400/10",
    "Ended": "text-muted-foreground bg-secondary",
}

MEDAL_CLASS = ["text-yellow-400", "text-gray-300", "text-amber-600"]
