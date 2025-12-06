"""
FastAPI Backend for ERM Finance Risk Prediction
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import json
from typing import List

# Initialize FastAPI
app = FastAPI(title="ERM Finance Risk API", version="1.0")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model and scaler
print("Loading model...")
model = joblib.load('ERM/erm_model.pkl')
scaler = joblib.load('ERM/scaler.pkl')

# Load metadata
with open('model_metadata.json', 'r') as f:
    metadata = json.load(f)

print("✅ Model loaded successfully!")

# Request model
class PredictionRequest(BaseModel):
    portfolio_value: float
    daily_return: float = 0.0
    volatility_7d: float = 10.0
    volatility_14d: float = 12.0
    volatility_30d: float = 15.0
    momentum_7d: float = 0.0
    momentum_14d: float = 0.0
    drawdown: float = 0.0
    rsi: float = 50.0
    atr: float = 100.0
    consecutive_losses: int = 0

# Response model
class PredictionResponse(BaseModel):
    risk_level: str
    risk_score: int
    confidence: float
    probabilities: dict
    recommendations: List[str]
    feature_analysis: dict

@app.get("/")
def read_root():
    return {
        "message": "ERM Finance Risk API",
        "status": "active",
        "model_accuracy": metadata['test_accuracy']
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict", response_model=PredictionResponse)
def predict_risk(request: PredictionRequest):
    """
    Predict financial risk using ERM model
    """
    try:
        # Prepare features
        features = np.array([[
            request.daily_return,
            request.volatility_7d,
            request.volatility_14d,
            request.volatility_30d,
            request.momentum_7d,
            request.momentum_14d,
            request.drawdown,
            request.rsi,
            request.atr,
            request.consecutive_losses
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        probabilities = model.predict_proba(features_scaled)[0]
        
        # Map prediction to risk level
        risk_labels = {0: "Low Risk", 1: "Medium Risk", 2: "High Risk"}
        risk_level = risk_labels[prediction]
        confidence = float(probabilities[prediction]) * 100
        
        # Prepare probability dictionary
        prob_dict = {
            "low": float(probabilities[0]) * 100 if len(probabilities) > 0 else 0,
            "medium": float(probabilities[1]) * 100 if len(probabilities) > 1 else 0,
            "high": float(probabilities[2]) * 100 if len(probabilities) > 2 else 0
        }
        
        # Generate recommendations
        recommendations = generate_recommendations(
            prediction, 
            request.volatility_7d,
            request.drawdown,
            request.rsi,
            request.consecutive_losses
        )
        
        # Feature analysis
        feature_analysis = {
            "volatility_status": "High" if request.volatility_7d > 20 else "Normal" if request.volatility_7d > 10 else "Low",
            "drawdown_status": "Severe" if request.drawdown < -15 else "Moderate" if request.drawdown < -5 else "Minimal",
            "momentum_status": "Positive" if request.momentum_7d > 2 else "Negative" if request.momentum_7d < -2 else "Neutral",
            "rsi_status": "Overbought" if request.rsi > 70 else "Oversold" if request.rsi < 30 else "Normal"
        }
        
        return PredictionResponse(
            risk_level=risk_level,
            risk_score=int(prediction),
            confidence=round(confidence, 2),
            probabilities=prob_dict,
            recommendations=recommendations,
            feature_analysis=feature_analysis
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def generate_recommendations(risk_level, volatility, drawdown, rsi, consecutive_losses):
    """Generate actionable recommendations based on risk analysis"""
    recommendations = []
    
    if risk_level == 2:  # High Risk
        recommendations.append("🚨 Consider reducing portfolio exposure")
        recommendations.append("💰 Increase cash reserves to 20-30%")
        recommendations.append("📊 Diversify into lower volatility assets")
        
        if volatility > 25:
            recommendations.append("⚠️ Volatility is extremely high - avoid new positions")
        
        if drawdown < -15:
            recommendations.append("📉 Portfolio in significant drawdown - review stop losses")
        
        if consecutive_losses >= 3:
            recommendations.append("🛑 Multiple consecutive losses - pause trading")
            
    elif risk_level == 1:  # Medium Risk
        recommendations.append("⚖️ Maintain balanced portfolio allocation")
        recommendations.append("👀 Monitor market conditions closely")
        recommendations.append("📈 Consider hedging strategies")
        
        if volatility > 15:
            recommendations.append("📊 Volatility elevated - use smaller position sizes")
        
        if rsi > 70:
            recommendations.append("📉 Market overbought - consider taking profits")
        elif rsi < 30:
            recommendations.append("📈 Market oversold - potential buying opportunity")
            
    else:  # Low Risk
        recommendations.append("✅ Portfolio in healthy state")
        recommendations.append("💹 Good time to consider growth opportunities")
        recommendations.append("🎯 Maintain current strategy")
        
        if volatility < 8:
            recommendations.append("😌 Low volatility environment - stable conditions")
        
        recommendations.append("📊 Review and rebalance if needed")
    
    return recommendations

@app.get("/model-info")
def get_model_info():
    """Get model metadata and performance metrics"""
    return {
        "accuracy": metadata['test_accuracy'],
        "train_accuracy": metadata['train_accuracy'],
        "features": metadata['feature_columns'],
        "risk_labels": metadata['risk_labels'],
        "top_features": metadata['feature_importance'][:5]
    }

if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    print("🚀 Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=port)