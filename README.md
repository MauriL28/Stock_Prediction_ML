# Stock Prediction with Machine Learning

Stock price prediction using Random Forest and data from the Alpaca API.

## Installation

1. Clone the repository:

```bash
git clone git@github.com:MauriL28/Stock_Prediction_ML.git
cd Stock_Prediction_ML
```

2. Install dependencies:

```bash
pip install pandas numpy matplotlib scikit-learn alpaca-py python-dotenv
```

3. Configure credentials:

* Copy `.env.example` to `.env`
* Add your Alpaca Paper Trading credentials:

```
APCA_API_KEY_ID=your_key_here
APCA_API_SECRET_KEY=your_secret_here
```

4. Run the project:

```bash
python predict.py
```

## Features

* Downloads historical NVDA data
* Computes technical indicators (MA, RSI, Bollinger Bands)
* Trains a Random Forest model
* Visualizes predictions vs actual prices
