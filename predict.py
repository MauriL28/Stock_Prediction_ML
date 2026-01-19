import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Función para calcular RSI
def calculate_rsi(prices, period=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# Cargar variables de entorno
load_dotenv()

API_KEY = os.getenv("APCA_API_KEY_ID")
API_SECRET = os.getenv("APCA_API_SECRET_KEY")

# Verificar que las credenciales existan
if not API_KEY or not API_SECRET:
    raise ValueError("Las credenciales de API no están configuradas. Revisa tu archivo .env")

SYMBOL = "NVDA"
START_DATE = "2022-01-01"
END_DATE = "2025-01-01"

# El cliente se conecta automáticamente a data.alpaca.markets
client = StockHistoricalDataClient(API_KEY, API_SECRET)

request_params = StockBarsRequest(
    symbol_or_symbols=[SYMBOL],
    timeframe=TimeFrame.Day,
    start=START_DATE,
    end=END_DATE,
)

bars = client.get_stock_bars(request_params)
df = bars.df.reset_index()

df = df[df["symbol"] == SYMBOL]

# Features básicas
df["return"] = df["close"].pct_change()
df["volatility"] = df["return"].rolling(5).std()
df["ma_5"] = df["close"].rolling(5).mean()
df["ma_10"] = df["close"].rolling(10).mean()
df["ma_20"] = df["close"].rolling(20).mean()

# Features adicionales (RSI y Bollinger Bands)
df["rsi"] = calculate_rsi(df["close"], 14)
df["bb_upper"] = df["ma_20"] + (df["volatility"] * 2)
df["bb_lower"] = df["ma_20"] - (df["volatility"] * 2)

# Target (precio del día siguiente)
df["target"] = df["close"].shift(-1)
df = df.dropna()

# Lista de features (ahora incluye las nuevas)
features = [
    "close",
    "volume",
    "volatility",
    "ma_5",
    "ma_10",
    "ma_20",
    "rsi",
    "bb_upper",
    "bb_lower",
]

x = df[features]
y = df["target"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, shuffle=False
)

model = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42)

model.fit(x_train, y_train)

preds = model.predict(x_test)
mae = mean_absolute_error(y_test, preds)
print(f"Mean Absolute Error: ${mae:.2f}")

# Comparar predicciones vs valores reales
plt.figure(figsize=(12, 6))
plt.plot(y_test.values, label='Precio Real', alpha=0.7)
plt.plot(preds, label='Predicción', alpha=0.7)
plt.legend()
plt.title('NVDA: Predicciones vs Precios Reales')
plt.xlabel('Días')
plt.ylabel('Precio ($)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Calcular error porcentual
mape = np.mean(np.abs((y_test.values - preds) / y_test.values)) * 100
print(f"Mean Absolute Percentage Error: {mape:.2f}%")