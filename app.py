from flask import Flask, render_template, request, jsonify
import yfinance as yf
import pandas as pd
from qnn_model import QuantumBanditQNN

app = Flask(__name__)

# Default list of tickers
TICKERS = ['AAPL', 'GOOGL', 'TSLA', 'AMZN', 'MSFT', 'NVDA']

@app.route('/')
def index():
    return render_template('index.html', tickers=TICKERS)

@app.route('/api/analyze', methods=['POST'])
def analyze():
    data = request.json
    selected_tickers = data.get('tickers', [])
    period = "1y" # Fetch 1 year to ensure deep training data
    
    response_data = []
    qnn = QuantumBanditQNN()

    for ticker in selected_tickers:
        try:
            # Fetch data
            df = yf.download(ticker, period=period, progress=False)
            if df.empty: continue
            
            # Handle yfinance multi-index format
            if isinstance(df.columns, pd.MultiIndex):
                prices = df['Close'][ticker].values
            else:
                prices = df['Close'].values
            
            # Get Dates for X-Axis (Last 30 days)
            dates = df.index[-30:].strftime('%Y-%m-%d').tolist()
            
            # Run Quantum Model
            q_probs, c_probs = qnn.get_analysis(prices, lookback_days=30)
            
            if len(q_probs) == 30:
                # Latest single values for the Bar Chart
                current_q = q_probs[-1]
                current_c = c_probs[-1]
                
                response_data.append({
                    'ticker': ticker,
                    'dates': dates,
                    'history': {
                        'quantum': q_probs,
                        'classical': c_probs
                    },
                    'latest': {
                        'quantum': round(current_q, 3),
                        'classical': round(current_c, 3),
                        'price': round(float(prices[-1]), 2)
                    }
                })
                
        except Exception as e:
            print(f"Error processing {ticker}: {e}")
            continue

    return jsonify(response_data)

if __name__ == '__main__':
    app.run(debug=True)