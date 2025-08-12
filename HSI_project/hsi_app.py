import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from datetime import date, timedelta

#--- 核心函式：下載數據、訓練模型並預測未來 ---
def fetch_train_and_predict(ticker, start_date_str, future_end_date_str):
    # 1. 下載數據 (加入了強大的錯誤處理)
    try:
        # 我們將下載從指定開始日期到今天的所有數據
        today_str = date.today().strftime('%Y-%m-%d')
        data = yf.download(ticker, start=start_date_str, end=today_str)

#檢查是否成功下載數據
        if data.empty:
            st.error(f"錯誤：無法下載股票代碼 '{ticker}' 的數據。")
            st.error("可能原因：網路問題、股票代碼輸入錯誤、或該股票在此期間沒有數據。")
            return None, None # 回傳空值，表示失敗

    except Exception as e:
        st.error(f"下載數據時發生網路或其他錯誤：{e}")
        return None, None

    # 2. 準備數據用於模型訓練
    data = data.rename(columns={'Close': 'Actual_Price'})
    data = data[['Actual_Price']].dropna()
    data['Time'] = np.arange(len(data.index))

#訓練模型
    X = data[['Time']]
    y = data['Actual_Price']
    model = LinearRegression()
    model.fit(X, y)

    # 4. 創造未來的日期和時間值
    last_date = data.index[-1]
    last_time_value = data['Time'].iloc[-1]
    future_dates = pd.date_range(start=last_date + timedelta(days=1), end=future_end_date_str, freq='B')

    if len(future_dates) == 0:
        return data, None

    future_time_values = np.arange(last_time_value + 1, last_time_value + 1 + len(future_dates))
    future_df = pd.DataFrame(index=future_dates, data={'Time': future_time_values})

    # 5. 對未來進行預測
    future_predictions = model.predict(future_df[['Time']])
    future_df['Predictions'] = future_predictions

    return data, future_df

#--- Streamlit 網頁介面 ---
st.title('全自動股票趨勢預測 App')

#--- 加入股票代碼輸入框 ---
st.write("請在下方輸入您想分析的股票代碼，然後點擊按鈕。")
ticker_input = st.text_input('股票代碼 (例如: ^HSI, 2800.HK, AAPL, GOOG)', value='^HSI')

if st.button('開始分析與預測'):
    with st.spinner('正在從 Yahoo Finance 下載數據並進行模型訓練，請稍候...'):
        # 執行我們的核心函式
        historical_data, future_predictions = fetch_train_and_predict(
            ticker=ticker_input,
            start_date_str='2020-01-01', # 從 2020 年開始分析
            future_end_date_str='2025-12-31' # 預測到 2025 年底
        )

    # 只有在成功獲取數據後，才顯示圖表和表格
    if historical_data is not None:
        st.success(f"成功分析股票 '{ticker_input}' 並完成未來預測！")

#--- 視覺化結果 ---
        st.subheader('預測結果視覺化')
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=historical_data.index, y=historical_data['Actual_Price'], mode='lines', name='歷史價格'))

        if future_predictions is not None:
            fig.add_trace(go.Scatter(x=future_predictions.index, y=future_predictions['Predictions'], mode='lines', name='未來趨勢預測', line=dict(color='red', dash='dash')))

        fig.update_layout(
            title_text=f'{ticker_input}: 歷史價格 vs. 未來預測',
            xaxis_title='日期',
            yaxis_title='收盤價'
        )
        st.plotly_chart(fig)

        if future_predictions is not None:
            st.subheader('未來預測數據詳情')
            st.dataframe(future_predictions[['Predictions']])