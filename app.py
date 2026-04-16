import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_plotly, plot_components_plotly
import plotly.graph_objects as go
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

st.set_page_config(page_title="Finalna Analiza sa Prophet-om", layout="wide")
st.title("🔬 Analiza i Demonstracija Prophet Modela")

@st.cache_data
def load_and_preprocess_data(path):
    try:
        df = pd.read_csv(path)
        df = df[['datetime', 'delta_e', 't_amb']].copy()
        df = df.rename(columns={'datetime': 'ds', 'delta_e': 'y', 't_amb': 't_amb'})
        df['ds'] = pd.to_datetime(df['ds'])
        df.set_index('ds', inplace=True)
        
        df_resampled = df.resample('H').agg({
            'y': 'sum', 
            't_amb': 'mean' 
        })
        
        df_resampled.interpolate(method='linear', inplace=True)
        df_resampled.reset_index(inplace=True)
        df_resampled.dropna(inplace=True)

        return df_resampled
    except FileNotFoundError:
        st.error(f"GREŠKA: Fajl '{path}' nije pronađen. Proverite da li je 'xai4heat_scada_L4_processed.csv' u istom direktorijumu.")
        return None

df_original = load_and_preprocess_data('xai4heat_scada_L4_processed.csv')

if df_original is not None:

    st.sidebar.header("Podešavanja Eksperimenta")
    periods_input = st.sidebar.slider('Period predikcije (dani):', 30, 365, 90)
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Preprocesiranje")
    remove_outliers = st.sidebar.checkbox("Ukloni ekstremne autlajere u potrošnji", value=True)
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("Podešavanje Modela")
    use_nonlinear_reg = st.sidebar.checkbox("Koristi nelinearni regresor (t_amb^2)", value=True)
    seasonality_mode = st.sidebar.selectbox("Mod sezonalnosti:", ('additive', 'multiplicative'), index=1)
    changepoint_scale = st.sidebar.slider("Fleksibilnost trenda:", 0.01, 0.5, 0.05, 0.01)

    df_processed = df_original.copy()
    
    if remove_outliers:
        st.header("1. Preprocesiranje: Uklanjanje Autlajera")
        Q1 = df_processed['y'].quantile(0.25)
        Q3 = df_processed['y'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_before = df_processed[(df_processed['y'] < lower_bound) | (df_processed['y'] > upper_bound)]
        num_outliers = len(outliers_before)
        
        df_processed['y'] = np.clip(df_processed['y'], lower_bound, upper_bound)
        st.info(f"Pronađeno i ograničeno **{num_outliers}** ekstremnih vrednosti u potrošnji (autlajera) korišćenjem IQR metode (Granice: [{lower_bound:.2f}, {upper_bound:.2f}]).")
    
    if use_nonlinear_reg:
        df_processed['t_amb_sq'] = df_processed['t_amb']**2
        regressors_to_add = ['t_amb', 't_amb_sq']
    else:
        regressors_to_add = ['t_amb']

    st.header("2. Treniranje finalnog modela")
    with st.spinner('Treniranje modela...'):
        model = Prophet(
            seasonality_mode=seasonality_mode, 
            changepoint_prior_scale=changepoint_scale,
            daily_seasonality=True 
        )
        for reg in regressors_to_add: model.add_regressor(reg)
        model.fit(df_processed)

    with st.spinner('Kreiranje predikcije...'):
        future = model.make_future_dataframe(periods=periods_input, freq='D')
        
        df_history_indexed = df_processed.set_index('ds')
        
        for reg in regressors_to_add:
            future = pd.merge(future, df_processed[['ds', reg]], on='ds', how='left')
            
            def get_last_year_value(date, reg_name):
                 try: return df_history_indexed.asof(date - pd.Timedelta(days=365))[reg_name]
                 except (TypeError, KeyError, IndexError): return np.nan

            future_dates_mask = future[reg].isnull()
            future.loc[future_dates_mask, reg] = future.loc[future_dates_mask, 'ds'].apply(lambda x: get_last_year_value(x, reg))
            
            future[reg].fillna(method='ffill', inplace=True)
            future[reg].fillna(method='bfill', inplace=True)
            
        forecast = model.predict(future)

    st.header("3. Finalni rezultati i ocena tačnosti")
    results = pd.merge(df_processed, forecast[['ds', 'yhat']], on='ds', how='inner')
    y_true, y_pred = results['y'], results['yhat']
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    def mean_absolute_percentage_error(y_true, y_pred):
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        non_zero_mask = y_true != 0
        if not np.any(non_zero_mask): return 0
        return np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100
        
    mape = mean_absolute_percentage_error(y_true, y_pred)
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("R²", f"{r2:.3f}")
    col2.metric("MAPE", f"{mape:.2f}%")
    col3.metric("MAE", f"{mae:.2f}")
    col4.metric("RMSE", f"{rmse:.2f}")

    st.subheader("Vizuelno poređenje stvarnih i predviđenih vrednosti")
    
    fig_compare = go.Figure()
    fig_compare.add_trace(go.Scatter(x=results['ds'], y=results['y'], mode='lines', name='Stvarne vrednosti', line=dict(color='blue')))
    fig_compare.add_trace(go.Scatter(x=results['ds'], y=results['yhat'], mode='lines', name='Predviđene vrednosti', line=dict(color='red', dash='dash')))
    fig_compare.update_layout(title="Poređenje Stvarnih i Predviđenih Vrednosti", xaxis_title="Datum", yaxis_title="Potrošnja Energije (y)")
    st.plotly_chart(fig_compare, use_container_width=True)
    
    st.subheader("Predikcija i komponente modela")
    
    fig1 = plot_plotly(model, forecast)
    fig1.update_layout(title="Prophet Predikcija Potrošnje Energije")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = plot_components_plotly(model, forecast)
    fig2.update_layout(title="Komponente Modelne Deompozicije")
    st.plotly_chart(fig2, use_container_width=True)
    
else:
    st.warning("Aplikacija ne može da nastavi jer podaci nisu uspešno učitani. Uverite se da je 'xai4heat_scada_L4_processed.csv' prisutan.")