import streamlit as st
from docx import Document
from io import BytesIO
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import IsolationForest
from sentence_transformers import SentenceTransformer, util
from sklearn.ensemble import RandomForestRegressor
import os

st.set_page_config(
    page_title="Mano Elektra | Išmanus Gidas",
    page_icon="z",
    layout="wide",
    initial_sidebar_state="expanded"
)

VIDUTINE_KAINA = 0.24 

LT_MENESIAI = {
    1: 'Sausis', 2: 'Vasaris', 3: 'Kovas', 4: 'Balandis', 5: 'Gegužė', 6: 'Birželis',
    7: 'Liepa', 8: 'Rugpjūtis', 9: 'Rugsėjis', 10: 'Spalis', 11: 'Lapkritis', 12: 'Gruodis'
}


class DataManager:
    def __init__(self):
        self.base_path = os.path.dirname(os.path.abspath(__file__))
        self.parquet_file = os.path.join(self.base_path, "vartojimas_generacija_visi_objektai.parquet")
        self.kb_file = os.path.join(self.base_path, "ziniu_baze.txt")

    def load_knowledge_base(self):
        if not os.path.exists(self.kb_file): return []
        with open(self.kb_file, "r", encoding="utf-8") as f:
            return [line.strip() for line in f.readlines() if line.strip()]

    @st.cache_data
    def get_object_list(_self):

        if not os.path.exists(_self.parquet_file): return []
        try:
            df = pd.read_parquet(_self.parquet_file, columns=['obj_id'])
            return df['obj_id'].astype(str).unique().tolist()
        except: return []

    def load_consumption_data(self, target_obj_id):
        if not os.path.exists(self.parquet_file): return pd.DataFrame()
        try:
            df = pd.read_parquet(self.parquet_file)
            df['obj_id'] = df['obj_id'].astype(str)
            user_data = df[df['obj_id'] == str(target_obj_id)].copy()
            if user_data.empty: return pd.DataFrame()
            
            user_data['date_time'] = pd.to_datetime(user_data['date_time'])
            
            if user_data['date_time'].dt.tz is not None:
                user_data['date_time'] = user_data['date_time'].dt.tz_localize(None)

            user_data = user_data.sort_values('date_time')
            
            user_data = user_data[~((user_data['date_time'].dt.year == 2023) & (user_data['date_time'].dt.month == 8))]
            
            user_data['Mėnuo_Nr'] = user_data['date_time'].dt.month
            user_data['Metai'] = user_data['date_time'].dt.year
            user_data['Laikotarpis'] = user_data.apply(
                lambda x: f"{x['Metai']} {LT_MENESIAI[x['Mėnuo_Nr']]}", axis=1
            )
            
            user_data['SortKey'] = user_data['date_time'].dt.strftime('%Y-%m')
            user_data['Valanda'] = user_data['date_time'].dt.hour
            
            if 'g_kwh' not in user_data.columns:
                user_data['g_kwh'] = 0.0
            else:
                user_data['g_kwh'] = user_data['g_kwh'].fillna(0.0)

            return user_data
        except: return pd.DataFrame()

class NLPManager:
    def __init__(self):
        self.model_name = 'paraphrase-multilingual-MiniLM-L12-v2'
    
    @st.cache_resource
    def load_model(_self):
        return SentenceTransformer(_self.model_name)
    
    @st.cache_data
    def get_embeddings(_self, _model, texts):
        if not texts: return None
        return _model.encode(texts, convert_to_tensor=True)

    def find_answer(self, query, kb_texts, model, embeddings):
        if not kb_texts or embeddings is None: return "Nėra duomenų."
        query_vec = model.encode(query, convert_to_tensor=True)
        scores = util.cos_sim(query_vec, embeddings)[0]
        best_idx = np.argmax(scores.cpu().numpy())
        if scores[best_idx] < 0.25: return "Atsiprašau, informacijos nerasta."
        return kb_texts[best_idx]

    def generate_human_insight(self, df, anomalies):
        if df.empty: 
            return "Nėra duomenų analizei."
            
        total_eur = df['v_kwh'].sum() * VIDUTINE_KAINA
        
        df['hour'] = df['date_time'].dt.hour
        morning = df[(df['hour'] >= 6) & (df['hour'] < 12)]['v_kwh'].sum()
        day = df[(df['hour'] >= 12) & (df['hour'] < 18)]['v_kwh'].sum()
        evening = df[(df['hour'] >= 18) & (df['hour'] < 23)]['v_kwh'].sum()
        night = df[(df['hour'] >= 23) | (df['hour'] < 6)]['v_kwh'].sum()
        
        periods = {'Rytais': morning, 'Dieną': day, 'Vakarais': evening, 'Naktį': night}
        habit = max(periods, key=periods.get)
        
        text = f"**Jūsų vartojimas:**\n\n"
        text += f"Per visą laikotarpį elektra jums kainavo apie **{total_eur:.0f} €**.\n\n"
        text += f"**Aktyvumas:** Duomenys rodo, kad daugiausiai elektros suvartojate **{habit.lower()}**.\n"
        
        if not anomalies.empty:
            text += f"\n**Saugumas:** Fiksuota **{len(anomalies)}** neįprastų vartojimo šuolių (anomalijų). Patikrinkite 'Detali istorija' skiltį."
        else:
            text += "\n**Saugumas:** Vartojimas stabilus, anomalijų nerasta."
            
        return text

    def create_downloadable_report(self, df, anomalies, obj_id, forecast_mgr):
        total_kwh = df['v_kwh'].sum()
        total_eur = total_kwh * VIDUTINE_KAINA
        total_gen = df['g_kwh'].sum() if 'g_kwh' in df.columns else 0
        gen_value = total_gen * VIDUTINE_KAINA
        
        df['is_weekend'] = df['date_time'].dt.dayofweek >= 5
        weekend_avg = df[df['is_weekend']]['v_kwh'].mean()
        workday_avg = df[~df['is_weekend']]['v_kwh'].mean()
        
        lifestyle = "SAVAITGALIO režimas" if weekend_avg > workday_avg * 1.15 else "DARBO DIENŲ režimas"
        if workday_avg > 0 and 0.9 <= weekend_avg / workday_avg <= 1.1: lifestyle = "STABILUS režimas"

        df['month_num'] = df['date_time'].dt.month
        monthly_sums = df.groupby('month_num')['v_kwh'].sum().sort_values(ascending=False)
        top_3_months = monthly_sums.head(3).index.tolist()
        top_3_names = [LT_MENESIAI.get(m, str(m)) for m in top_3_months]
        top_months_str = ", ".join(top_3_names)

        doc = Document()
        doc.add_heading('IŠPLĖSTINĖ ELEKTROS VARTOJIMO ATASKAITA', 0)
        
        doc.add_paragraph(f'Vartotojo ID: {obj_id}')
        doc.add_paragraph(f'Generavimo data: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}')
        
        doc.add_heading('1. FINANSINĖ SUVESTINĖ (Istorija)', level=1)
        p = doc.add_paragraph()
        p.add_run(f'• Tarifas: {VIDUTINE_KAINA} €/kWh\n')
        p.add_run(f'• Iš viso suvartota: {total_kwh:.2f} kWh\n')
        p.add_run(f'• Apytikslė kaina: {total_eur:.2f} EUR')
        
        if total_gen > 0:
            doc.add_paragraph(f'Jūs esate gaminantis vartotojas. Sugeneravote {total_gen:.2f} kWh vertės (apie {gen_value:.2f} EUR).')

        doc.add_heading('2. ELGSENOS ANALIZĖ', level=1)
        
        doc.add_heading('A. Savaitės ritmas', level=2)
        doc.add_paragraph(f'Nustatytas profilis: {lifestyle}')
        
        if lifestyle == "SAVAITGALIO režimas":
            doc.add_paragraph('-> Ką tai reiškia: Jūsų elektros suvartojimas šeštadieniais ir sekmadieniais yra statistiškai didesnis nei darbo dienomis.')
            doc.add_paragraph('-> Patarimas: Jums gali būti naudingas elektros planas su diferencijuotu laiko tarifu (savaitgaliais elektra pigesnė).')
        elif lifestyle == "DARBO DIENŲ režimas":
            doc.add_paragraph('-> Ką tai reiškia: Jūs daugiau elektros vartojate pirmadieniais–penktadieniais. Tai dažnai pasitaiko dirbant iš namų.')
            doc.add_paragraph('-> Patarimas: Jums geriausiai tinka standartinis planas, nes savaitgalio nuolaidos jums atneštų mažai naudos.')
        else:
            doc.add_paragraph('-> Ką tai reiškia: Jūsų vartojimas yra tolygus visą savaitę.')
            doc.add_paragraph('-> Patarimas: Rinkitės planą su fiksuota kaina visą parą.')

        doc.add_heading('B. Sezoniškumas', level=2)
        doc.add_paragraph(f'Didžiausias vartojimas fiksuotas šiais mėnesiais: {top_months_str}.')
        doc.add_paragraph(f'Tai gali reikšti padidėjusį elektros energijos poreikį dėl sezoninių veiksnių, intensyvesnio buitinių ar šildymo prietaisų naudojimo.')

        doc.add_heading('3. PASKUTINIO MĖNESIO SAUGUMO ATASKAITA', level=1)
        
        last_date = df['date_time'].max()
        last_month_str = last_date.strftime('%Y-%m')
        last_month_anomalies = anomalies[anomalies['date_time'].dt.strftime('%Y-%m') == last_month_str]
        
        if last_month_anomalies.empty:
            doc.add_paragraph(f'Paskutinį mėnesį ({last_month_str}) neįprastų šuolių (anomalijų) nefiksuota.')
        else:
            count = len(last_month_anomalies)
            doc.add_paragraph(f'DĖMESIO: Paskutinį mėnesį ({last_month_str}) užfiksuota {count} anomalijų.')
            doc.add_paragraph('Dažniausiai pikai pasikartojo šiomis valandomis:')
            
            top_hours = last_month_anomalies['date_time'].dt.hour.value_counts().head(3)
            for hour, freq in top_hours.items():
                doc.add_paragraph(f'   - {hour}:00 val. (užfiksuota {freq} kartus)')
            
            doc.add_paragraph('Tai gali reikšti galingų prietaisų (orkaitės, boilerio) veikimą arba techninį gedimą, jei vartojimas tuo metu neturėjo būti didelis.')

        doc.add_heading('4. 2026 METŲ PROGNOZĖ (AI)', level=1)
        
        future_df = forecast_mgr.predict_next_year(df)
        pred_total_kwh = future_df['predicted_kwh'].sum()
        pred_total_eur = pred_total_kwh * VIDUTINE_KAINA
        
        p_forecast = doc.add_paragraph()
        p_forecast.add_run('Remiantis AI modeliu, prognozuojama:\n').bold = True
        p_forecast.add_run(f'• Numatomas 2026 m. suvartojimas: ~{pred_total_kwh:.0f} kWh\n')
        p_forecast.add_run(f'• Numatoma metinė kaina: ~{pred_total_eur:.0f} EUR')

        doc.add_heading('Mėnesinė prognozė:', level=2)
        future_monthly = future_df.groupby('month')['predicted_kwh'].sum()
        
        table = doc.add_table(rows=1, cols=3)
        hdr_cells = table.rows[0].cells
        hdr_cells[0].text = 'Mėnuo'
        hdr_cells[1].text = 'Prognozė (kWh)'
        hdr_cells[2].text = 'Kaina (€)'
        
        for m_num in range(1, 13):
            if m_num in future_monthly.index:
                m_kwh = future_monthly[m_num]
                m_eur = m_kwh * VIDUTINE_KAINA
                m_name = LT_MENESIAI.get(m_num, str(m_num))
                
                row_cells = table.add_row().cells
                row_cells[0].text = m_name
                row_cells[1].text = f"{m_kwh:.0f}"
                row_cells[2].text = f"{m_eur:.0f}"

        warning_p = doc.add_paragraph()
        warning_runner = warning_p.add_run('\nSVARBUS ĮSPĖJIMAS: Šie duomenys neatitiks realybės ir turėtų būti naudojami tik kaip "general guide" (bendros gairės). AI modelis negali numatyti orų pokyčių ar jūsų gyvenimo būdo pasikeitimų.')
        warning_runner.italic = True

        doc.add_paragraph('\n__________________________________________________')
        doc.add_paragraph('Generuota su „ElektrosGidas AI“ sistema.')

        buffer = BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        return buffer
    
class MLManager:
    def detect_anomalies(self, df):
        if df.empty: return pd.DataFrame()
        
        all_anomalies = []
        
        for month_key, month_data in df.groupby('SortKey'):
            
            if len(month_data) < 24: continue
            
            model = IsolationForest(contamination=0.01, random_state=42)
            
            data_to_fit = month_data[['v_kwh']].fillna(0)
            predictions = model.fit_predict(data_to_fit)
            
            monthly_mean = month_data['v_kwh'].mean()
            
            temp_df = month_data.copy()
            temp_df['anomaly'] = predictions
            
            real_anomalies = temp_df[
                (temp_df['anomaly'] == -1) & 
                (temp_df['v_kwh'] > monthly_mean * 2.0)
            ]
            
            if not real_anomalies.empty:
                all_anomalies.append(real_anomalies)
        
        if all_anomalies:
            return pd.concat(all_anomalies)
        else:
            return pd.DataFrame()

class ForecastingManager:
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)

    def _add_time_features(self, df):
        df = df.copy()
        
        minutes_in_day = 24 * 60
        df['minutes_from_midnight'] = df['date_time'].dt.hour * 60 + df['date_time'].dt.minute
        
        df['day_sin'] = np.sin(2 * np.pi * df['minutes_from_midnight'] / minutes_in_day)
        df['day_cos'] = np.cos(2 * np.pi * df['minutes_from_midnight'] / minutes_in_day)
        
        days_in_year = 365.25
        df['year_sin'] = np.sin(2 * np.pi * df['date_time'].dt.dayofyear / days_in_year)
        df['year_cos'] = np.cos(2 * np.pi * df['date_time'].dt.dayofyear / days_in_year)
        
        df['week_sin'] = np.sin(2 * np.pi * df['date_time'].dt.dayofweek / 7)
        df['week_cos'] = np.cos(2 * np.pi * df['date_time'].dt.dayofweek / 7)
        
        return df

    def predict_next_year(self, df):
        mask = (df['date_time'] >= '2023-09-01') & (df['date_time'] <= '2025-09-01')
        filtered_df = df.loc[mask]
        
        if filtered_df.empty:
            temp_df = df.set_index('date_time').sort_index()
        else:
            temp_df = filtered_df.set_index('date_time').sort_index()

        train_df = temp_df.resample('15min')['v_kwh'].sum().replace(0, np.nan).interpolate(method='time').reset_index().fillna(0)
        
        history_mean = train_df['v_kwh'].mean()
        history_std = train_df['v_kwh'].std()

        train_df_features = self._add_time_features(train_df)
        
        features = ['day_sin', 'day_cos', 'year_sin', 'year_cos', 'week_sin', 'week_cos']
        X = train_df_features[features]
        y = train_df_features['v_kwh']
        
        self.model.fit(X, y)
        
        start_date = pd.Timestamp("2026-01-01 00:00:00")
        end_date = pd.Timestamp("2026-12-31 23:45:00")
        future_dates = pd.date_range(start=start_date, end=end_date, freq='15min')
        
        future_df = pd.DataFrame({'date_time': future_dates})
        
        future_df['month'] = future_df['date_time'].dt.month
        
        future_df_features = self._add_time_features(future_df)
        
        future_df['predicted_kwh'] = self.model.predict(future_df_features[features])
        
        pred_mean = future_df['predicted_kwh'].mean()
        
        if pred_mean > 0:
            scale = history_mean / pred_mean
            if scale > 1.05 or scale < 0.95:
                future_df['predicted_kwh'] = future_df['predicted_kwh'] * scale
        
        noise = np.random.normal(0, history_std * 0.5, len(future_df)) 
        future_df['predicted_kwh'] += noise
        future_df['predicted_kwh'] = future_df['predicted_kwh'].clip(lower=0)
        
        return future_df
    
def main():
    data_mgr = DataManager()
    nlp_mgr = NLPManager()
    ml_mgr = MLManager()
    forecast_mgr = ForecastingManager()
    
    kb_text = data_mgr.load_knowledge_base()
    with st.spinner("Kraunama sistema..."):
        model = nlp_mgr.load_model()
        kb_embeddings = nlp_mgr.get_embeddings(model, kb_text)

    st.sidebar.header("Nustatymai")
    
    with st.spinner("Nuskaitomas vartotojų sąrašas..."):
        obj_ids = data_mgr.get_object_list()

    if not obj_ids:
        st.error("Nerasta jokių vartotojų duomenų faile.")
        st.stop()

    selected_id = st.sidebar.selectbox("Pasirinkite Vartotoją (ID)", obj_ids)
    
    with st.sidebar.expander("Iš kur tokios kainos?"):
        st.markdown("""
    **Iš kur atsiranda elektros sąskaita?**  
    Svarbiausia suprasti, kad mokame ne už tai, kiek *galingi* prietaisai (kW), o už tai, kiek *ilgai ir kaip dažnai* jie veikia (kWh). Net ir silpni prietaisai, tokie kaip šaldytuvas, Wi-Fi maršrutizatorius ar televizorius budėjimo režimu, sunaudoja nemažai elektros, nes veikia nuolat. Tuo tarpu galingi prietaisai (pvz., virdulys ar mikrobangė) sąskaitai didelės įtakos neturi, nes naudojami trumpai. Todėl didesnė sąskaita dažniausiai reiškia ne didesnę kainą, o didesnį suvartotų kWh kiekį – ypač žiemą, kai daugiau laiko praleidžiame namuose ir naudojame šildymą bei apšvietimą.

    ---

    **Paprastas realus pavyzdys (skaičiais)**  
    Paimkime įprastą televizorių. Jo galia yra apie **0,1 kW (100 W)**. Jei televizorius veikia **5 valandas per dieną**, per dieną jis sunaudoja **0,1 × 5 = 0,5 kWh**. Per mėnesį tai sudaro apie **15 kWh**, o esant maždaug **0,25 € už 1 kWh**, tai kainuoja apie **3,75 € per mėnesį**. Atrodo nedaug, tačiau kai namuose yra daug tokių nuolat naudojamų prietaisų, jų suvartojimas susideda ir galiausiai sudaro didelę elektros sąskaitos dalį.
    """)

    st.sidebar.markdown("---")
    st.sidebar.info("Sistema skirta elektros vartojimo įpročių analizei.")

    st.title("Elektros išnaudojimo analizė")
    
    df = data_mgr.load_consumption_data(selected_id)
    
    if df.empty:
        st.warning("Šiam vartotojui duomenų nerasta (arba pašalinta pagal filtrą).")
        st.stop()
        
    anomalies = ml_mgr.detect_anomalies(df)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Ataskaitos")
    
    docx_file = nlp_mgr.create_downloadable_report(df, anomalies, selected_id, forecast_mgr)
    
    st.sidebar.download_button(
        label="Atsisiųsti ataskaitą (.docx)",
        data=docx_file,
        file_name=f"Ataskaita_{selected_id}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        help="Sugeneruoti profesionalią Word ataskaitą su prognoze."
    )

    has_generation = df['g_kwh'].sum() > 0
        
    has_generation = df['g_kwh'].sum() > 0
    total_kwh = df['v_kwh'].sum()
    total_gen = df['g_kwh'].sum()
    estimated_cost = total_kwh * VIDUTINE_KAINA
    
    max_peak = df['v_kwh'].max()
    saved_money = total_gen * VIDUTINE_KAINA

    kainos_paaiskinimas = (
        f"Skaičiavimas: Suvartotas kiekis × Tarifas.\n\n"
        f"Formulė: {total_kwh:.0f} kWh × {VIDUTINE_KAINA} €/kWh = {estimated_cost:.0f} €.\n\n"
        f"Naudojamas vidutinis Lietuvos tarifas: {VIDUTINE_KAINA} €/kWh."
    )

    if has_generation:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(
            "Viso sumokėta", 
            f"{estimated_cost:.0f} €", 
            help=kainos_paaiskinimas
        )
        col2.metric("Suvartota (Tinklas)", f"{total_kwh:.0f} kWh")
        col3.metric("Sugeneruota (Saulė)", f"{total_gen:.0f} kWh", delta_color="normal")
        col4.metric("Sutaupyta (Saulė)", f"{saved_money:.0f} €", delta_color="inverse", help="Vertė, kurią sugeneravo jūsų elektrinė.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric(
            "Viso sumokėta", 
            f"{estimated_cost:.0f} €", 
            help=kainos_paaiskinimas
        )
        col2.metric("Suvartota", f"{total_kwh:.0f} kWh")
        col3.metric(
            "Maksimalus pikas", 
            f"{max_peak:.2f} kW", 
            delta_color="inverse", 
            help="Tai didžiausias elektros kiekis, suvartotas per vieną valandą visoje istorijoje."
        )

    st.markdown("---")

    tab_overview, tab_details, tab_forecast, tab_advisor = st.tabs([
        "Išlaidos ir Įpročiai", 
        "Detali istorija (Techninė)", 
        "Prognozė (2026)", 
        "AI Konsultantas"
    ])

    with tab_overview:
        st.subheader("Mėnesinės tendencijos")
        
        monthly_data = df.groupby(['SortKey', 'Laikotarpis'])[['v_kwh', 'g_kwh']].sum().reset_index()
        monthly_data['Kaina'] = monthly_data['v_kwh'] * VIDUTINE_KAINA
        monthly_data = monthly_data.sort_values('SortKey')
        
        monthly_data = monthly_data[(monthly_data['v_kwh'] > 0) | (monthly_data['g_kwh'] > 0)]

        fig_bar = go.Figure()
        
        fig_bar.add_trace(go.Bar(
            x=monthly_data['Laikotarpis'], 
            y=monthly_data['Kaina'], 
            name='Išlaidos (€)', 
            marker_color='#EF553B',
            customdata=monthly_data['v_kwh'],
            hovertemplate='<b>%{x}</b><br>Kaina: %{y:.2f} €<br>Suvartota: %{customdata:.0f} kWh<extra></extra>'
        ))

        if has_generation:
            gen_value = monthly_data['g_kwh'] * VIDUTINE_KAINA
            fig_bar.add_trace(go.Bar(
                x=monthly_data['Laikotarpis'], 
                y=gen_value, 
                name='Sutaupyta vertė (€)', 
                marker_color='#00CC96', 
                opacity=0.7,
                customdata=monthly_data['g_kwh'],
                hovertemplate='<b>%{x}</b><br>Vertė: %{y:.2f} €<br>Sugeneruota: %{customdata:.0f} kWh<extra></extra>'
            ))

        fig_bar.update_layout(barmode='group', xaxis_title=None, yaxis_title="Vertė (€)")
        st.plotly_chart(fig_bar, use_container_width=True)
        
        with st.expander("Ką tai reiškia? (Skaityti paaiškinimą)"):
            st.write("""
            Raudoni stulpeliai rodo, kiek eurų vertės elektros paėmėte iš tinklo.
            Jei turite saulės elektrinę, žali stulpeliai rodo, kiek eurų vertės energijos pagaminote.
            """)
        
        st.markdown("---")

        st.subheader("Jūsų paros ritmas")
        daily_profile = df.groupby('Valanda')[['v_kwh', 'g_kwh']].mean().reset_index()
        
        fig_line = go.Figure()
        
        fig_line.add_trace(go.Scatter(
            x=daily_profile['Valanda'], y=daily_profile['v_kwh'],
            fill='tozeroy', mode='none', name='Vartojimas iš tinklo',
            fillcolor='rgba(239, 85, 59, 0.5)', 
            hovertemplate='Valanda: %{x}:00<br>Vidutinis suvartojimas: %{y:.3f} kWh<extra></extra>'
        ))

        if has_generation:
            fig_line.add_trace(go.Scatter(
                x=daily_profile['Valanda'], y=daily_profile['g_kwh'],
                fill='tozeroy', mode='none', name='Gamyba (Saulė)',
                fillcolor='rgba(0, 204, 150, 0.5)',
                hovertemplate='Valanda: %{x}:00<br>Vidutinė gamyba: %{y:.3f} kWh<extra></extra>'
            ))

        fig_line.update_layout(xaxis=dict(tickmode='linear', dtick=2), xaxis_title="Valanda (0-23)", yaxis_title="kWh (Vidurkis)")
        st.plotly_chart(fig_line, use_container_width=True)
        
        with st.expander("Ką tai reiškia? (Skaityti paaiškinimą)"):
            st.write("""
            Šis grafikas rodo jūsų aktyvumą paros bėgyje.
            Raudona zona – kada vartojate elektrą.
            Žalia zona (jei gaminate) – kada jūsų elektrinė gamina daugiausiai energijos.
            """)

    with tab_details:
        st.subheader("Techninė analizė")
        st.write("Pasirinkite mėnesį detaliai peržiūrai.")
        
        available_months = df['Laikotarpis'].unique().tolist()
        sort_map = df[['Laikotarpis', 'SortKey']].drop_duplicates().set_index('Laikotarpis')['SortKey'].to_dict()
        available_months.sort(key=lambda x: sort_map.get(x, ""))
        
        if not available_months:
            st.warning("Nėra duomenų.")
        else:
            selected_month = st.selectbox("Pasirinkite mėnesį peržiūrai:", available_months, index=len(available_months)-1)
            
            month_df = df[df['Laikotarpis'] == selected_month]
            month_anomalies = anomalies[anomalies['Laikotarpis'] == selected_month]
            
            fig_raw = go.Figure()
            
            fig_raw.add_trace(go.Scatter(
                x=month_df['date_time'], y=month_df['v_kwh'], mode='lines',
                name='Suvartojimas', line=dict(color='#2E86C1', width=2)
            ))
            
            if has_generation and month_df['g_kwh'].sum() > 0:
                fig_raw.add_trace(go.Scatter(
                    x=month_df['date_time'], y=month_df['g_kwh'], mode='lines',
                    name='Generacija', line=dict(color='#00CC96', width=2)
                ))

            if not month_anomalies.empty:
                fig_raw.add_trace(go.Scatter(
                    x=month_anomalies['date_time'], y=month_anomalies['v_kwh'], mode='markers', 
                    name='Didelis šuolis', marker=dict(color='red', size=8, symbol='circle-open-dot', line=dict(width=2))
                ))
                
            fig_raw.update_layout(
                title=f"Detalus grafikas: {selected_month}",
                xaxis_title="Data", yaxis_title="kWh", hovermode="x unified"
            )
            st.plotly_chart(fig_raw, use_container_width=True)
            
            with st.expander("Ką tai reiškia? (Skaityti paaiškinimą)"):
                st.write("""
                Mėlyna linija – kiek paimate iš tinklo.
                Žalia linija (jei yra) – kiek pagaminote ir atidavėte į tinklą.
                Raudoni apskritimai – neįprastai dideli vartojimo šuoliai.
                """)
                
            if not month_anomalies.empty:
                st.warning(f"Šį mėnesį ({selected_month}) fiksuoti **{len(month_anomalies)}** didesni nei įprasta šuoliai.")
                
                st.dataframe(
                    month_anomalies[['date_time', 'v_kwh']].sort_values('date_time', ascending=False),
                    column_config={
                        "date_time": st.column_config.DatetimeColumn(
                            "Laikas (Data / Valanda)",
                            format="YYYY-MM-DD HH:mm"
                        ),
                        "v_kwh": st.column_config.NumberColumn(
                            "Šuolis (kWh)",
                            format="%.2f"
                        )
                    },
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success(f"Mėnesį ({selected_month}) suvartojimas buvo tolygus.")

    with tab_forecast:
        st.subheader("AI Ateities Prognozė (2026 metams)")
        st.markdown("Čia naudojamas **dirbtinis intelektas**, kad nuspėtų jūsų kitų metų sąskaitas, tai rezultatai yra apytiksli ir neturėtų būti naudojami kaip 100% tiksli prognozė !")
        
        if st.button("Generuoti 2026 m. prognozę"):
            with st.spinner("Treniruojamas modelis ir skaičiuojama ateitis..."):
                future_df = forecast_mgr.predict_next_year(df)
                
                future_monthly = future_df.groupby('month')['predicted_kwh'].sum().reset_index()
                future_monthly['Mėnuo'] = future_monthly['month'].apply(lambda x: LT_MENESIAI.get(x, str(x)))
                
                monthly_totals = df.groupby([
                    df['date_time'].dt.year.rename('year'), 
                    df['date_time'].dt.month.rename('month')
                ])['v_kwh'].sum().reset_index()
                
                history_avg = monthly_totals.groupby('month')['v_kwh'].mean().reset_index()
                history_avg.columns = ['month', 'history_kwh']
                
                comparison = pd.merge(future_monthly, history_avg, on='month', how='left')
                comparison['Mėnuo'] = comparison['month'].apply(lambda x: LT_MENESIAI.get(x, str(x)))
                
                fig_forecast = go.Figure()
                
                fig_forecast.add_trace(go.Bar(
                    x=comparison['Mėnuo'],
                    y=comparison['history_kwh'],
                    name='Jūsų istorinis vidurkis',
                    marker_color='#BDC3C7',
                    opacity=0.6,
                    customdata=comparison['history_kwh'] * VIDUTINE_KAINA,
                    hovertemplate='Mėnuo: %{x}<br>Vidurkis: %{y:.0f} kWh<br>Kaina: ~%{customdata:.0f} €<extra></extra>'
                ))
                
                fig_forecast.add_trace(go.Scatter(
                    x=comparison['Mėnuo'],
                    y=comparison['predicted_kwh'],
                    mode='lines+markers',
                    name='2026 Prognozė (AI)',
                    line=dict(color='#2E86C1', width=4),
                    customdata=comparison['predicted_kwh'] * VIDUTINE_KAINA,
                    hovertemplate='Mėnuo: %{x}<br>Prognozė: %{y:.0f} kWh<br>Kaina: ~%{customdata:.0f} €<extra></extra>'
                ))
                
                fig_forecast.update_layout(
                    title="2026 m. Prognozė vs Jūsų įprastas vartojimas",
                    yaxis_title="kWh / mėn.",
                    xaxis_title="Mėnuo",
                    legend=dict(orientation="h", y=1.1)
                )
                st.plotly_chart(fig_forecast, use_container_width=True)
                
                total_2026 = future_df['predicted_kwh'].sum()
                cost_2026 = total_2026 * VIDUTINE_KAINA
                
                st.success(f"Prognozuojama, kad 2026 metais iš viso suvartosite apie **{total_2026:.0f} kWh**.")
                st.info(f"Numatoma metinė kaina: ~**{cost_2026:.0f} €**.")

    with tab_advisor:
        st.subheader("AI Įžvalgos ir Pagalba")
        
        col_ai_1, col_ai_2 = st.columns([1, 1])
        
        with col_ai_1:
            st.markdown("### Jūsų duomenų analizė")
            insight_text = nlp_mgr.generate_human_insight(df, anomalies)
            st.info(insight_text)
            
        with col_ai_2:
            st.markdown("### Išmanusis asistentas")
            st.caption("Užduokite klausimą apie elektros rinką, kainas ar sąvokas.")
            
            with st.form(key='chat_form'):
                user_question = st.text_input("Jūsų klausimas:", placeholder="Pvz.: Kas sudaro elektros kainą?")
                submit_button = st.form_submit_button(label='Gauti atsakymą')
                
                if submit_button:
                    if not user_question:
                        st.warning("Įrašykite klausimą.")
                    elif not kb_text:
                        st.error("Nepavyko užkrauti žinių bazės failo 'ziniu_baze.txt'.")
                    else:
                        with st.spinner("AI ieško atsakymo..."):
                            answer = nlp_mgr.find_answer(user_question, kb_text, model, kb_embeddings)
                        st.success(f"**Atsakymas:**\n\n{answer}")

if __name__ == "__main__":
    main()