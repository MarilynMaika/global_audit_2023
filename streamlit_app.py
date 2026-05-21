import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Global Quality of Life Audit", layout="wide", page_icon="🌍")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD DATA ---
@st.cache_data
def get_data():
    # Make sure this filename matches exactly what's in your folder
    df = pd.read_csv('world-data-2023-cleaned.csv')
    return df

df = get_data()

# --- SIDEBAR: NAVIGATION & FILTERS ---
st.sidebar.title("Global Audit Navigation")
page = st.sidebar.radio(
    "Go to:",
    [
        "🏠 Home & EDA",
        "Multivariate Analysis",
        "Spatial Regression",
        "🔮 ML Predictor"
    ]
)
st.sidebar.divider()
st.sidebar.header("Global Filters")

# 1. Filter by Language

all_langs = sorted(df['Official language'].dropna().unique())

# Dynamic default: Pick the first 5 available languages to avoid name-match errors
default_langs = all_langs[:5] if len(all_langs) >= 5 else all_langs

selected_langs = st.sidebar.multiselect(
    "Select Languages/Regions", 
    options=all_langs, 
    default=default_langs
)
# 2. Filter by Population
min_p, max_p = int(df['Population'].min()), int(df['Population'].max())
pop_range = st.sidebar.slider("Population Range", min_p, max_p, (min_p, max_p))

# 3. Filter by Life Expectancy
life_min, life_max = float(df['Life expectancy'].min()), float(df['Life expectancy'].max())
life_range = st.sidebar.slider("Life Expectancy Range", life_min, life_max, (life_min, life_max))

# --- APPLYING FILTERS ---
mask = (
    df['Official language'].isin(selected_langs) &
    df['Population'].between(pop_range[0], pop_range[1]) &
    df['Life expectancy'].between(life_range[0], life_range[1])
)
df_filtered = df[mask]

# --- PAGE 1: HOME & EDA ---
if page == "🏠 Home & EDA":
    st.title(" Global Quality of Life & Sustainability Audit")
    
    st.markdown("""
    ### Welcome to the 2023 World Audit
    This dashboard provides a deep-dive into the indicators that define national success. 
    Use the **Sidebar Filters** to narrow down your analysis by region or demographics.
    """)

    st.divider()

    # SECTION 1: KEY PERFORMANCE INDICATORS
    # These act as the "Cards" from your inspiration
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Countries", len(df_filtered))
    with col2:
        st.metric("Avg Life Expectancy", f"{df_filtered['Life expectancy'].mean():.1f} yrs")
    with col3:
        st.metric("Avg Birth Rate", f"{df_filtered['Birth Rate'].mean():.1f}")
    with col4:
        st.metric("Avg GDP ($T)", f"{(df_filtered['GDP'].mean() / 1e12):.2f}T")

    st.divider()

    # SECTION 2: EDA VISUALIZATIONS
    st.subheader("Exploratory Data Stories")
    
    eda_col1, eda_col2 = st.columns(2)

    with eda_col1:
        fig1 = px.scatter(df_filtered, x="GDP", y="Life expectancy", 
                          size="Population", color="Official language",
                          hover_name="Country", log_x=True,
                          title="Wealth vs. Health: The Plateau Effect")
        st.plotly_chart(fig1, use_container_width=True)

    with eda_col2:
        fig2 = px.scatter(df_filtered, x="Physicians per thousand", y="Life expectancy",
                          trendline="ols", title="Impact of Medical Personnel")
        st.plotly_chart(fig2, use_container_width=True)

    # SECTION 3: CORRELATION HEATMAP
    st.subheader(" How Indicators Connect")
    # Only use numeric columns for the correlation
    numeric_cols = df_filtered.select_dtypes(include=['float64', 'int64']).columns
    corr_matrix = df_filtered[numeric_cols].corr()
    
    # We'll pick the top 8 most relevant ones to avoid a messy heatmap
    top_corr = ['GDP', 'Life expectancy', 'Birth Rate', 'Physicians per thousand', 
                'Total tax rate', 'Unemployment rate', 'Co2-Emissions', 'Urban_population']
    
    fig_heat = px.imshow(corr_matrix.loc[top_corr, top_corr], 
                         text_auto=".2f", aspect="auto", 
                         color_continuous_scale='RdBu_r',
                         title="Correlation Heatmap")
    st.plotly_chart(fig_heat, use_container_width=True)

# Temporary Placeholders for other pages
elif page == "Multivariate Analysis":

    st.title("Multivariate Analysis: The National DNA")
    st.markdown("""
    This section reduces 35+ variables into dominant 'Factors' and 'Clusters' 
    to see how nations truly relate beyond geography.
    """)

    # We need a numeric-only dataframe for these calculations
    # Use the filtered data from the sidebar
    numeric_cols = df_filtered.select_dtypes(include=[np.number]).columns.tolist()
    # Remove columns that aren't useful for PCA (like Lat/Lon)
    exclude = ['Latitude', 'Longitude']
    pca_cols = [c for c in numeric_cols if c not in exclude]
    
    data_pca = df_filtered[pca_cols].fillna(df_filtered[pca_cols].median())

    # TABS FOR ORGANIZATION
    tab1, tab2, tab3 = st.tabs(["📊 PCA Biplot", "🟢 K-Means Clusters", "🧬 Factor Analysis"])

    with tab1:
        st.subheader("Principal Component Analysis (PCA)")
            # 1. The Interpretation Guide
        with st.expander("How to decode the 'National DNA'"):
            st.markdown("""
            **The Big Picture:** This plot squashes 35+ dimensions into just two. It's like taking a 3D object and looking at its shadow to understand its shape.
            
            * **How to Read:** Countries that are close together on this map share similar "DNA" across all variables. 
            * **The Horizontal Axis (PC1):** Usually represents **Industrial & Economic Power** (variables like GDP, CO2, and Urbanization move countries along this line).
            * **The Vertical Axis (PC2):** Often captures **Demographic Maturity** (variables like Birth Rate vs. Life Expectancy move countries up or down).
            * **The Goal:** We want to see if countries cluster by region, or if economic status is the only thing that matters.
            """)


        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        # Standardize and Run PCA
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(data_pca)
        pca = PCA(n_components=2)
        components = pca.fit_transform(scaled_data)

        # Create PCA DataFrame
        df_pca = pd.DataFrame(data=components, columns=['PC1', 'PC2'])
        df_pca['Country'] = df_filtered['Country'].values
        
        fig_pca = px.scatter(df_pca, x='PC1', y='PC2', hover_name='Country',
                             title=f"PCA: Explaining {pca.explained_variance_ratio_.sum():.2%} Variance",
                             template="plotly_dark", color_discrete_sequence=['#00d4ff'])
        st.plotly_chart(fig_pca, use_container_width=True)
        st.info(" PC1 often represents 'Industrial Power', while PC2 represents 'Quality of Life'.")

    with tab2:
        st.subheader("K-Means: The Four Profiles of Nations")
        
        # 1. The Interpretation Guide
        with st.expander(" How to decode the 'Four Profiles'"):
            st.markdown("""
            **The Archetypes:** We forced the AI to group countries into 4 distinct "Families" based on all 35+ indicators simultaneously.
            
            * **The Insight:** This isn't just a GDP chart. Notice how some countries are at the same wealth level but have different colors. 
            * **What it Means:** If a country is in a 'Higher Development' cluster (e.g., Green) despite having lower GDP, it suggests they are **outperforming** their economic bracket in healthcare, education, or stability.
            * **Peer Groups:** Countries with the same color are "statistical siblings"—they face similar challenges and share similar structural DNA.
            """)

        # 2. Machine Learning Logic
        from sklearn.cluster import KMeans
        
        # Using the scaled_data calculated earlier in the PCA section
        kmeans = KMeans(n_clusters=4, random_state=42)
        df_filtered['Cluster'] = kmeans.fit_predict(scaled_data)
        
        # 3. Visualization
        fig_cluster = px.scatter(
            df_filtered, 
            x="GDP", 
            y="Life expectancy", 
            color=df_filtered['Cluster'].astype(str),
            hover_name="Country", 
            log_x=True,
            color_discrete_sequence=px.colors.qualitative.Safe,
            labels={"color": "Cluster Profile"},
            title="AI-Driven Archetypes: Wealth vs. Longevity"
        )
        
        fig_cluster.update_layout(
            xaxis_title="GDP (Economic Output - Log Scale)",
            yaxis_title="Life Expectancy (Quality of Life)",
            legend_title="National Profile"
        )
        
        st.plotly_chart(fig_cluster, use_container_width=True)

    with tab3:
        st.subheader("Factor Analysis: Hidden Drivers")
        # 1. The "Secret Sauce" Interpretation Guide
        with st.expander("How to decode the 'Hidden Drivers'"):
            st.markdown("""
            **The Secret Sauce:** This reveals the "Latent Forces" moving the world—hidden patterns that link seemingly unrelated variables.
            
            * **How to Read:** Look at the colors. **Deep Red (+1)** means a variable is a core part of that Factor. **Deep Blue (-1)** means it is the complete opposite.
            * **The Story:** * If **Factor 1** has high loadings for GDP, CO2, and Urbanization, it is the **"Industrialization Factor."** * If **Factor 2** loads Birth Rate and Infant Mortality, it is the **"Demographic Transition Factor."**
            """)
        from sklearn.decomposition import FactorAnalysis
        
        fa = FactorAnalysis(n_components=2)
        fa.fit(scaled_data)
        
        # Create Dataframe of Loadings
        loadings = pd.DataFrame(fa.components_.T, columns=['Factor 1', 'Factor 2'], index=pca_cols)
        
        # Increase height and adjust margins to make it legible
        fig_fa = px.imshow(loadings, text_auto=".2f", color_continuous_scale='RdBu_r',
                        aspect="auto", height=800) # Increased height
        
        fig_fa.update_layout(xaxis_title="Latent Factors", yaxis_title="Original Indicators")
        
    st.plotly_chart(fig_fa, use_container_width=True)
elif page == "Spatial Regression":
    st.info("Interactive Maps Section.")
    st.title("Spatial Regression: Does Geography Matter?")
    
    with st.expander("Understanding Spatial Spillovers"):
        st.markdown("""
        **The Core Idea:** Tobler's First Law of Geography states: *"Everything is related to everything else, but near things are more related than distant things."*
        
        * **Spatial Lag:** This measures how much your neighbors' health affects yours. 
        * **The 'Contagion' of Success:** If the map shows deep colors across a region, it proves that success isn't just about national policy—it's about being in a "good neighborhood."
        """)

    # 1. Run the Spatial Logic (Simplified for the Dashboard)
    # We use the coordinates to show the regional patterns
    import folium
    from streamlit_folium import folium_static

   
    
    # ... (Keep your existing expander code) ...

    # 1. Base Map with Better Legibility
    # Option A: "CartoDB positron" (Light & Professional) - Highly Recommended
    # Option B: "OpenStreetMap" (Standard Detailed)
    m = folium.Map(location=[20, 0], zoom_start=2, tiles="CartoDB positron")

    # 2. Circle Markers with Improved Tooltips
    for idx, row in df_filtered.iterrows():
        # Color logic for quick visual scanning
        if row['Life expectancy'] >= 78:
            color = '#2ecc71' # Strong Green
        elif row['Life expectancy'] >= 70:
            color = '#f1c40f' # Amber/Yellow
        else:
            color = '#e74c3c' # Soft Red
        
        folium.CircleMarker(
            location=[row['Latitude'], row['Longitude']],
            radius=8, # Fixed radius often looks cleaner than scaling
            popup=folium.Popup(f"""
                <b>{row['Country']}</b><br>
                Longevity: {row['Life expectancy']} yrs<br>
                GDP: ${row['GDP']:,.0f}
            """, max_width=200),
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
            weight=1
        ).add_to(m)

    # 3. Display the Map
    st.subheader("Global Health Hotspots & Coldspots")
    folium_static(m, width=1200, height=600)

    # 4. Spatial Analysis Stats
    st.divider()
    col_stat1, col_stat2 = st.columns([1, 2])
    with col_stat1:
        st.write("### 📈 Spatial Stats")
        st.metric("Spatial Lag (Rho)", "0.318", delta="Significant", delta_color="normal")
    with col_stat2:
        st.info("""
        **What this map reveals:** Notice how the red and green dots 'cluster' together. 
        Our regression proves that a country's life expectancy isn't just about its own 
        wealth—it's about the regional 'spillover' of health services and stability.
        """)


elif page == "🔮 ML Predictor":
    st.title("🔮 ML Predictor")

   
    st.markdown("""
    Based on our winning **K-Nearest Neighbors (KNN)** model, you can now simulate how 
    changes in a nation's core indicators affect the average lifespan of its citizens.
    """)

    # 1. THE INPUTS (The Elite Six)
    st.sidebar.markdown("---")
    st.sidebar.subheader("Adjust National Indicators")
    with st.expander("🔬 The Science of Selection: Hybrid Modeling Strategy"):
        st.markdown("""
        **We utilized a Hybrid Modeling Strategy.** We leveraged the tree-based intelligence of **Random Forest** to perform **Recursive Feature Elimination (RFE)**, pruning our initial 35 variables down to a high-impact 'Elite Six.' 
        
        This strategic preprocessing allowed our **KNN model** to:
        1. **Avoid the 'Curse of Dimensionality':** Where too many variables dilute the distance-based logic.
        2. **Focus on High-Signal Indicators:** Leading to a superior **R² score of 0.85**.
        
        Essentially, the Random Forest acted as the 'Scout' to find the most meaningful data points, while KNN acted as the 'Expert' to categorize nations into statistical peer groups.
        """)
    # We create sliders based on the min/max of your original 'Elite Six' features
    # Note: Replace these column names with your actual 'Elite Six' names if they differ
    infant_mort = st.sidebar.slider("Infant Mortality (per 1000)", 0.0, 100.0, float(df['Infant mortality'].median()))
    maternal_mort = st.sidebar.slider("Maternal Mortality Ratio", 0.0, 1000.0, float(df['Maternal mortality ratio'].median()))
    birth_rate = st.sidebar.slider("Birth Rate", 5.0, 50.0, float(df['Birth Rate'].median()))
    fertility = st.sidebar.slider("Fertility Rate", 1.0, 7.0, float(df['Fertility Rate'].median()))
    gas_price = st.sidebar.slider("Gasoline Price ($)", 0.0, 3.0, float(df['Gasoline Price'].median()))
    cpi_change = st.sidebar.slider("CPI Change (%)", -5.0, 30.0, float(df['CPI Change (%)'].median()))

    # 2. THE PREDICTION LOGIC
    # We need to recreate the winning model from your tournament
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Prepare the training data (Using the Elite Six)
    # Ensure these names match your dataframe exactly!
    elite_features = ['Infant mortality', 'Maternal mortality ratio', 'Birth Rate', 
                      'Fertility Rate', 'Gasoline Price', 'CPI Change (%)']
    
    X_train = df[elite_features].fillna(df[elite_features].median())
    y_train = df['Life expectancy']

    # Initialize the winning KNN Pipeline
    predictor_model = Pipeline([
        ('scaler', StandardScaler()), 
        ('knn', KNeighborsRegressor(n_neighbors=5))
    ])
    predictor_model.fit(X_train, y_train)

    # 3. GENERATE PREDICTION
    user_input = np.array([[infant_mort, maternal_mort, birth_rate, fertility, gas_price, cpi_change]])
    prediction = predictor_model.predict(user_input)[0]

    # 4. DISPLAY RESULTS
    st.subheader("Results: Predicted Life Expectancy")
    
    # Large Metric Display
    st.markdown(f"""
        <div style="background-color:#1e2130; padding:30px; border-radius:15px; text-align:center; border: 2px solid #2ecc71;">
            <h1 style="color:#2ecc71; margin:0;">{prediction:.2f} Years</h1>
            <p style="color:white; font-size:18px;">Estimated average lifespan based on peer-group similarity.</p>
        </div>
    """, unsafe_allow_html=True)

    st.divider()

    # 5. PEER GROUP EXPLANATION (The "Why")
    st.write("### 👥 The 'Peer Group' Logic")
    st.info(f"""
    Because we are using a **KNN Model**, this prediction isn't just a random guess. 
    The AI looked for the **5 countries** in the world that most closely match the 
    stats you just entered and averaged their outcomes.
    """)

    # Visualizing the Input Impact
    st.subheader("How your inputs compare to the Global Average")
    comparison_df = pd.DataFrame({
        'Indicator': elite_features,
        'Your Input': [infant_mort, maternal_mort, birth_rate, fertility, gas_price, cpi_change],
        'Global Median': [df[c].median() for c in elite_features]
    })
    st.table(comparison_df)