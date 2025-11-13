import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score, confusion_matrix, classification_report, \
    silhouette_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.impute import SimpleImputer

# --- Page Config ---
st.set_page_config(
    page_title="Indian Agriculture ML Dashboard",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Metric Calculation ---
def adjusted_r2(r2, n, k):
    """Calculates Adjusted R-squared."""
    if (n - k - 1) <= 0:
        return r2  # Avoid division by zero or nonsensical results
    return 1 - (1 - r2) * (n - 1) / (n - k - 1)


# --- Data Loading and Caching ---
@st.cache_data(show_spinner="Loading and preparing data...")
def load_data():
    """
    Loads, cleans, pivots, and merges the fertilizer and crop production datasets.
    This is the core data preparation step.
    """
    try:
        # Load primary dataset (fertilizer consumption)
        df_fertilizer = pd.read_csv("dataset.csv")
    except FileNotFoundError:
        st.error("Error: dataset.csv not found. Please add it to the project directory.")
        return None, None
    try:
        # Load secondary dataset (crop production)
        df_crop = pd.read_csv("crop_production.csv")
    except FileNotFoundError:
        st.error("Error: crop_production.csv not found. Please make sure it's in the project directory.")
        return None, None

    # --- 1. Clean Fertilizer Data (dataset.csv) ---
    df_fertilizer['Year'] = df_fertilizer['Year'].str.extract(r'(\d{4})').astype(int)
    df_fertilizer['Nutrient_Name'] = df_fertilizer['Plant Nutrients'].str.extract(r'([A-Za-z\s]+)\(',
                                                                                  expand=False).str.strip()
    df_fertilizer['Nutrient_Short'] = df_fertilizer['Plant Nutrients'].str.extract(r'\((.*?)\)', expand=False)
    df_fertilizer['Nutrient'] = np.where(df_fertilizer['Nutrient_Short'].notnull(),
                                         df_fertilizer['Nutrient_Short'],
                                         df_fertilizer['Nutrient_Name'])
    df_fertilizer.rename(columns={
        "Estimated Consumption (UOM:Kg/Ha(KilogramperHectare)), Scaling Factor:1": "Consumption_Kg_Ha",
        "State Or Zone": "State"
    }, inplace=True)

    # --- 2. Pivot Fertilizer Data ---
    df_nutrients = df_fertilizer.pivot_table(
        index=['Year', 'State'],
        columns='Nutrient',
        values='Consumption_Kg_Ha',
        aggfunc='sum'
    ).reset_index()
    df_nutrients.rename(columns={'P2O5': 'P', 'K2O': 'K', 'Nitrogen': 'N'}, inplace=True)
    nutrient_cols = ['N', 'P', 'K']
    for col in nutrient_cols:
        if col not in df_nutrients.columns:
            df_nutrients[col] = 0
    df_nutrients[nutrient_cols] = df_nutrients[nutrient_cols].fillna(0)

    # --- 3. Clean Crop Data (crop_production.csv) ---
    df_crop.rename(columns={"Crop_Year": "Year", "State_Name": "State", "District_Name": "District_Name"}, inplace=True)
    df_crop['Season'] = df_crop['Season'].str.strip().replace('Whole Year', 'Annual')
    df_crop['State'] = df_crop['State'].replace('Andaman and Nicobar Islands', 'Andaman and Nicobar')
    df_crop.dropna(subset=['Production', 'Area'], inplace=True)
    df_crop = df_crop[df_crop['Area'] > 0]

    # --- 4. Merge Datasets ---
    df_merged = pd.merge(
        df_crop,
        df_nutrients,
        on=['Year', 'State'],
        how='inner'
    )

    # --- 5. Feature Engineering ---
    df_merged['Yield'] = df_merged['Production'] / df_merged['Area']
    epsilon = 1e-6
    df_merged['N_P_Ratio'] = df_merged['N'] / (df_merged['P'] + epsilon)
    df_merged['N_K_Ratio'] = df_merged['N'] / (df_merged['K'] + epsilon)
    df_merged.replace([np.inf, -np.inf], np.nan, inplace=True)
    median_yields = df_merged.groupby('Crop')['Yield'].transform('median')
    df_merged['High_Yield'] = (df_merged['Yield'] > median_yields).astype(int)
    df_merged = df_merged.dropna(subset=['N_P_Ratio', 'N_K_Ratio'])
    q_low = df_merged['Yield'].quantile(0.01)
    q_hi = df_merged['Yield'].quantile(0.99)
    df_merged = df_merged[(df_merged['Yield'] > q_low) & (df_merged['Yield'] < q_hi)]

    return df_merged, df_nutrients


# --- Preprocessing & Model Caching ---
@st.cache_resource
def get_model_assets(df_model):
    """
    Prepares all data pipelines and trains the final prediction model.
    Caches the main preprocessor and the trained prediction model.
    Returns the number of features (k) for Adjusted R-squared.
    """
    if df_model is None or df_model.empty:
        return (None,) * 9  # Return 9 Nones

    # Define features and targets
    numerical_features = ['Area', 'N', 'P', 'K']
    categorical_features = ['State', 'Crop', 'Season']
    y_reg = df_model['Yield']
    y_cls = df_model['High_Yield']
    X = df_model[numerical_features + categorical_features]

    # Create transformers
    numerical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine transformers into a single preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Split data for model evaluation
    X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test = train_test_split(
        X, y_reg, y_cls, test_size=0.2, random_state=42
    )

    # --- Train and cache the main prediction model (Linear Regression) ---
    prediction_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                          ('regressor', LinearRegression())])
    k_features = X.shape[1]  # Default fallback
    try:
        prediction_pipeline.fit(X, y_reg)
        # Get the actual number of features after one-hot encoding
        k_features = len(prediction_pipeline.named_steps['preprocessor'].get_feature_names_out())
    except Exception as e:
        st.error(f"Failed to train prediction model: {e}")
        return (None,) * 9

    # Fit the preprocessor separately to get feature count for all models
    try:
        preprocessor.fit(X)
        k_features = len(preprocessor.get_feature_names_out())
    except Exception as e:
        st.warning(f"Could not accurately determine feature count for Adjusted R-squared. Using fallback. Error: {e}")

    return preprocessor, prediction_pipeline, X_train, X_test, y_reg_train, y_reg_test, y_cls_train, y_cls_test, k_features


# --- Main App Execution ---
st.title("🌾 Indian Agriculture ML Dashboard")
st.markdown("""
This interactive dashboard analyzes the relationship between fertilizer consumption and crop production in India.
Navigate through the pages using the sidebar to explore the data, evaluate models, and run predictions.
""")

# Load data
df_merged, df_nutrients = load_data()

if df_merged is None or df_merged.empty:
    st.error(
        "No data to display. This is likely because the 'inner' merge between dataset.csv and crop_production.csv "
        "found no overlapping data (no matching State-Year pairs).")
    st.stop()

# Load model assets
(preprocessor, prediction_pipeline, X_train, X_test,
 y_reg_train, y_reg_test, y_cls_train, y_cls_test, k_features) = get_model_assets(df_merged)

if preprocessor is None:
    st.error("Failed to initialize model assets. Stopping.")
    st.stop()

# --- Sidebar Navigation ---
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Data Overview",
    "📊 Exploratory Data Analysis (EDA)",
    "📈 Model Performance Evaluation",
    "🔮 Yield Prediction Studio"
])

# ==============================================================================
# --- Page 1: Data Overview ---
# ==============================================================================
if page == "🏠 Data Overview":
    st.header("🏠 Data Overview")
    st.markdown(
        "This page shows the raw and processed dataframes. The most important dataset is the *Merged & Processed Data*, which is used for all models.")

    with st.container(border=True):
        st.header("Merged & Processed Data (Main Dataset)", divider="rainbow")
        st.markdown(
            f"Data has been merged using an *'inner' join, focusing *only on the *{df_merged['Year'].min()} - {df_merged['Year'].max()}* period where both datasets overlap.")
        st.markdown(
            f"This final dataset has *{df_merged.shape[0]}* records and *{df_merged.shape[1]}* columns after cleaning, feature engineering, and outlier removal.")
        st.dataframe(df_merged.head())
        with st.expander("View Column Descriptions"):
            st.markdown("""
            - *State, District_Name, Year, Season, Crop, Area, Production*: From crop_production.csv.
            - *N, P, K*: From dataset.csv. Represents state-level average consumption in Kg/Ha.
            - *Yield: **(Target Variable)* Calculated as Production / Area.
            - *N_P_Ratio, N_K_Ratio*: Calculated features to show nutrient imbalance.
            - *High_Yield: **(Target Variable)* A binary 1 or 0 if the yield is above or below the median for that specific crop.
            """)

    with st.container(border=True):
        st.header("Pivoted Nutrient Data (From dataset.csv)", divider="rainbow")
        st.markdown(
            "This is the processed fertilizer data before merging. Note the years range from 2013 to 2023.")
        st.dataframe(df_nutrients.head())

# ==============================================================================
# --- Page 2: Exploratory Data Analysis (EDA) ---
# ==============================================================================
elif page == "📊 Exploratory Data Analysis (EDA)":
    st.header("📊 Exploratory Data Analysis (EDA)")
    st.markdown(
        "This section provides a visual overview of the dataset.")

    with st.container(border=True):
        st.subheader(
            f"1. National Average Nutrient Consumption ({df_nutrients['Year'].min()}-{df_nutrients['Year'].max()})",
            divider="rainbow")
        st.markdown(
            "*Finding:* This chart (from the dataset.csv) shows the dominance of Nitrogen (N) consumption across all years, highlighting a potential nutrient imbalance.")
        df_yearly_avg = df_nutrients.groupby('Year')[['N', 'P', 'K']].mean().reset_index()
        df_yearly_melted = df_yearly_avg.melt(id_vars='Year', var_name='Nutrient',
                                              value_name='Average Consumption (Kg/Ha)')
        fig1 = px.line(
            df_yearly_melted, x='Year', y='Average Consumption (Kg/Ha)',
            color='Nutrient',
            title=f'National Average Nutrient Consumption ({df_nutrients["Year"].min()}-{df_nutrients["Year"].max()})',
            markers=True, color_discrete_map={'N': '#4A90E2', 'P': '#F5A623', 'K': '#D0021B'}
        )
        st.plotly_chart(fig1, use_container_width=True)

    with st.container(border=True):
        st.subheader("2. Evolution of Nutrient Consumption by State (2013-2023)", divider="rainbow")
        st.markdown(
            "*Finding:* This animated bubble chart (from the dataset.csv) shows how state-level fertilizer use has changed. You can see states moving over time. Press play to see the animation.")
        fig_animated_bubble = px.scatter(
            df_nutrients,
            x='N', y='P', size='K', color='State', hover_name='State',
            animation_frame='Year', animation_group='State',
            title='Evolution of Nutrient Consumption by State (2013-2023)',
            range_x=[0, df_nutrients['N'].max() * 1.1], range_y=[0, df_nutrients['P'].max() * 1.1],
            size_max=60, labels={'N': 'Nitrogen (N) Kg/Ha', 'P': 'Phosphorus (P) Kg/Ha', 'K': 'Potassium (K) Kg/Ha'}
        )
        st.plotly_chart(fig_animated_bubble, use_container_width=True)

    with st.container(border=True):
        latest_year = df_merged['Year'].max()
        st.subheader(f"3. Nutrient Imbalance Ratios (Merged Data, {latest_year})", divider="rainbow")
        st.markdown("*Finding:* A healthy N:P:K ratio is often cited as 4:2:1. These charts show the reality in the "
                    "merged data, where many states have N:P ratios far exceeding 2:1 and N:K ratios far exceeding 4:1.")
        df_ratios_latest = df_merged[df_merged['Year'] == latest_year]
        if df_ratios_latest.empty:
            st.warning(f"No data found for the latest year ({latest_year}). Cannot display ratio charts.")
        else:
            df_state_ratios = df_ratios_latest.groupby('State')[['N_P_Ratio', 'N_K_Ratio']].mean().reset_index()
            df_state_ratios['N_P_Ratio'] = df_state_ratios['N_P_Ratio'].clip(upper=30)
            df_state_ratios['N_K_Ratio'] = df_state_ratios['N_K_Ratio'].clip(upper=60)
            col1, col2 = st.columns(2)
            with col1:
                fig3 = px.bar(
                    df_state_ratios.sort_values('N_P_Ratio', ascending=False),
                    x='State', y='N_P_Ratio', title=f'Average N:P Ratio by State ({latest_year})',
                    color='N_P_Ratio', color_continuous_scale='Reds'
                )
                fig3.add_hline(y=2, line_dash="dot", annotation_text="Ideal (2:1)", line_color="blue")
                st.plotly_chart(fig3, use_container_width=True)
            with col2:
                fig4 = px.bar(
                    df_state_ratios.sort_values('N_K_Ratio', ascending=False),
                    x='State', y='N_K_Ratio', title=f'Average N:K Ratio by State ({latest_year})',
                    color='N_K_Ratio', color_continuous_scale='Oranges'
                )
                fig4.add_hline(y=4, line_dash="dot", annotation_text="Ideal (4:1)", line_color="blue")
                st.plotly_chart(fig4, use_container_width=True)

    with st.container(border=True):
        st.subheader("4. Yield vs. Nutrient Consumption (Merged Data)", divider="rainbow")
        st.markdown(
            "*Finding:* This scatter plot explores the core relationship. Does more Nitrogen lead to more "
            "Yield? Select a crop to see the trend. A flat or positive line (trendline) suggests a positive "
            "correlation.")
        top_crops = df_merged['Crop'].value_counts().nlargest(20).index.tolist()
        default_index = 0
        if "Rice" in top_crops:
            default_index = top_crops.index("Rice")
        selected_crop = st.selectbox("Select a Crop to Analyze", top_crops, index=default_index)
        df_crop_filtered = df_merged[df_merged['Crop'] == selected_crop]
        fig5 = px.scatter(
            df_crop_filtered, x="N", y="Yield",
            color="State", title=f"Yield vs. Nitrogen (N) Consumption for {selected_crop}",
            trendline="ols",
            hover_name="State", hover_data=["Year", "P", "K", "Area"]
        )
        st.plotly_chart(fig5, use_container_width=True)

    with st.container(border=True):
        st.subheader("5. Top Crops: Production vs. Yield vs. Area (Bubble Chart)", divider="rainbow")
        st.markdown(
            "*Finding:* This bubble chart shows the relationship between total production (Y-axis), average yield (X-axis), and total area (bubble size) for the top 20 crops (by production).")
        st.markdown(
            "Key Insight: You can spot outliers like *Coconut, which has massive production but low yield (tonnes/hectare). **Sugarcane* is high-yield and high-production.")
        df_crop_summary = df_merged.groupby('Crop').agg(
            Total_Production=('Production', 'sum'),
            Average_Yield=('Yield', 'mean'),
            Total_Area=('Area', 'sum')
        ).reset_index().nlargest(20, 'Total_Production')
        fig_bubble = px.scatter(
            df_crop_summary,
            x='Average_Yield', y='Total_Production', size='Total_Area', color='Crop',
            hover_name='Crop', size_max=60, title="Top 20 Crops: Production vs. Yield vs. Area"
        )
        fig_bubble.update_layout(xaxis_title="Average Yield (Tonnes/Hectare)", yaxis_title="Total Production (Tonnes)")
        st.plotly_chart(fig_bubble, use_container_width=True)

    with st.container(border=True):
        st.subheader("6. Correlation Matrix of Numerical Features", divider="rainbow")
        st.markdown(
            "*Finding:* This heatmap shows the correlation between variables. A value near +1 (dark red) means they increase together. A value near -1 (dark blue) means one increases as the other decreases. 0 means no linear relationship.")
        st.markdown(
            "Key Insight: Production is strongly correlated with Area (as expected). Yield has a mild positive correlation with N and P, which our models will try to exploit.")
        num_cols = ['Area', 'Production', 'N', 'P', 'K', 'Yield', 'N_P_Ratio', 'N_K_Ratio']
        corr_matrix = df_merged[num_cols].corr()
        fig_heatmap = px.imshow(
            corr_matrix, text_auto=True, aspect="auto",
            color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
            title="Correlation Heatmap of Numerical Features"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)

    with st.container(border=True):
        st.subheader("7. Production Breakdown by Season and Crop (Sunburst Chart)", divider="rainbow")
        st.markdown(
            "*Finding:* This hierarchical chart shows the share of production by season, and then by crop within that season. Click on a season to zoom in.")
        df_sunburst = df_merged.groupby(['Season', 'Crop'])['Production'].sum().reset_index().nlargest(30, 'Production')
        fig_sunburst = px.sunburst(
            df_sunburst, path=['Season', 'Crop'], values='Production',
            title='Hierarchical View: Production by Season and Crop (Top 30)',
            color='Production', color_continuous_scale='RdBu'
        )
        st.plotly_chart(fig_sunburst, use_container_width=True)

    with st.container(border=True):
        st.subheader("8. Top 20 Crops by Total Production (Treemap)", divider="rainbow")
        st.markdown(
            "*Finding:* This treemap is an alternative to a bar chart, showing the proportion of production from the top 20 crops. The size of the rectangle represents its total production.")
        df_crop_prod = df_merged.groupby('Crop')['Production'].sum().reset_index().nlargest(20, 'Production')
        fig_treemap_crop = px.treemap(
            df_crop_prod, path=['Crop'], values='Production',
            title='Top 20 Crops by Total Production',
            color='Production', color_continuous_scale='Blues'
        )
        st.plotly_chart(fig_treemap_crop, use_container_width=True)

    with st.container(border=True):
        st.subheader("9. Top 20 States by Total Area Planted (Treemap)", divider="rainbow")
        st.markdown(
            "*Finding:* This treemap shows the proportion of total area planted by the top 20 states in the merged dataset.")
        df_state_area = df_merged.groupby('State')['Area'].sum().reset_index().nlargest(20, 'Area')
        fig_treemap_state = px.treemap(
            df_state_area, path=['State'], values='Area',
            title='Top 20 States by Total Area Planted',
            color='Area', color_continuous_scale='Greens'
        )
        st.plotly_chart(fig_treemap_state, use_container_width=True)

    with st.container(border=True):
        st.subheader("10. Total Area Planted by Season (Pie Chart)", divider="rainbow")
        st.markdown(
            "*Finding:* This pie chart shows the proportion of total farmland used during each season. Kharif and Rabi are the dominant seasons in this dataset.")
        df_season_area = df_merged.groupby('Season')['Area'].sum().reset_index()
        fig_season_pie = px.pie(
            df_season_area, names='Season', values='Area',
            title='Total Area Planted by Season'
        )
        st.plotly_chart(fig_season_pie, use_container_width=True)

    with st.container(border=True):
        st.subheader("11. Yield Distribution for Top 10 Crops (by Area)", divider="rainbow")
        st.markdown(
            "*Finding:* This plot shows the yield variation for the 10 most widely planted crops. Some crops (like Sugarcane) have high average yields, while others (like Rice) are very consistent.")
        top_10_crops_area = df_merged.groupby('Crop')['Area'].sum().nlargest(10).index
        df_top_10_crops = df_merged[df_merged['Crop'].isin(top_10_crops_area)]
        fig_yield_crop = px.box(
            df_top_10_crops, x='Crop', y='Yield',
            title='Yield Distribution for Top 10 Crops by Area', color='Crop'
        )
        st.plotly_chart(fig_yield_crop, use_container_width=True)

    with st.container(border=True):
        st.subheader("12. Yield Distribution for Top 10 States (by Area)", divider="rainbow")
        st.markdown(
            "*Finding:* This shows the yield variation for the 10 states with the most farmland. It helps identify states that are consistently high-yield (like Punjab) vs. low-yield (like Rajasthan).")
        top_10_states_area = df_merged.groupby('State')['Area'].sum().nlargest(10).index
        df_top_10_states = df_merged[df_merged['State'].isin(top_10_states_area)]
        fig_yield_state = px.box(
            df_top_10_states, x='State', y='Yield',
            title='Yield Distribution for Top 10 States by Area', color='State'
        )
        st.plotly_chart(fig_yield_state, use_container_width=True)

    with st.container(border=True):
        st.subheader("13. Distribution of Nutrient Consumption", divider="rainbow")
        st.markdown(
            "*Finding:* These histograms show that for all three nutrients, the vast majority of data points report low consumption, with a 'long tail' of high-consumption outliers.")
        df_nutrients_melted = df_merged[['N', 'P', 'K']].melt(var_name='Nutrient', value_name='Consumption (Kg/Ha)')
        fig_nutrient_dist = px.histogram(
            df_nutrients_melted, x='Consumption (Kg/Ha)', facet_col='Nutrient',
            color='Nutrient', title='Distribution of Nutrient Consumption (Per Hectare)'
        )
        fig_nutrient_dist.update_xaxes(matches=None)
        st.plotly_chart(fig_nutrient_dist, use_container_width=True)

    with st.container(border=True):
        st.subheader("14. Production vs. Area by Crop (Log Scale)", divider="rainbow")
        st.markdown(
            "*Finding:* This scatter plot visualizes Yield as the slope of the line from the origin. By using a log scale, we can see the clusters more clearly. Crops like Sugarcane and Coconut are high-production, high-area, while others are clustered lower.")
        df_sample = df_merged.sample(n=min(5000, len(df_merged)), random_state=42)
        fig_prod_area = px.scatter(
            df_sample, x='Area', y='Production', color='Crop',
            hover_name='District_Name', title='Production vs. Area (5000 random samples) - Log Scale',
            log_x=True, log_y=True, opacity=0.7
        )
        st.plotly_chart(fig_prod_area, use_container_width=True)


# ==============================================================================
# --- Page 3: Model Performance Evaluation ---
# ==============================================================================
elif page == "📈 Model Performance Evaluation":
    st.header("📈 Model Performance Evaluation")
    st.markdown(
        "This page evaluates the performance of different models on a 20% test split of the data.")


    # --- Helper functions for this page ---
    def show_regression_metrics(r2, adj_r2, mae, model_name):
        """Displays metrics and interpretations in a standardized way."""
        st.subheader(f"{model_name} Performance")
        col1, col2, col3 = st.columns(3)
        col1.metric("R-squared (R²)", f"{r2:.3f}")
        col2.metric("Adjusted R-squared", f"{adj_r2:.3f}")
        col3.metric("Mean Absolute Error (MAE)", f"{mae:.3f} T/Ha")

        st.markdown(f"*Interpretation:*")
        st.markdown(f"- *R²:* The model explains *{r2 * 100:.1f}%* of the variance in crop yield.")
        st.markdown(
            f"- *Adj. R²:* After penalizing for extra features, the model explains *{adj_r2 * 100:.1f}%* of the variance.")
        st.markdown(f"- *MAE:* On average, the model's prediction is off by *{mae:.3f} tonnes/hectare*.")

        if r2 < 0:
            st.warning("*Negative R-squared Detected!*")
            st.markdown("""
            A negative R-squared (R²) value means that the model is *worse* than a simple horizontal line (i.e., just predicting the average yield for all inputs). 
            This typically indicates:
            1.  The chosen model (or feature) is a very poor fit for the data.
            2.  The data has very little to no linear trend, making it hard for this model to find a pattern.
            """)


    def show_prediction_plot(y_test, y_pred):
        """Displays the Actual vs. Predicted scatter plot."""
        st.subheader("Visual: Actual vs. Predicted Yield")
        st.markdown("A perfect model would have all dots on the red 'Ideal Fit' line.")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_test, y=y_pred, mode='markers', name='Actual vs. Predicted',
                                 marker=dict(color='blue', opacity=0.5)))
        fig.add_trace(
            go.Scatter(x=[y_test.min(), y_test.max()], y=[y_test.min(), y_test.max()],
                       mode='lines', name='Ideal Fit', line=dict(color='red', dash='dash')))
        fig.update_layout(xaxis_title="Actual Yield (Tonnes/Hectare)",
                          yaxis_title="Predicted Yield (Tonnes/Hectare)")
        st.plotly_chart(fig, use_container_width=True)


    def show_classification_metrics(model_name, y_test, y_pred):
        """Displays metrics for classification models."""
        with st.container(border=True):
            st.subheader(f"{model_name} Performance")
            acc = accuracy_score(y_test, y_pred)
            st.metric("Accuracy Score", f"{acc * 100:.1f}%")
            st.markdown(
                f"*Interpretation:* The model correctly predicts whether a yield is 'High' or 'Low' *{acc * 100:.1f}%* of the time.")
            st.text("Classification Report:")
            st.code(classification_report(y_test, y_pred), language='text')
        with st.container(border=True):
            st.subheader("Visual: Confusion Matrix")
            st.markdown("""
            This shows where the model made mistakes:
            - *Top-Left (True Negative):* Correctly predicted 'Low Yield'.
            - *Bottom-Right (True Positive):* Correctly predicted 'High Yield'.
            - *Top-Right (False Positive):* Incorrectly predicted 'High Yield'.
            - *Bottom-Left (False Negative):* Incorrectly predicted 'Low Yield'.
            """)
            cm = confusion_matrix(y_test, y_pred)
            fig = px.imshow(cm, text_auto=True,
                            labels=dict(x="Predicted", y="True"),
                            x=['Low Yield (0)', 'High Yield (1)'],
                            y=['Low Yield (0)', 'High Yield (1)'],
                            color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)


    def show_clustering_plot(df_plot_data, model_name):
        """Displays the 3D scatter plot for clustering."""
        st.subheader("Visual: 3D Cluster Plot")
        st.markdown(f"This 3D plot shows the clusters found by {model_name} based on N, P, and K values.")
        if not df_plot_data.empty:
            fig3d = px.scatter_3d(
                df_plot_data, x='N', y='P', z='K',
                color='Cluster', title=f"3D View of {model_name} Clusters",
                hover_name='State', hover_data=['Crop']
            )
            fig3d.update_layout(scene=dict(xaxis_title='N (Kg/Ha)',
                                           yaxis_title='P (Kg/Ha)',
                                           zaxis_title='K (Kg/Ha)'))
            st.plotly_chart(fig3d, use_container_width=True)
        else:
            st.warning("Could not generate 3D plot.")


    # --- End of helper functions ---

    tab1, tab2, tab3 = st.tabs(["Regression Models (Predict Yield)",
                                "Classification Models (Predict High/Low Yield)",
                                "Clustering Models (Group by Nutrients)"])

    with tab1:
        st.subheader("1. Regression Model: Predicts Continuous Yield (Tonnes/Hectare)")

        reg_model_choice = st.selectbox(
            "Select a Regression Model:",
            ["Simple Linear Regression", "Multiple Linear Regression", "Decision Tree Regressor",
             "Random Forest Regressor"],
            key="reg_select"
        )

        n_samples = X_test.shape[0]

        if reg_model_choice == "Simple Linear Regression":
            st.markdown("This model predicts Yield using only one selected feature.")
            simple_feature = st.selectbox("Select a Single Feature:", ['N', 'P', 'K', 'Area'])

            with st.spinner(f"Training Simple Regression on '{simple_feature}'..."):
                simple_num_transformer = Pipeline(
                    steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
                simple_preprocessor = ColumnTransformer(
                    transformers=[('num', simple_num_transformer, [simple_feature])], remainder='drop')
                pipeline = Pipeline(steps=[('preprocessor', simple_preprocessor), ('regressor', LinearRegression())])

                pipeline.fit(X_train, y_reg_train)
                y_pred = pipeline.predict(X_test)

                k_simple = 1
                r2 = r2_score(y_reg_test, y_pred)
                adj_r2 = adjusted_r2(r2, n_samples, k_simple)
                mae = mean_absolute_error(y_reg_test, y_pred)

            show_regression_metrics(r2, adj_r2, mae, f"Simple Linear Regression ({simple_feature})")
            show_prediction_plot(y_reg_test, y_pred)

        elif reg_model_choice == "Multiple Linear Regression":
            st.markdown("This model predicts Yield using Area, N, P, K, State, Crop, and Season.")
            with st.spinner("Training & Evaluating Multiple Linear Regression..."):
                pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('regressor', LinearRegression())])
                pipeline.fit(X_train, y_reg_train)
                y_pred = pipeline.predict(X_test)

                r2 = r2_score(y_reg_test, y_pred)
                adj_r2 = adjusted_r2(r2, n_samples, k_features)
                mae = mean_absolute_error(y_reg_test, y_pred)

            show_regression_metrics(r2, adj_r2, mae, "Multiple Linear Regression")
            show_prediction_plot(y_reg_test, y_pred)

        elif reg_model_choice == "Decision Tree Regressor":
            st.markdown(
                "This model uses all features and builds a 'flowchart' to make predictions. max_depth=10 limits its complexity to prevent overfitting.")
            with st.spinner("Training & Evaluating Decision Tree..."):
                pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                           ('regressor', DecisionTreeRegressor(max_depth=10, random_state=42))])
                pipeline.fit(X_train, y_reg_train)
                y_pred = pipeline.predict(X_test)

                r2 = r2_score(y_reg_test, y_pred)
                adj_r2 = adjusted_r2(r2, n_samples, k_features)
                mae = mean_absolute_error(y_reg_test, y_pred)

            show_regression_metrics(r2, adj_r2, mae, "Decision Tree Regressor")
            show_prediction_plot(y_reg_test, y_pred)

        elif reg_model_choice == "Random Forest Regressor":
            st.markdown(
                "This model builds 50 separate Decision Trees (n_estimators=50) and averages their predictions. This is powerful but can be slower.")
            with st.spinner("Training & Evaluating Random Forest (this may take a moment)..."):
                pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                           ('regressor',
                                            RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42,
                                                                  n_jobs=-1))])
                pipeline.fit(X_train, y_reg_train)
                y_pred = pipeline.predict(X_test)

                r2 = r2_score(y_reg_test, y_pred)
                adj_r2 = adjusted_r2(r2, n_samples, k_features)
                mae = mean_absolute_error(y_reg_test, y_pred)

            show_regression_metrics(r2, adj_r2, mae, "Random Forest Regressor")
            show_prediction_plot(y_reg_test, y_pred)

    with tab2:
        st.subheader("2. Classification Model: Predicts High/Low Yield")
        class_model_choice = st.selectbox(
            "Select a Classification Model:",
            ["Logistic Regression", "Decision Tree", "Random Forest"],
            key="class_select"
        )
        st.markdown(
            "These models predict whether a crop's yield will be 'High Yield' (1) or 'Low Yield' (0) compared to its median.")

        pipeline = None
        if class_model_choice == "Logistic Regression":
            with st.spinner("Training & Evaluating Logistic Regression..."):
                pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                           ('classifier', LogisticRegression(max_iter=1000, random_state=42))])
                pipeline.fit(X_train, y_cls_train)
                y_pred = pipeline.predict(X_test)
            show_classification_metrics("Logistic Regression", y_cls_test, y_pred)

        elif class_model_choice == "Decision Tree":
            with st.spinner("Training & Evaluating Decision Tree..."):
                pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                           ('classifier', DecisionTreeClassifier(max_depth=10, random_state=42))])
                pipeline.fit(X_train, y_cls_train)
                y_pred = pipeline.predict(X_test)
            show_classification_metrics("Decision Tree", y_cls_test, y_pred)

        elif class_model_choice == "Random Forest":
            st.markdown(
                "This model builds 100 separate Decision Trees (n_estimators=100) and has them 'vote' on the prediction.")
            with st.spinner("Training & Evaluating Random Forest (this may take a moment)..."):
                pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                           ('classifier',
                                            RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42,
                                                                   n_jobs=-1))])
                pipeline.fit(X_train, y_cls_train)
                y_pred = pipeline.predict(X_test)
            show_classification_metrics("Random Forest", y_cls_test, y_pred)

    with tab3:
        st.subheader("3. Clustering Model: Groups by Nutrient Consumption")
        cluster_model_choice = st.selectbox(
            "Select a Clustering Model:",
            ["K-Means Clustering", "Agglomerative Clustering", "DBSCAN"],
            key="cluster_select"
        )

        # Prepare data for clustering (done once)
        X_cluster = df_merged[['N', 'P', 'K']].replace([np.inf, -np.inf], np.nan).dropna()
        if X_cluster.empty:
            st.warning("Not enough data to perform clustering after cleaning.")
        else:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_cluster)

            # --- K-Means ---
            if cluster_model_choice == "K-Means Clustering":
                st.markdown(
                    "This model groups data into k clusters, trying to minimize the distance within each cluster. You must select k.")
                k = st.slider("Select Number of Clusters (k)", 2, 10, 3, help="How many groups to create?")

                with st.spinner(f"Running K-Means with k={k}..."):
                    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                    clusters = kmeans.fit_predict(X_scaled)
                    df_plot_data = X_cluster.copy()
                    df_plot_data['Cluster'] = clusters.astype(str)
                    df_plot_data['State'] = df_merged['State']
                    df_plot_data['Crop'] = df_merged['Crop']

                with st.container(border=True):
                    st.subheader("Model Performance")
                    if len(np.unique(clusters)) > 1:
                        score = silhouette_score(X_scaled, clusters)
                        st.metric("Silhouette Score", f"{score:.3f}")
                        st.markdown(
                            "*Interpretation:* A score closer to 1 indicates dense, well-separated clusters. A score near 0 indicates overlapping clusters.")
                    else:
                        st.warning("Could not calculate Silhouette Score (e.g., only one cluster found).")
                show_clustering_plot(df_plot_data, "K-Means")

            # --- Agglomerative Clustering ---
            elif cluster_model_choice == "Agglomerative Clustering":
                st.markdown(
                    "This is a 'bottom-up' hierarchical model. It starts with each point as a cluster and merges them. You must select the final number of clusters k.")
                k_agg = st.slider("Select Number of Clusters (k)", 2, 10, 3, help="How many groups to create?")

                with st.spinner(f"Running Agglomerative Clustering with k={k_agg}..."):
                    agg = AgglomerativeClustering(n_clusters=k_agg)
                    clusters = agg.fit_predict(X_scaled)
                    df_plot_data = X_cluster.copy()
                    df_plot_data['Cluster'] = clusters.astype(str)
                    df_plot_data['State'] = df_merged['State']
                    df_plot_data['Crop'] = df_merged['Crop']

                with st.container(border=True):
                    st.subheader("Model Performance")
                    if len(np.unique(clusters)) > 1:
                        score = silhouette_score(X_scaled, clusters)
                        st.metric("Silhouette Score", f"{score:.3f}")
                        st.markdown(
                            "*Interpretation:* A score closer to 1 indicates dense, well-separated clusters. A score near 0 indicates overlapping clusters.")
                    else:
                        st.warning("Could not calculate Silhouette Score.")
                show_clustering_plot(df_plot_data, "Agglomerative Clustering")

            # --- DBSCAN ---
            elif cluster_model_choice == "DBSCAN":
                st.markdown(
                    "This model groups points based on density. It finds the number of clusters on its own and can identify 'noise' points (labeled as -1).")

                col1, col2 = st.columns(2)
                with col1:
                    eps = st.slider("Epsilon (eps)", 0.1, 2.0, 0.5, 0.1,
                                    help="The maximum distance between two samples for one to be considered as in the neighborhood of the other.")
                with col2:
                    min_samples = st.slider("Minimum Samples", 2, 20, 5,
                                            help="The number of samples in a neighborhood for a point to be considered as a core point.")

                with st.spinner(f"Running DBSCAN..."):
                    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
                    clusters = dbscan.fit_predict(X_scaled)
                    df_plot_data = X_cluster.copy()
                    df_plot_data['Cluster'] = clusters.astype(str)
                    df_plot_data['State'] = df_merged['State']
                    df_plot_data['Crop'] = df_merged['Crop']

                with st.container(border=True):
                    st.subheader("Model Performance")

                    # Get unique cluster labels, excluding noise (-1)
                    core_labels = set(clusters) - {-1}
                    n_clusters = len(core_labels)
                    n_noise = list(clusters).count(-1)

                    st.metric("Clusters Found", n_clusters)
                    st.metric("Noise Points Found", n_noise)

                    if n_clusters > 1:
                        # Only calculate silhouette score on non-noise points
                        core_mask = clusters != -1
                        score = silhouette_score(X_scaled[core_mask], clusters[core_mask])
                        st.metric("Silhouette Score (non-noise)", f"{score:.3f}")
                        st.markdown(
                            "*Interpretation:* A score closer to 1 indicates dense, well-separated clusters. This score excludes the noise points.")
                    else:
                        st.warning("Could not calculate Silhouette Score (only one cluster or no clusters found).")
                show_clustering_plot(df_plot_data, "DBSCAN")


# ==============================================================================
# --- Page 4: Yield Prediction Studio ---
# ==============================================================================
elif page == "🔮 Yield Prediction Studio":
    st.header("🔮 Predict Future Crop Yield")
    st.markdown(
        "Select your inputs below to predict the crop yield (tonnes per hectare). The prediction is made using the *Multiple Linear Regression* model trained on all historical data (2013-2014).")

    with st.form(key="prediction_form"):
        st.subheader("Enter Your Parameters")
        col1, col2, col3 = st.columns(3)
        with col1:
            state = st.selectbox("Select State", sorted(df_merged['State'].unique()))
        with col2:
            crop = st.selectbox("Select Crop", sorted(df_merged['Crop'].unique()))
        with col3:
            season = st.selectbox("Select Season", sorted(df_merged['Season'].unique()))

        st.divider()

        col4, col5, col6, col7 = st.columns(4)
        with col4:
            area = st.number_input("Area (in Hectares)", min_value=1.0, value=100.0, step=1.0,
                                   help="How many hectares are you planting?")
        with col5:
            default_n = df_merged[df_merged['State'] == state]['N'].median()
            if pd.isna(default_n): default_n = df_merged['N'].median()
            n_input = st.number_input("Nitrogen (N) (Kg/Ha)", min_value=0.0, value=default_n, step=1.0,
                                      help="State-level average N consumption")
        with col6:
            default_p = df_merged[df_merged['State'] == state]['P'].median()
            if pd.isna(default_p): default_p = df_merged['P'].median()
            p_input = st.number_input("Phosphorus (P) (Kg/Ha)", min_value=0.0, value=default_p, step=1.0,
                                      help="State-level average P consumption")
        with col7:
            default_k = df_merged[df_merged['State'] == state]['K'].median()
            if pd.isna(default_k): default_k = df_merged['K'].median()
            k_input = st.number_input("Potassium (K) (Kg/Ha)", min_value=0.0, value=default_k, step=1.0,
                                      help="State-level average K consumption")

        submit_button = st.form_submit_button(label="Predict Yield", type="primary", use_container_width=True)

    if submit_button:
        input_data = pd.DataFrame({
            'Area': [area], 'N': [n_input], 'P': [p_input], 'K': [k_input],
            'State': [state], 'Crop': [crop], 'Season': [season]
        })

        try:
            prediction = prediction_pipeline.predict(input_data)
            st.success(f"*Predicted Crop Yield:*")
            st.metric(
                label=f"For {crop} in {state} ({season})",
                value=f"{prediction[0]:.2f} Tonnes per Hectare"
            )
            st.markdown(
                f"*Total Estimated Production:* {(prediction[0] * area):.2f} Tonnes")
            st.info(
                "*Disclaimer:* This prediction is based on a model trained on limited historical data (2013-2014) "
                "and state-level fertilizer averages. Actual yield can vary significantly based on weather, soil quality, "
                "and specific farming practices.")
        except Exception as e:
            st.error(f"An error occurred during prediction: {e}")