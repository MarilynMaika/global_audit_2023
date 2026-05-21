---

# 🌍 Global Quality of Life Audit (2023)
### *A Multivariate Study of Longevity through Machine Learning and Spatial Statistics*

---

## Introduction
This project is a data science investigation into the socio-economic and demographic drivers of global longevity. By moving beyond simple correlations, we utilize a **Hybrid Modeling Strategy** to decode the complex structure of national success. This audit serves as a diagnostic tool to understand why certain nations outperform their economic brackets while others struggle despite significant resources.

## The Dataset: A 2023 Snapshot
**Source:** [World Data 2023 (Kaggle)](https://www.kaggle.com/datasets/nelgiriyewithana/countries-of-the-world-2023)  
The data utilized for this audit represents a comprehensive global snapshot of **2023 indicators**. It includes 35 variables for nearly 200 countries, covering:
* **Health Metrics:** Infant and maternal mortality, physicians per thousand.
* **Economics:** GDP, Consumer Price Index (CPI) change, and taxation rates.
* **Demographics:** Birth rates, urban population percentages, and labor force participation.
* **Environment:** CO2 emissions and forested area percentages.            

---

## Technical Workflow Summary

### 1. Exploratory Data Analysis (EDA)
The foundation of the audit involved cleaning a complex 2023 dataset with over 35 indicators.
* **Data Cleaning:** Developed a robust `force_numeric` cleaning engine to handle special characters (%, $, commas) and strategically imputed missing values using median distribution to maintain data integrity.
* **Feature Engineering:** Identified and resolved "The Wealth-Health Paradox"—visualizing how life expectancy plateaus after a certain GDP threshold using logarithmic scaling.

### 2. Multivariate Analysis: The National DNA
To understand the hidden structures within the data, we applied dimensionality reduction and clustering:
* **Principal Component Analysis (PCA):** Compressed the 35-variable space into two Principal Components (PC1 & PC2), revealing an "Industrialization vs. Social Maturity" axis.
* **K-Means Clustering:** Segmented the world into **four distinct archetypes**, identifying "outperformer" nations that achieve elite health outcomes despite lower economic brackets.
* **Factor Analysis:** Uncovered the "Latent Forces" driving development, specifically isolating factors representing **Industrial Power** and **Demographic Transition**.

### 3. Spatial Regression: Geography is Destiny
Acknowledging that countries do not exist in a vacuum, we performed a spatial dependency audit:
* **The Spatial Lag Model:** Calculated a **Spatial Coefficient (Rho) of 0.318**, statistically proving a "spillover effect" where a neighbor's quality of life significantly impacts national longevity.
* **Interactive Visualization:** Developed a geospatial dashboard to highlight "Global Hotspots" and "Coldspots" of human development using Folium.

### 4. Machine Learning: The Predictor Tournament
To build a reliable "What-If" engine, we conducted a model tournament using **5-Fold Cross-Validation**:
* **Hybrid Selection Strategy:** Used a **Random Forest** scout to perform **Recursive Feature Elimination (RFE)**, pruning the data down to the high-signal "Elite Six" and avoiding the "Curse of Dimensionality."
* **The Winning Model:** **K-Nearest Neighbors (KNN)** emerged as the champion ($R^2 = 0.8569$), confirming that the most accurate way to predict a nation's future is to analyze its statistical peer groups.

**
---

## Results and Conclusions

### 1. The Power of "Statistical Twins"
The success of the KNN model suggests that global health in 2023 was governed by **Peer Groups** rather than rigid universal rules. A nation's life expectancy is best predicted by identifying its "socio-economic siblings."

### 2. The "Elite Six" Drivers
Our RFE process identified the following as the primary drivers of longevity:
* **Infant & Maternal Mortality:** The absolute "survival floor" for any nation.
* **Birth & Fertility Rates:** The primary signature of a nation's demographic maturity.
* **Gasoline Price:** A key 2023 proxy for energy affordability and supply chain stability.
* **CPI Change (%):** Capturing the macroeconomic stress and inflationary climate of 2023.

### 3. Spatial Spillover
With a **Rho of 0.318**, we conclude that health is "statistically contagious." For every 1-year increase in a neighbor's life expectancy, a country saw a **0.31-year** boost. You cannot fully understand a country’s health without looking at its neighbors.

---

## Research Gaps & Future Work

### 1. The Post-Pandemic Echo (Temporal Gap)
The 2023 data captures a world still stabilizing. Future work should incorporate **Time-Series Analysis** to compare this snapshot against pre-pandemic data to identify permanent structural shifts vs. temporary depressions.

### 2. The "Informal" Economy Gap
Missing `Minimum Wage` data for 45 countries highlights a gap in capturing the **informal economy**, which drives survival in many regions of the Global South. Future models should integrate alternative proxies like mobile money transaction volume.

### 3. Qualitative & Environmental Dimensions
Our model is purely quantitative. It lacks data on **Dietary Habits**, **Social Cohesion**, and **Air Quality Index (AQI)**. Merging this audit with qualitative "Well-being" scores and climate vulnerability indices would provide a more holistic view of national thriving.

The detailed workflow can be found in the jupyter notebook  file
Link to streamlit app: https://globalaudit2023-x3afmd7gqbpmvtkwhx6c9a.streamlit.app/