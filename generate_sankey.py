import pandas as pd
import numpy as np
import plotly.graph_objects as go
import os

df = pd.read_csv('SADCQ_2023.csv')

def preprocess_suicide_data(df):
    df_suicide = df[['q26', 'q27', 'q28', 'q29', 'q30']].copy()
    df_suicide_imputed = df_suicide.dropna(how='all')

    # Rule 1
    df_suicide_imputed.loc[df_suicide_imputed['q28'] == 1, 'q27'] = df_suicide_imputed.loc[df_suicide_imputed['q28'] == 1, 'q27'].fillna(1)

    # Rule 2
    condition_q29 = df_suicide_imputed['q29'] > 0
    q27_nan_condition = df_suicide_imputed['q27'].isna()
    df_suicide_imputed.loc[condition_q29 & q27_nan_condition, 'q27'] = 1

    # Rule 3
    condition_q30 = df_suicide_imputed['q30'] > 1
    q27_nan_condition = df_suicide_imputed['q27'].isna()
    df_suicide_imputed.loc[condition_q30 & q27_nan_condition, 'q27'] = 1

    # Rule 4
    condition_q30 = df_suicide_imputed['q30'] == 2
    q29_nan_condition = df_suicide_imputed['q29'].isna()
    df_suicide_imputed.loc[condition_q30 & q29_nan_condition, 'q29'] = 2

    # Rule 5
    condition_q27 = df_suicide_imputed['q27'] == 2
    q28_nan_condition = df_suicide_imputed['q28'].isna()
    q29_nan_condition = df_suicide_imputed['q29'].isna()
    q30_nan_condition = df_suicide_imputed['q30'].isna()
    df_suicide_imputed.loc[condition_q27 & q28_nan_condition, 'q28'] = 2
    df_suicide_imputed.loc[condition_q27 & q29_nan_condition, 'q29'] = 1
    df_suicide_imputed.loc[condition_q27 & q30_nan_condition, 'q30'] = 1
    
    # Rule 6
    condition_q29 = df_suicide_imputed['q29'] == 1
    q30_nan_condition = df_suicide_imputed['q30'].isna()
    df_suicide_imputed.loc[condition_q29 & q30_nan_condition, 'q30'] = 1

    # Sanity Checks
    condition1 = (df_suicide_imputed['q28'] == 1) & (df_suicide_imputed['q27'] == 2)
    condition2 = (df_suicide_imputed['q29'] > 1) & (df_suicide_imputed['q27'] == 2)
    condition3 = (df_suicide_imputed['q30'] == 2) & (df_suicide_imputed['q27'] == 2)
    condition4 = (df_suicide_imputed['q29'] == 1) & (df_suicide_imputed['q30'] == 2)

    invalid_rows = condition1 | condition2 | condition3 | condition4
    return df_suicide_imputed[~invalid_rows].copy()

def rename_to_text(df_suicide):
    df_suicide_text =df_suicide.copy()
    mapping = {
        "q26": {1.0: "Yes", 2.0: "No", np.nan: "Null"},
        "q27": {1.0: "Yes", 2.0: "No", np.nan: "Null"},
        "q28": {1.0: "Yes", 2.0: "No", np.nan: "Null"},
        "q29": {
            1.0: "0 times",
            2.0: "1 time",
            3.0: "2 or 3 times",
            4.0: "4 or 5 times",
            5.0: "6 or more times",
            np.nan: "Null"
        },
        "q30": {1.0: "No suicide attempts", 2.0: "Yes", 3.0: "No", np.nan: "Null"},
    }
    df_suicide_text = df_suicide_text.replace(mapping)
    df_suicide_text = df_suicide_text.rename(columns={'q26':'Q26 Depressed','q27':'Q27 Considered', 'q28':'Q28 Plan', 'q29':'Q29 Attempted', 'q30':'Q30 Injurious'})
    return df_suicide_text

def create_sankey_data(df, name):
    sankey_data = rename_to_text(df)
    detailed_labels = [f"{col}: {value}" for col in sankey_data.columns for value in sankey_data[col].unique()]
    label_indices = {label: idx for idx, label in enumerate(detailed_labels)}

    sources_detailed, targets_detailed, values_detailed = [], [], []

    for i in range(len(sankey_data.columns) - 1):
        col1, col2 = sankey_data.columns[i], sankey_data.columns[i + 1]
        flow_counts = sankey_data.groupby([col1, col2]).size().reset_index(name='count')
        for _, row in flow_counts.iterrows():
            sources_detailed.append(label_indices[f"{col1}: {row[col1]}"])
            targets_detailed.append(label_indices[f"{col2}: {row[col2]}"])
            values_detailed.append(row['count'])

    fig_detailed = go.Figure(data=[go.Sankey(
        node=dict(
            pad=15,
            thickness=20,
            line=dict(color="black", width=0.5),
            label=detailed_labels,
        ),
        link=dict(
            source=sources_detailed,
            target=targets_detailed,
            value=values_detailed
        ),
        textfont=dict(color='black', size=15)
    )])

    fig_detailed.update_layout(title_text=f"Sankey Diagram: {name}", font_size=15, height=600)
    return fig_detailed

df_clean = preprocess_suicide_data(df)
df_clean.dropna(inplace=True, subset=['q26','q27', 'q29','q30'])
sankey_fig = create_sankey_data(df_clean, "Clean Suicide Data")

output_path = "nextjs-dashboard/public/sankey_chart.html"
sankey_fig.write_html(output_path, include_plotlyjs='cdn', full_html=True)
print(f"Sankey chart generated at: {output_path}")
