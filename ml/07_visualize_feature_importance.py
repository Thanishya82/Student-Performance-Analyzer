
import pandas as pd
import plotly.express as px

# Load feature importance results
with_grades = pd.read_csv(
    "data/feature_importance_with_grades.csv"
)

without_grades = pd.read_csv(
    "data/feature_importance_without_grades.csv"
)


def create_chart(data, title, output_file):

    # Select top 10 features
    top_features = data.head(10).sort_values(
        by="Importance",
        ascending=True
    ).copy()

    # Log scale cannot display zero or negative values
    # Filter those values if present
    top_features = top_features[
        top_features["Importance"] > 0
    ]

    fig = px.bar(
        top_features,
        x="Importance",
        y="Feature",
        orientation="h",
        error_x="Std_Deviation",
        title=title,
        labels={
            "Importance": "Increase in MAE (log scale)",
            "Feature": "Feature"
        },
        text="Importance"
    )

    fig.update_traces(
        texttemplate="%{text:.3f}",
        textposition="outside"
    )

    fig.update_xaxes(type="log")

    fig.update_layout(
        template="plotly_white",
        height=550,
        xaxis_title="Increase in MAE (log scale)",
        yaxis_title="Feature"
    )

    fig.write_html(output_file)
    fig.show()

    print(f"Chart saved: {output_file}")


# Chart 1
create_chart(
    with_grades,
    "Feature Importance - With Previous Grades",
    "data/feature_importance_with_grades.html"
)

# Chart 2
create_chart(
    without_grades,
    "Feature Importance - Without Previous Grades",
    "data/feature_importance_without_grades.html"
)

print("\nVisualizations completed successfully!")
