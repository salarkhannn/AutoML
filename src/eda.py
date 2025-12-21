import pandas as pd
import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def show_basic_info(df):
    """
    Displays basic metadata about the dataframe.
    """
    st.write("### Dataset Overview")
    st.write(f"**Shape:** {df.shape[0]} rows, {df.shape[1]} columns")
    
    st.write("**Column Data Types:**")
    st.dataframe(df.dtypes.astype(str).to_frame(name="Type").T)
    
    st.write("**Summary Statistics:**")
    st.dataframe(df.describe())

def analyze_missing_values(df):
    """
    Calculates and displays missing values.
    """
    st.write("### Missing Values Analysis")
    missing = df.isnull().sum()
    missing_percent = (missing / len(df)) * 100
    missing_df = pd.DataFrame({"Missing Count": missing, "Percentage": missing_percent})
    missing_df = missing_df[missing_df["Missing Count"] > 0].sort_values(by="Percentage", ascending=False)
    
    if not missing_df.empty:
        st.dataframe(missing_df)
        fig = px.bar(
            missing_df, 
            x=missing_df.index, 
            y="Percentage",
            title="Missing Values Percentage per Column",
            labels={'x': 'Column', 'Percentage': 'Missing %'}
        )
        fig.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("No missing values found!")

def detect_outliers(df):
    """
    Detects outliers using IQR method for numerical columns.
    """
    st.write("### Outlier Detection (IQR Method)")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    outlier_info = {}
    
    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
        if not outliers.empty:
            outlier_info[col] = len(outliers)
            
    if outlier_info:
        st.write(f"Found outliers in {len(outlier_info)} columns:")
        st.json(outlier_info)
    else:
        st.success("No significant outliers detected using IQR.")

def plot_correlation(df):
    """
    Plots correlation heatmap for numerical columns.
    """
    st.write("### Correlation Heatmap")
    numerical_df = df.select_dtypes(include=[np.number])
    if not numerical_df.empty:
        corr_matrix = numerical_df.corr()
        fig = px.imshow(
            corr_matrix,
            text_auto='.2f',
            color_continuous_scale='RdBu_r',
            aspect='auto',
            title='Correlation Heatmap'
        )
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numerical columns for correlation heatmap.")

def plot_distributions(df):
    """
    Plots histograms for numerical columns.
    """
    st.write("### Numerical Distributions")
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    if len(numerical_cols) > 0:
        col_to_plot = st.selectbox("Select Numerical Column to Visualize", numerical_cols, key="num_dist")
        fig = px.histogram(
            df, 
            x=col_to_plot, 
            marginal='box',
            title=f'Distribution of {col_to_plot}',
            nbins=30
        )
        fig.update_traces(marker_line_width=1, marker_line_color='white')
        st.plotly_chart(fig, use_container_width=True)

def plot_categorical_distributions(df):
    """
    Plots bar charts for categorical columns.
    """
    st.write("### Categorical Distributions")
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        col_to_plot = st.selectbox("Select Categorical Column to Visualize", categorical_cols, key="cat_dist")
        value_counts = df[col_to_plot].value_counts()
        fig = px.bar(
            x=value_counts.values,
            y=value_counts.index,
            orientation='h',
            title=f'Distribution of {col_to_plot}',
            labels={'x': 'Count', 'y': col_to_plot}
        )
        st.plotly_chart(fig, use_container_width=True)

def show_class_distribution(df, target_col):
    """
    Displays class distribution for the target variable.
    """
    if target_col in df.columns:
        st.write(f"### Class Distribution for Target: '{target_col}'")
        value_counts = df[target_col].value_counts()
        fig = px.bar(
            x=value_counts.index,
            y=value_counts.values,
            title=f'Class Distribution for {target_col}',
            labels={'x': target_col, 'y': 'Count'}
        )
        st.plotly_chart(fig, use_container_width=True)
        st.write(df[target_col].value_counts(normalize=True))


def plot_pairplot(df, target_col=None):
    """
    Creates a scatter matrix (pairplot) for numerical columns.
    """
    st.write("### Pairwise Feature Relationships")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numerical_cols) < 2:
        st.info("Need at least 2 numerical columns for pairplot.")
        return
    
    # Limit to first 5 numerical columns for performance
    if len(numerical_cols) > 5:
        cols_to_plot = st.multiselect(
            "Select columns for pairplot (max 5 recommended):",
            numerical_cols,
            default=numerical_cols[:4],
            key="pairplot_cols"
        )
        if len(cols_to_plot) < 2:
            st.warning("Please select at least 2 columns.")
            return
    else:
        cols_to_plot = numerical_cols
    
    if target_col and target_col in df.columns:
        fig = px.scatter_matrix(
            df,
            dimensions=cols_to_plot,
            color=target_col,
            title="Pairwise Scatter Matrix (colored by target)"
        )
    else:
        fig = px.scatter_matrix(
            df,
            dimensions=cols_to_plot,
            title="Pairwise Scatter Matrix"
        )
    
    fig.update_layout(height=700)
    fig.update_traces(diagonal_visible=False, showupperhalf=False)
    st.plotly_chart(fig, use_container_width=True)


def plot_boxplots(df, target_col=None):
    """
    Creates box plots for numerical columns, optionally grouped by target.
    """
    st.write("### Box Plots")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numerical_cols:
        st.info("No numerical columns available for box plots.")
        return
    
    col_to_plot = st.selectbox(
        "Select column for box plot:",
        numerical_cols,
        key="boxplot_col"
    )
    
    if target_col and target_col in df.columns:
        fig = px.box(
            df,
            x=target_col,
            y=col_to_plot,
            color=target_col,
            title=f'Box Plot of {col_to_plot} by {target_col}',
            points="outliers"
        )
    else:
        fig = px.box(
            df,
            y=col_to_plot,
            title=f'Box Plot of {col_to_plot}',
            points="outliers"
        )
    
    st.plotly_chart(fig, use_container_width=True)


def plot_violin(df, target_col=None):
    """
    Creates violin plots for numerical columns.
    """
    st.write("### Violin Plots")
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if not numerical_cols:
        st.info("No numerical columns available for violin plots.")
        return
    
    col_to_plot = st.selectbox(
        "Select column for violin plot:",
        numerical_cols,
        key="violin_col"
    )
    
    if target_col and target_col in df.columns:
        fig = px.violin(
            df,
            x=target_col,
            y=col_to_plot,
            color=target_col,
            box=True,
            points="outliers",
            title=f'Violin Plot of {col_to_plot} by {target_col}'
        )
    else:
        fig = px.violin(
            df,
            y=col_to_plot,
            box=True,
            points="outliers",
            title=f'Violin Plot of {col_to_plot}'
        )
    
    st.plotly_chart(fig, use_container_width=True)


def plot_feature_importance_preview(df, target_col):
    """
    Shows feature variance/importance preview using correlation with target.
    """
    st.write("### Feature Relevance Preview")
    
    if not target_col or target_col not in df.columns:
        st.info("Please select a target column to see feature relevance.")
        return
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numerical_cols:
        numerical_cols.remove(target_col)
    
    if not numerical_cols:
        st.info("No numerical features available for analysis.")
        return
    
    # Calculate correlation with target (for numerical targets)
    try:
        # Try to encode target if categorical
        if df[target_col].dtype == 'object':
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            target_encoded = le.fit_transform(df[target_col].fillna('missing'))
        else:
            target_encoded = df[target_col].fillna(df[target_col].median())
        
        correlations = {}
        for col in numerical_cols:
            corr = df[col].fillna(df[col].median()).corr(pd.Series(target_encoded))
            correlations[col] = abs(corr) if not np.isnan(corr) else 0
        
        corr_df = pd.DataFrame({
            'Feature': list(correlations.keys()),
            'Correlation with Target': list(correlations.values())
        }).sort_values('Correlation with Target', ascending=True)
        
        fig = px.bar(
            corr_df,
            x='Correlation with Target',
            y='Feature',
            orientation='h',
            title=f'Feature Correlation with {target_col} (Absolute Values)',
            color='Correlation with Target',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=max(400, len(numerical_cols) * 25))
        st.plotly_chart(fig, use_container_width=True)
        
    except Exception as e:
        st.warning(f"Could not compute feature correlations: {str(e)}")


def plot_scatter_with_target(df, target_col):
    """
    Interactive scatter plot between two features colored by target.
    """
    st.write("### Feature Scatter Plot")
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numerical_cols) < 2:
        st.info("Need at least 2 numerical columns for scatter plot.")
        return
    
    col1, col2 = st.columns(2)
    with col1:
        x_col = st.selectbox("Select X-axis:", numerical_cols, key="scatter_x")
    with col2:
        y_options = [c for c in numerical_cols if c != x_col]
        y_col = st.selectbox("Select Y-axis:", y_options, key="scatter_y")
    
    if target_col and target_col in df.columns:
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            color=target_col,
            title=f'{x_col} vs {y_col} (colored by {target_col})',
            hover_data=df.columns[:5].tolist()
        )
    else:
        fig = px.scatter(
            df,
            x=x_col,
            y=y_col,
            title=f'{x_col} vs {y_col}',
            hover_data=df.columns[:5].tolist()
        )
    
    fig.update_traces(marker=dict(size=8, opacity=0.7))
    st.plotly_chart(fig, use_container_width=True)


def plot_data_overview(df):
    """
    Shows data overview with data types and basic stats.
    """
    st.write("### Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Rows", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        st.metric("Numerical", len(df.select_dtypes(include=[np.number]).columns))
    with col4:
        st.metric("Categorical", len(df.select_dtypes(include=['object', 'category']).columns))
    
    # Data types visualization
    dtype_counts = df.dtypes.astype(str).value_counts()
    fig = px.pie(
        values=dtype_counts.values,
        names=dtype_counts.index,
        title='Data Types Distribution',
        hole=0.4
    )
    st.plotly_chart(fig, use_container_width=True)


def plot_missing_heatmap(df):
    """
    Creates a heatmap showing missing data patterns.
    """
    st.write("### Missing Data Pattern")
    
    missing_matrix = df.isnull().astype(int)
    
    if missing_matrix.sum().sum() == 0:
        st.success("No missing values in the dataset!")
        return
    
    # Sample if too many rows
    if len(df) > 100:
        sample_df = missing_matrix.sample(100, random_state=42)
    else:
        sample_df = missing_matrix
    
    fig = px.imshow(
        sample_df.T,
        color_continuous_scale=['#ffffff', '#e74c3c'],
        title='Missing Values Pattern (Red = Missing)',
        labels={'x': 'Sample Index', 'y': 'Feature', 'color': 'Missing'}
    )
    fig.update_layout(height=max(300, len(df.columns) * 20))
    st.plotly_chart(fig, use_container_width=True)

