"""
Auto-Generated Report Module for AutoML Classification System

This module generates comprehensive PDF and HTML reports summarizing
the entire AutoML pipeline including dataset info, EDA findings,
preprocessing decisions, model training results, and recommendations.
"""

from fpdf import FPDF
import pandas as pd
import numpy as np
from datetime import datetime
import io
import base64


class AutoMLReport(FPDF):
    """Custom PDF class with header and footer."""
    
    def __init__(self):
        super().__init__()
        self.set_auto_page_break(auto=True, margin=15)
    
    def header(self):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, 'AutoML Classification Report', 0, 1, 'C')
        self.set_font('Arial', 'I', 8)
        self.cell(0, 5, f'Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 0, 1, 'C')
        self.ln(5)
    
    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')
    
    def chapter_title(self, title):
        self.set_font('Arial', 'B', 14)
        self.set_fill_color(52, 73, 94)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10, title, 0, 1, 'L', True)
        self.set_text_color(0, 0, 0)
        self.ln(2)
    
    def section_title(self, title):
        self.set_font('Arial', 'B', 11)
        self.set_text_color(41, 128, 185)
        self.cell(0, 8, title, 0, 1, 'L')
        self.set_text_color(0, 0, 0)
    
    def body_text(self, text):
        self.set_font('Arial', '', 10)
        self.multi_cell(0, 5, text)
        self.ln(2)
    
    def add_table(self, headers, data, col_widths=None):
        """Add a table to the PDF."""
        if col_widths is None:
            col_widths = [190 // len(headers)] * len(headers)
        
        # Header
        self.set_font('Arial', 'B', 9)
        self.set_fill_color(189, 195, 199)
        for i, header in enumerate(headers):
            self.cell(col_widths[i], 7, str(header), 1, 0, 'C', True)
        self.ln()
        
        # Data rows
        self.set_font('Arial', '', 9)
        for row in data:
            for i, cell in enumerate(row):
                self.cell(col_widths[i], 6, str(cell)[:25], 1, 0, 'C')
            self.ln()
        self.ln(3)


def generate_pdf_report(
    dataset_info=None,
    eda_summary=None,
    issues_detected=None,
    preprocessing_decisions=None,
    preprocessing_summary=None,
    model_results=None,
    best_model_name=None,
    filename="automl_report.pdf"
):
    """
    Generates a comprehensive PDF report of the AutoML process.
    
    Args:
        dataset_info: Dict with dataset information (shape, columns, etc.)
        eda_summary: Dict with EDA findings
        issues_detected: List of detected issues
        preprocessing_decisions: Dict of user decisions for each issue
        preprocessing_summary: Dict with preprocessing statistics
        model_results: Dict of model training results
        best_model_name: Name of the best performing model
        filename: Output filename
    
    Returns:
        bytes: PDF content as bytes for download
    """
    pdf = AutoMLReport()
    pdf.add_page()
    
    # Title Page
    pdf.set_font('Arial', 'B', 24)
    pdf.ln(30)
    pdf.cell(0, 20, 'AutoML Classification Report', 0, 1, 'C')
    pdf.set_font('Arial', 'I', 12)
    pdf.cell(0, 10, f'Generated: {datetime.now().strftime("%B %d, %Y at %H:%M")}', 0, 1, 'C')
    pdf.ln(20)
    
    # Executive Summary
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, 'Executive Summary', 0, 1, 'L')
    pdf.set_font('Arial', '', 10)
    
    if best_model_name and model_results and best_model_name in model_results:
        best = model_results[best_model_name]
        summary_text = f"""
This report summarizes the automated machine learning pipeline for a classification task. 
The best performing model is {best_model_name} with an F1-Score of {best.get('f1_score', 0):.4f} 
and Accuracy of {best.get('accuracy', 0):.4f}.
        """
        pdf.multi_cell(0, 5, summary_text.strip())
    else:
        pdf.multi_cell(0, 5, "This report summarizes the automated machine learning pipeline for a classification task.")
    
    pdf.ln(10)
    
    # Section 1: Dataset Overview
    pdf.add_page()
    pdf.chapter_title('1. Dataset Overview')
    
    if dataset_info:
        pdf.section_title('Dataset Statistics')
        pdf.body_text(f"Total Samples: {dataset_info.get('n_samples', 'N/A')}")
        pdf.body_text(f"Total Features: {dataset_info.get('n_features', 'N/A')}")
        pdf.body_text(f"Target Column: {dataset_info.get('target_column', 'N/A')}")
        pdf.body_text(f"Number of Classes: {dataset_info.get('n_classes', 'N/A')}")
        
        if 'class_distribution' in dataset_info:
            pdf.section_title('Class Distribution')
            for cls, count in dataset_info['class_distribution'].items():
                pdf.body_text(f"  - {cls}: {count} samples")
        
        if 'column_types' in dataset_info:
            pdf.section_title('Feature Types')
            pdf.body_text(f"Numerical Features: {dataset_info['column_types'].get('numerical', 0)}")
            pdf.body_text(f"Categorical Features: {dataset_info['column_types'].get('categorical', 0)}")
    else:
        pdf.body_text("Dataset information not available.")
    
    # Section 2: EDA Findings
    pdf.add_page()
    pdf.chapter_title('2. Exploratory Data Analysis')
    
    if eda_summary:
        # Data Types Summary
        if 'data_types' in eda_summary and eda_summary['data_types']:
            pdf.section_title('Data Types Summary')
            dt = eda_summary['data_types']
            pdf.body_text(f"Total Features: {dt.get('total_features', 'N/A')}")
            pdf.body_text(f"Numerical Features: {dt.get('numerical', 0)}")
            pdf.body_text(f"Categorical Features: {dt.get('categorical', 0)}")
            pdf.ln(2)
        
        # Numerical Statistics
        if 'numerical_stats' in eda_summary and eda_summary['numerical_stats']:
            pdf.section_title('Numerical Features Statistics')
            headers = ['Feature', 'Mean', 'Std', 'Min', 'Max']
            data = []
            for col, stats in list(eda_summary['numerical_stats'].items())[:8]:  # Limit to 8 features
                data.append([
                    col[:15],
                    str(stats.get('mean', 'N/A')),
                    str(stats.get('std', 'N/A')),
                    str(stats.get('min', 'N/A')),
                    str(stats.get('max', 'N/A'))
                ])
            if data:
                pdf.add_table(headers, data, col_widths=[50, 35, 35, 35, 35])
        
        # Categorical Statistics
        if 'categorical_stats' in eda_summary and eda_summary['categorical_stats']:
            pdf.section_title('Categorical Features Summary')
            for col, stats in eda_summary['categorical_stats'].items():
                pdf.body_text(f"  - {col}: {stats.get('unique_values', 0)} unique values, "
                            f"most common: '{stats.get('most_common', 'N/A')}' ({stats.get('most_common_count', 0)} occurrences)")
            pdf.ln(2)
        
        # Correlation Analysis
        if 'correlations' in eda_summary and eda_summary['correlations']:
            pdf.section_title('Significant Correlations (|r| > 0.5)')
            for corr in eda_summary['correlations'][:5]:  # Limit to top 5
                corr_val = corr.get('correlation', 0)
                strength = "strong positive" if corr_val > 0.7 else "moderate positive" if corr_val > 0 else "strong negative" if corr_val < -0.7 else "moderate negative"
                pdf.body_text(f"  - {corr.get('feature1', 'N/A')} & {corr.get('feature2', 'N/A')}: {corr_val} ({strength})")
            pdf.ln(2)
        
        # Missing Values
        if 'missing_values' in eda_summary:
            pdf.section_title('Missing Values')
            if eda_summary['missing_values']:
                for col, info in eda_summary['missing_values'].items():
                    pdf.body_text(f"  - {col}: {info.get('count', 0)} missing ({info.get('percentage', 0):.1f}%)")
            else:
                pdf.body_text("No missing values detected.")
            pdf.ln(2)
        
        # Outliers
        if 'outliers' in eda_summary:
            pdf.section_title('Outliers Detected (IQR Method)')
            if eda_summary['outliers']:
                for col, count in eda_summary['outliers'].items():
                    pdf.body_text(f"  - {col}: {count} outliers")
            else:
                pdf.body_text("No significant outliers detected.")
    else:
        pdf.body_text("EDA summary not available.")
    
    # Section 3: Issues Detected
    pdf.add_page()
    pdf.chapter_title('3. Data Quality Issues')
    
    if issues_detected:
        for i, issue in enumerate(issues_detected, 1):
            issue_type = issue.get('type', 'Unknown')
            severity = issue.get('severity', 'unknown')
            column = issue.get('column', 'N/A')
            
            pdf.section_title(f'Issue {i}: {issue_type.replace("_", " ").title()}')
            pdf.body_text(f"Severity: {severity.upper()}")
            pdf.body_text(f"Affected Column: {column}")
            pdf.body_text(f"Suggested Fix: {issue.get('fix_description', 'N/A')}")
            pdf.ln(3)
    else:
        pdf.body_text("No significant data quality issues detected.")
    
    # Section 4: Preprocessing Decisions
    pdf.add_page()
    pdf.chapter_title('4. Preprocessing Pipeline')
    
    if preprocessing_summary:
        pdf.section_title('Data Transformation Summary')
        pdf.body_text(f"Original Shape: {preprocessing_summary.get('original_shape', 'N/A')}")
        pdf.body_text(f"Processed Shape: {preprocessing_summary.get('processed_shape', 'N/A')}")
        pdf.body_text(f"Rows Removed: {preprocessing_summary.get('rows_removed', 0)}")
        pdf.body_text(f"Columns Added/Removed: {preprocessing_summary.get('columns_removed', 0)}")
        
        if 'action_log' in preprocessing_summary:
            pdf.section_title('Actions Taken')
            for action in preprocessing_summary['action_log']:
                pdf.body_text(f"  - {action}")
    
    if preprocessing_decisions:
        pdf.section_title('User Decisions')
        for issue_type, decision in preprocessing_decisions.items():
            pdf.body_text(f"  - {issue_type}: {decision}")
    
    # Section 5: Model Training Results
    pdf.add_page()
    pdf.chapter_title('5. Model Training & Evaluation')
    
    if model_results:
        # Summary table
        pdf.section_title('Model Performance Comparison')
        
        headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
        data = []
        
        # Sort by F1-score
        sorted_models = sorted(model_results.items(), 
                              key=lambda x: x[1].get('f1_score', 0), 
                              reverse=True)
        
        for name, result in sorted_models:
            data.append([
                name[:20],
                f"{result.get('accuracy', 0):.3f}",
                f"{result.get('precision', 0):.3f}",
                f"{result.get('recall', 0):.3f}",
                f"{result.get('f1_score', 0):.3f}"
            ])
        
        pdf.add_table(headers, data, col_widths=[50, 30, 30, 30, 30])
        
        # Best model details
        if best_model_name and best_model_name in model_results:
            pdf.section_title(f'Best Model: {best_model_name}')
            best = model_results[best_model_name]
            
            pdf.body_text(f"Accuracy: {best.get('accuracy', 0):.4f}")
            pdf.body_text(f"Precision: {best.get('precision', 0):.4f}")
            pdf.body_text(f"Recall: {best.get('recall', 0):.4f}")
            pdf.body_text(f"F1-Score: {best.get('f1_score', 0):.4f}")
            
            if best.get('roc_auc'):
                pdf.body_text(f"ROC-AUC: {best['roc_auc']:.4f}")
            
            pdf.body_text(f"Training Time: {best.get('training_time', 0):.2f} seconds")
            
            if best.get('best_params'):
                pdf.section_title('Optimized Hyperparameters')
                for param, value in best['best_params'].items():
                    pdf.body_text(f"  - {param}: {value}")
    else:
        pdf.body_text("Model training results not available.")
    
    # Section 6: Recommendations
    pdf.add_page()
    pdf.chapter_title('6. Recommendations')
    
    if best_model_name and model_results and best_model_name in model_results:
        best = model_results[best_model_name]
        
        pdf.section_title('Model Selection Justification')
        pdf.body_text(f"""
{best_model_name} was selected as the best model based on F1-Score optimization, 
which balances precision and recall. This model achieved:
- F1-Score: {best.get('f1_score', 0):.4f}
- Accuracy: {best.get('accuracy', 0):.4f}
        """.strip())
        
        # Performance interpretation
        f1 = best.get('f1_score', 0)
        if f1 >= 0.9:
            interpretation = "Excellent performance. The model is ready for deployment."
        elif f1 >= 0.8:
            interpretation = "Good performance. Consider deploying with monitoring."
        elif f1 >= 0.7:
            interpretation = "Acceptable performance. Consider feature engineering or more data."
        else:
            interpretation = "Performance needs improvement. Consider collecting more data or trying different features."
        
        pdf.section_title('Performance Interpretation')
        pdf.body_text(interpretation)
        
        pdf.section_title('Next Steps')
        pdf.body_text("1. Validate the model on new, unseen data")
        pdf.body_text("2. Monitor model performance in production")
        pdf.body_text("3. Consider periodic retraining with new data")
        pdf.body_text("4. Document model decisions for stakeholders")
    
    # Generate PDF bytes
    pdf_output = pdf.output(dest='S').encode('latin-1')
    return pdf_output


def generate_html_report(
    dataset_info=None,
    eda_summary=None,
    issues_detected=None,
    preprocessing_decisions=None,
    preprocessing_summary=None,
    model_results=None,
    best_model_name=None
):
    """
    Generates an HTML report of the AutoML process.
    
    Returns:
        str: HTML content as string
    """
    
    # Build model comparison table
    model_table_rows = ""
    if model_results:
        sorted_models = sorted(model_results.items(), 
                              key=lambda x: x[1].get('f1_score', 0), 
                              reverse=True)
        for name, result in sorted_models:
            is_best = "⭐ " if name == best_model_name else ""
            model_table_rows += f"""
            <tr>
                <td>{is_best}{name}</td>
                <td>{result.get('accuracy', 0):.4f}</td>
                <td>{result.get('precision', 0):.4f}</td>
                <td>{result.get('recall', 0):.4f}</td>
                <td>{result.get('f1_score', 0):.4f}</td>
                <td>{result.get('roc_auc', 'N/A') if isinstance(result.get('roc_auc'), str) else f"{result.get('roc_auc', 0):.4f}" if result.get('roc_auc') else 'N/A'}</td>
            </tr>
            """
    
    # Build issues list
    issues_html = ""
    if issues_detected:
        for issue in issues_detected:
            severity_color = {'high': '#e74c3c', 'medium': '#f39c12', 'low': '#27ae60'}.get(
                issue.get('severity', 'low'), '#95a5a6'
            )
            issues_html += f"""
            <div class="issue-card" style="border-left: 4px solid {severity_color};">
                <h4>{issue.get('type', 'Unknown').replace('_', ' ').title()}</h4>
                <p><strong>Column:</strong> {issue.get('column', 'N/A')}</p>
                <p><strong>Severity:</strong> <span style="color: {severity_color};">{issue.get('severity', 'unknown').upper()}</span></p>
                <p><strong>Suggested Fix:</strong> {issue.get('fix_description', 'N/A')}</p>
            </div>
            """
    else:
        issues_html = "<p>No significant data quality issues detected.</p>"
    
    # Build preprocessing actions
    preprocessing_html = ""
    if preprocessing_summary and 'action_log' in preprocessing_summary:
        for action in preprocessing_summary['action_log']:
            preprocessing_html += f"<li>{action}</li>"
    
    # Best model info
    best_model_html = ""
    if best_model_name and model_results and best_model_name in model_results:
        best = model_results[best_model_name]
        best_model_html = f"""
        <div class="best-model-card">
            <h3>🏆 Best Model: {best_model_name}</h3>
            <div class="metrics-grid">
                <div class="metric">
                    <span class="metric-value">{best.get('accuracy', 0):.2%}</span>
                    <span class="metric-label">Accuracy</span>
                </div>
                <div class="metric">
                    <span class="metric-value">{best.get('f1_score', 0):.4f}</span>
                    <span class="metric-label">F1-Score</span>
                </div>
                <div class="metric">
                    <span class="metric-value">{best.get('precision', 0):.4f}</span>
                    <span class="metric-label">Precision</span>
                </div>
                <div class="metric">
                    <span class="metric-value">{best.get('recall', 0):.4f}</span>
                    <span class="metric-label">Recall</span>
                </div>
            </div>
        </div>
        """
    
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AutoML Classification Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ 
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; 
            line-height: 1.6; 
            color: #333;
            background: #f5f6fa;
        }}
        .container {{ max-width: 1000px; margin: 0 auto; padding: 20px; }}
        .header {{ 
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white; 
            padding: 40px; 
            text-align: center;
            border-radius: 10px;
            margin-bottom: 30px;
        }}
        .header h1 {{ font-size: 2.5em; margin-bottom: 10px; }}
        .header p {{ opacity: 0.9; }}
        .section {{ 
            background: white; 
            border-radius: 10px; 
            padding: 25px; 
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .section h2 {{ 
            color: #667eea; 
            border-bottom: 2px solid #667eea; 
            padding-bottom: 10px;
            margin-bottom: 20px;
        }}
        table {{ 
            width: 100%; 
            border-collapse: collapse; 
            margin: 15px 0;
        }}
        th, td {{ 
            padding: 12px; 
            text-align: center; 
            border: 1px solid #ddd; 
        }}
        th {{ 
            background: #667eea; 
            color: white; 
        }}
        tr:nth-child(even) {{ background: #f8f9fa; }}
        tr:hover {{ background: #e8f4fd; }}
        .issue-card {{ 
            background: #f8f9fa; 
            padding: 15px; 
            margin: 10px 0; 
            border-radius: 5px;
        }}
        .best-model-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            text-align: center;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-top: 20px;
        }}
        .metric {{
            background: rgba(255,255,255,0.2);
            padding: 15px;
            border-radius: 8px;
        }}
        .metric-value {{ 
            font-size: 1.8em; 
            font-weight: bold; 
            display: block;
        }}
        .metric-label {{ 
            font-size: 0.9em; 
            opacity: 0.9;
        }}
        .footer {{ 
            text-align: center; 
            padding: 20px; 
            color: #666;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🤖 AutoML Classification Report</h1>
            <p>Generated on {datetime.now().strftime("%B %d, %Y at %H:%M")}</p>
        </div>
        
        {best_model_html}
        
        <div class="section">
            <h2>📊 Dataset Overview</h2>
            <p><strong>Total Samples:</strong> {dataset_info.get('n_samples', 'N/A') if dataset_info else 'N/A'}</p>
            <p><strong>Total Features:</strong> {dataset_info.get('n_features', 'N/A') if dataset_info else 'N/A'}</p>
            <p><strong>Target Column:</strong> {dataset_info.get('target_column', 'N/A') if dataset_info else 'N/A'}</p>
            <p><strong>Number of Classes:</strong> {dataset_info.get('n_classes', 'N/A') if dataset_info else 'N/A'}</p>
        </div>
        
        <div class="section">
            <h2>⚠️ Data Quality Issues</h2>
            {issues_html}
        </div>
        
        <div class="section">
            <h2>🔧 Preprocessing Pipeline</h2>
            <p><strong>Original Shape:</strong> {preprocessing_summary.get('original_shape', 'N/A') if preprocessing_summary else 'N/A'}</p>
            <p><strong>Processed Shape:</strong> {preprocessing_summary.get('processed_shape', 'N/A') if preprocessing_summary else 'N/A'}</p>
            <h4>Actions Taken:</h4>
            <ul>{preprocessing_html if preprocessing_html else '<li>No preprocessing actions recorded</li>'}</ul>
        </div>
        
        <div class="section">
            <h2>🏆 Model Comparison</h2>
            <table>
                <tr>
                    <th>Model</th>
                    <th>Accuracy</th>
                    <th>Precision</th>
                    <th>Recall</th>
                    <th>F1-Score</th>
                    <th>ROC-AUC</th>
                </tr>
                {model_table_rows}
            </table>
        </div>
        
        <div class="section">
            <h2>💡 Recommendations</h2>
            <ol>
                <li>Validate the model on new, unseen data before deployment</li>
                <li>Monitor model performance in production for drift</li>
                <li>Consider periodic retraining with new data</li>
                <li>Document model decisions for stakeholders</li>
            </ol>
        </div>
        
        <div class="footer">
            <p>Report generated by AutoML Classification System</p>
        </div>
    </div>
</body>
</html>
    """
    
    return html_content


def get_report_data_from_session(session_state):
    """
    Extracts all necessary data from Streamlit session state for report generation.
    
    Args:
        session_state: Streamlit session state object
    
    Returns:
        dict: All data needed for report generation
    """
    df = session_state.get('df')
    target_col = session_state.get('target_col')
    
    # Dataset info
    dataset_info = None
    if df is not None:
        dataset_info = {
            'n_samples': len(df),
            'n_features': len(df.columns) - 1 if target_col else len(df.columns),
            'target_column': target_col,
            'n_classes': df[target_col].nunique() if target_col else None,
            'class_distribution': df[target_col].value_counts().to_dict() if target_col else None,
            'column_types': {
                'numerical': len(df.select_dtypes(include=['number']).columns),
                'categorical': len(df.select_dtypes(include=['object', 'category']).columns)
            }
        }
    
    return {
        'dataset_info': dataset_info,
        'eda_summary': session_state.get('eda_summary'),
        'issues_detected': session_state.get('issues_detected', []),
        'preprocessing_decisions': session_state.get('preprocessing_decisions'),
        'preprocessing_summary': session_state.get('preprocessing_summary'),
        'model_results': session_state.get('model_results'),
        'best_model_name': session_state.get('best_model_name')
    }
