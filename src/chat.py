"""
Chat module for AI-powered conversational data analysis using GROQ API.
"""

import os
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from groq import Groq
from dotenv import load_dotenv
import traceback
import re
from io import StringIO
import sys

# Load environment variables
load_dotenv()


class DataChatAssistant:
    """AI assistant for conversational data analysis."""
    
    def __init__(self):
        """Initialize the GROQ client."""
        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.client = Groq(api_key=api_key)
        self.model = "meta-llama/llama-4-maverick-17b-128e-instruct"
    
    def prepare_dataset_context(self, df):
        """
        Prepare dataset context information for the LLM.
        
        Args:
            df: pandas DataFrame
            
        Returns:
            str: Formatted context string
        """
        context = []
        
        # Basic info
        context.append(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
        context.append(f"\nColumns and Data Types:")
        for col, dtype in df.dtypes.items():
            context.append(f"  - {col}: {dtype}")
        
        # Sample data
        context.append(f"\nFirst 5 rows:")
        context.append(df.head().to_string())
        
        # Summary statistics for numerical columns
        numerical_cols = df.select_dtypes(include=['number']).columns.tolist()
        if numerical_cols:
            context.append(f"\nNumerical columns summary:")
            context.append(df[numerical_cols].describe().to_string())
        
        # Categorical columns info
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if categorical_cols:
            context.append(f"\nCategorical columns (unique values):")
            for col in categorical_cols[:10]:  # Limit to first 10 to avoid overwhelming context
                n_unique = df[col].nunique()
                context.append(f"  - {col}: {n_unique} unique values")
                if n_unique <= 10:
                    context.append(f"    Values: {', '.join(df[col].unique().astype(str).tolist())}")
        
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            context.append(f"\nMissing values:")
            for col in missing[missing > 0].index:
                context.append(f"  - {col}: {missing[col]} ({missing[col]/len(df)*100:.1f}%)")
        
        return "\n".join(context)
    
    def get_system_prompt(self, dataset_context):
        """
        Create the system prompt with dataset context.
        
        Args:
            dataset_context: str, formatted dataset information
            
        Returns:
            str: System prompt
        """
        return f"""You are a helpful data analysis assistant. You have access to a pandas DataFrame named 'df' with the following information:

{dataset_context}

Your role is to:
1. Answer questions about the dataset using the context provided
2. Generate visualizations when requested using Plotly
3. Provide insights and statistical analysis
4. Write Python code for visualizations when appropriate

When generating visualizations:
- The following modules are ALREADY IMPORTED: pd (pandas), np (numpy), px (plotly.express), go (plotly.graph_objects), df (the DataFrame)
- DO NOT include import statements in your code - the modules are already available
- Wrap your code in ```python``` code blocks
- Create a variable called 'fig' for the Plotly figure
- Use actual column names from the dataset
- Add proper titles and labels
- Handle missing values appropriately

Example visualization code format (NO imports needed):
```python
fig = px.histogram(df, x='column_name', title='Distribution of Column Name')
```

Another example:
```python
fig = px.scatter(df, x='feature1', y='feature2', color='target', title='Feature Comparison')
```

Be concise, clear, and helpful. Reference actual data from the dataset in your responses."""
    
    def chat(self, user_message, chat_history, dataset_context):
        """
        Send a message to the chat and get a response.
        
        Args:
            user_message: str, user's message
            chat_history: list of dicts with 'role' and 'content'
            dataset_context: str, formatted dataset information
            
        Returns:
            str: Assistant's response
        """
        # Build messages list
        messages = [
            {"role": "system", "content": self.get_system_prompt(dataset_context)}
        ]
        
        # Add chat history
        messages.extend(chat_history)
        
        # Add current user message
        messages.append({"role": "user", "content": user_message})
        
        try:
            # Call GROQ API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=2048,
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            return f"Error communicating with AI: {str(e)}"
    
    def extract_code_from_response(self, response):
        """
        Extract Python code blocks from the response.
        
        Args:
            response: str, assistant's response
            
        Returns:
            list of str: Extracted code blocks
        """
        # Find all code blocks
        pattern = r'```python\n(.*?)```'
        matches = re.findall(pattern, response, re.DOTALL)
        return matches
    
    def execute_visualization_code(self, code, df):
        """
        Safely execute visualization code and return the figure.
        
        Args:
            code: str, Python code to execute
            df: pandas DataFrame
            
        Returns:
            tuple: (success: bool, result: plotly figure or error message)
        """
        try:
            # Remove import statements since modules are pre-imported
            # This handles cases where LLM includes imports despite instructions
            lines = code.split('\n')
            cleaned_lines = []
            for line in lines:
                stripped = line.strip()
                # Skip import statements
                if not (stripped.startswith('import ') or stripped.startswith('from ')):
                    cleaned_lines.append(line)
            code = '\n'.join(cleaned_lines)
            
            # Create a restricted globals dictionary
            safe_globals = {
                'pd': pd,
                'np': np,
                'px': px,
                'go': go,
                'df': df,
                # Mock show to prevent new tabs
                'show': lambda *args, **kwargs: None, 
                '__builtins__': {
                    'range': range,
                    'len': len,
                    'str': str,
                    'int': int,
                    'float': float,
                    'list': list,
                    'dict': dict,
                    'tuple': tuple,
                    'set': set,
                    'min': min,
                    'max': max,
                    'sum': sum,
                    'abs': abs,
                    'round': round,
                    'sorted': sorted,
                    'enumerate': enumerate,
                    'zip': zip,
                }
            }
            
            # Create a local dictionary to capture variables
            safe_locals = {}
            
            # Execute the code
            exec(code, safe_globals, safe_locals)
            
            # Look for the figure variable
            if 'fig' in safe_locals:
                return True, safe_locals['fig']
            else:
                return False, "Code executed but no 'fig' variable was created"
        
        except Exception as e:
            error_msg = f"Error executing code: {str(e)}\n{traceback.format_exc()}"
            return False, error_msg


def get_chat_assistant():
    """Factory function to create a chat assistant instance."""
    try:
        return DataChatAssistant()
    except Exception as e:
        return None, str(e)
