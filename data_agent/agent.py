import io
import os
import pandas as pd
from dotenv import load_dotenv
from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

load_dotenv()

# Tool 1: Analyze CSV Structure 
def analyze_csv_structure(csv_content: str) -> str:
    """Step 1: Analyzes basic structure (columns, types, nulls).
    Args:
        csv_content: The raw CSV content as a string.
    """
    try:
        df = pd.read_csv(io.StringIO(csv_content))
        summary = {
            "columns": df.columns.tolist(),
            "null_counts": df.isnull().sum().to_dict(),
            "types": df.dtypes.astype(str).to_dict(),
            "total_rows": len(df)
        }
        return (
            f"--- BASIC STRUCTURE ---\n"
            f"Total Rows   : {summary['total_rows']}\n"
            f"Columns      : {summary['columns']}\n"
            f"Data Types   : {summary['types']}\n"
            f"Null Counts  : {summary['null_counts']}"
        )
    except Exception as e:
        return f"Error in structure analysis: {e}"


# Tool 2: Perform EDA 
def perform_eda(csv_content: str) -> str:
    """Step 2: Performs statistical Exploratory Data Analysis.
    Args:
        csv_content: The raw CSV content as a string.
    """
    try:
        df = pd.read_csv(io.StringIO(csv_content))
        stats = df.describe().to_string()
        numeric_df = df.select_dtypes(include=["number"])
        corr = (
            numeric_df.corr().to_string()
            if not numeric_df.empty
            else "No numeric columns found for correlation."
        )
        return (
            f"--- STATISTICAL EDA ---\n\n"
            f"Summary Statistics:\n{stats}\n\n"
            f"Correlation Matrix:\n{corr}"
        )
    except Exception as e:
        return f"Error in EDA: {e}"


# Agent Definition 
root_agent = LlmAgent(
    name="DataWizard",
    model="gemini-2.5-flash",
    instruction="""
    You are a professional Data Analyst. When a user provides CSV data or uploads a file:

    1. Extract the full CSV content as a plain text string.
    2. ALWAYS call 'analyze_csv_structure' first, passing the CSV string.
    3. IMMEDIATELY follow up by calling 'perform_eda' with the same CSV string.
    4. Combine BOTH tool outputs into a single, clean, well-formatted report.

    In your final report:
    - Mention total rows and columns
    - List all column names and their data types
    - Highlight any columns with null/missing values
    - Summarize key statistics (min, max, mean, std) for numeric columns
    - Point out any strong correlations between columns
    - Mention any interesting trends or anomalies you notice
    """,
    tools=[analyze_csv_structure, perform_eda],
    generate_content_config=types.GenerateContentConfig(
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(
                initial_delay=2,
                attempts=3
            )
        )
    )
)


# Session & Runner Setup 
APP_NAME   = "data_wizard_app"
USER_ID    = "user_1"
SESSION_ID = "session_1"

session_service = InMemorySessionService()
session_service.create_session(
    app_name=APP_NAME,
    user_id=USER_ID,
    session_id=SESSION_ID
)

runner = Runner(
    agent=root_agent,
    app_name=APP_NAME,
    session_service=session_service
)


# Helper: Run Agent 
def run_agent(user_input: str):
    """Sends a message to the agent and prints the final response."""
    print(f"\n{'='*60}")
    print(f"  USER: {user_input[:80]}{'...' if len(user_input) > 80 else ''}")
    print(f"{'='*60}\n")

    content = types.Content(
        role="user",
        parts=[types.Part(text=user_input)]
    )

    for event in runner.run(
        user_id=USER_ID,
        session_id=SESSION_ID,
        new_message=content
    ):
        if event.is_final_response():
            print("AGENT REPORT:\n")
            print(event.content.parts[0].text)
            print(f"\n{'='*60}\n")


# Main: Load CSV and Analyze 
if __name__ == "__main__":
    csv_file_path = "test_data.csv"  

    if not os.path.exists(csv_file_path):
        # Create a sample CSV if file doesn't exist (for testing)
        sample_csv = """name,age,salary,department,score
Alice,30,70000,Engineering,88.5
Bob,25,50000,Marketing,76.0
Charlie,35,90000,Engineering,92.3
Diana,28,,HR,81.0
Eve,40,120000,Engineering,95.1
Frank,22,45000,Marketing,
Grace,33,80000,HR,78.4
Henry,29,60000,Engineering,85.0
"""
        with open(csv_file_path, "w") as f:
            f.write(sample_csv)
        print(f"Sample file '{csv_file_path}' created for testing.\n")

    # Read the CSV file content
    with open(csv_file_path, "r") as f:
        csv_content = f.read()

    # Send to agent
    run_agent(f"Please analyze this CSV data and give me a full report:\n\n{csv_content}")