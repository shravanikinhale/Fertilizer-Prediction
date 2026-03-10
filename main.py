"""
Entry point helper for the Fertilizer Recommendation System project.

For the Streamlit web app, use:
    streamlit run app/app.py
"""

def main():
    """Print simple instructions for running the project."""
    message = (
        "Fertilizer Recommendation System\n"
        "--------------------------------\n"
        "1. Train the model (run once):\n"
        "       python model/train_model.py\n\n"
        "2. Start the Streamlit app:\n"
        "       streamlit run app/app.py\n"
    )
    print(message)


if __name__ == "__main__":
    main()