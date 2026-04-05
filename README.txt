AI-Powered Quiz Generator
=========================

This is an AI-powered mini-project that takes a text paragraph or a `.txt` file as input and automatically generates a multiple-choice quiz using Hugging Face Transformer models.

## Features
- **Hugging Face Transformers**: Uses state-of-the-art NLP models.
  - Question Generation: `mrm8488/t5-base-finetuned-question-generation-ap`
  - Answer Extraction: `distilbert-base-cased-distilled-squad`
- **Streamlit Web Interface**: A clean and interactive user dashboard.
- **Smart Text Analysis**: Automatically creates relevant multiple-choice questions from any text (documents, articles, etc).
- **Interactive Quiz Flow**: Select answers dynamically and grade them on the spot.
- **Dynamic Feedback**: Immediate grading with final percentage scores, visual feedback, and celebratory balloons for perfect scores!
- **Context Expanders**: Review the exact sentence in the source text where the correct answer was extracted.
- **Error Handling**: Handles short texts, loading errors, and generation edge cases natively. 

## How to Run

1. Make sure you have Python 3.8+ installed on your system.
2. Install the required Python packages by running:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamlit web application:
   ```bash
   streamlit run app.py
   ```

## Usage Instructions

1. Launch the app and view the web interface in your browser.
2. Look at the sidebar for instructions or use the "Use Sample Text" button to quick-load a default paragraph.
3. Paste a block of text (must be >= 20 words) OR upload a text (.txt) file.
4. Use the slider to pick how many questions to generate (1 to 5).
5. Click **Generate Quiz**.
   *Note: On your first run, the app will download the AI models (~1 GB). This may take a minute or two. The models are cached seamlessly so subsequent runs are fast.*
6. After generation, answer the multiple-choice questions and click **Check Answers**.
7. Analyze your score and click the expanders to review the generated contexts.

## Project Structure
- `app.py`: The main Streamlit web application containing the UI logic and AI pipelines.
- `requirements.txt`: Contains exactly what modules you need installed.
- `README.txt`: Project documentation and guides (this file).

---
Created as a mini-project for Artificial Intelligence.
