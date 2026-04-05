import streamlit as st
import random
import re
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.tag import pos_tag
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForQuestionAnswering, pipeline

# ==========================================
# 1. Page Configuration
# ==========================================
st.set_page_config(page_title="AI Quiz Generator", page_icon="🎓", layout="wide")

# ==========================================
# 2. Resource Initialization & Caching
# ==========================================
@st.cache_resource(show_spinner=False)
def download_nltk_components():
    """Securely downloads required NLTK data exactly once."""
    try:
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('averaged_perceptron_tagger', quiet=True)
        nltk.download('averaged_perceptron_tagger_eng', quiet=True)
    except Exception:
        pass # Handle gracefully in locked/offline environments

download_nltk_components()

@st.cache_resource(show_spinner=False)
def load_models():
    """
    Loads Hugging Face models using Streamlit cache to run only once.
    Returns:
        tokenizer_qg: Tokenizer for Question Generation module.
        model_qg: T5 Model for Question Generation module.
        qa_pipe: Pipeline for Answer Extraction module.
    """
    # QG Model: mrm8488/t5-base-finetuned-question-generation-ap
    qg_name = "mrm8488/t5-base-finetuned-question-generation-ap"
    tokenizer_qg = AutoTokenizer.from_pretrained(qg_name)
    model_qg = AutoModelForSeq2SeqLM.from_pretrained(qg_name)
    
    # QA Model: distilbert-base-cased-distilled-squad
    qa_name = "distilbert-base-cased-distilled-squad"
    tokenizer_qa = AutoTokenizer.from_pretrained(qa_name)
    model_qa = AutoModelForQuestionAnswering.from_pretrained(qa_name)
    
    return tokenizer_qg, model_qg, tokenizer_qa, model_qa

# ==========================================
# 3. Core Logic & Helper Functions
# ==========================================
def get_nouns(text):
    """
    Extracts nouns from text. These nouns are used as target answers for QG 
    and as randomly sampled distractors for MCQs.
    """
    try:
        words = word_tokenize(text)
        tagged_words = pos_tag(words)
        # Keep NOUNs (NN, NNP, NNS, NNPS) that are at least 3 characters long
        nouns = [word for word, tag in tagged_words if tag.startswith('NN') and len(word) > 2]
        return list(set(nouns))
    except Exception:
        # Fallback if NLTK fails: pick long words
        words = text.split()
        return list(set([w.strip(',.!?') for w in words if len(w) > 4]))

def generate_quiz(text, num_questions):
    """
    Generates multiple-choice questions from the provided text using AI Models.
    Steps:
      1. Splits text into sentences.
      2. Extracts a Noun as a 'Target Answer'.
      3. Feeds Target + Sentence into T5 QG to generate a Question.
      4. Feeds Question + Sentence into DistilBERT QA to find the final verifiable Extracted Answer.
      5. Creates distractors from the rest of the text.
    """
    tokenizer_qg, model_qg, tokenizer_qa, model_qa = load_models()
    
    try:
        sentences = sent_tokenize(text)
    except Exception:
        sentences = text.split('.')
        
    # Clean sentences
    sentences = [s.strip() for s in sentences if len(s.strip().split()) >= 5]
    if not sentences:
        return []
        
    all_nouns = get_nouns(text)
    quiz_data = []
    
    # Shuffle to ensure varied contexts
    random.shuffle(sentences)
    
    # Use a loading spinner while generating
    used_questions = set()
    attempts = 0
    max_attempts = num_questions * 4
    
    with st.spinner(f"AI is analyzing text and generating {num_questions} questions... Please wait."):
        while len(quiz_data) < num_questions and attempts < max_attempts:
            attempts += 1
            sentence = random.choice(sentences)
                
            sentence_nouns = get_nouns(sentence)
            if not sentence_nouns:
                continue
                
            # Pick a target noun as the "Answer" input for T5
            target_answer = random.choice(sentence_nouns)
            
            # Formatting specified by the mrm8488/t5 QG model:
            # "answer: <answer> context: <context> </s>"
            input_text = f"answer: {target_answer} context: {sentence} </s>"
            input_ids = tokenizer_qg.encode(input_text, return_tensors="pt")
            
            try:
                # 1. Generate the question using T5
                outputs = model_qg.generate(input_ids, max_length=64, num_beams=4, early_stopping=True)
                question = tokenizer_qg.decode(outputs[0], skip_special_tokens=True)
                
                # Clean up prefixed 'question:' tag
                if question.lower().startswith("question:"):
                    question = question[9:].strip()
                
                # Quality check rule: skip generic junk outputs or duplicates
                if not question or len(question.split()) < 3 or question in used_questions:
                     continue
                     
                # 2. Extract answer using Extractive QA
                # Find the *best exact* answer to this generated question directly using the QA model.
                qa_inputs = tokenizer_qa(question, sentence, return_tensors="pt")
                with torch.no_grad():
                    qa_outputs = model_qa(**qa_inputs)
                
                answer_start_idx = qa_outputs.start_logits.argmax()
                answer_end_idx = qa_outputs.end_logits.argmax()
                
                target_tokens = qa_inputs.input_ids[0, answer_start_idx : answer_end_idx + 1]
                final_answer = tokenizer_qa.decode(target_tokens, skip_special_tokens=True).strip()
                
                # Filter out bad outputs or excessively long answers
                if not final_answer or len(final_answer.split()) > 5:
                    continue
                    
                # 3. Create Options (1 Correct + 3 Distractors)
                # Ensure distractors do not overlap with the correct answer
                distractors = [
                    n for n in all_nouns 
                    if n.lower() not in final_answer.lower() and final_answer.lower() not in n.lower()
                ]
                distractors = list(set(distractors))
                
                if len(distractors) >= 3:
                    wrong_options = random.sample(distractors, 3)
                else:
                    # Fallback options if text is too small to yield enough distinct nouns
                    fallbacks = ["Not stated", "Undetermined", "None of the above", "All of the above", "Irrelevant context"]
                    wrong_options = random.sample(fallbacks, 3)
                    
                options = wrong_options + [final_answer]
                random.shuffle(options)
                
                quiz_data.append({
                    "question": question,
                    "options": options,
                    "answer": final_answer,
                    "context": sentence
                })
                used_questions.add(question)  # Mark question as used
            except Exception as e:
                # If generating fails for one loop, quietly skip to the next
                continue
                
    return quiz_data

# ==========================================
# 4. Streamlit UI Layout
# ==========================================

# Initialize Session State Variables
if 'input_text' not in st.session_state:
    st.session_state.input_text = ""
if 'quiz_data' not in st.session_state:
    st.session_state.quiz_data = []
if 'score_submitted' not in st.session_state:
    st.session_state.score_submitted = False

# Sidebar Configuration
with st.sidebar:
    st.header("📝 Instructions")
    st.markdown("""
    1. Paste a paragraph of text OR upload a `.txt` file below.
    2. Ensure the text has at least 20 words for good accuracy.
    3. Select how many questions you want (1-5).
    4. Click **Generate Quiz** and wait for the AI to process.
    5. Read the questions, select answers, and click **Check Answers**.
    """)
    st.divider()
    
    st.subheader("💡 Sample Text")
    sample_text = ("Artificial intelligence (AI) is intelligence demonstrated by machines, "
                  "as opposed to intelligence of humans and other animals. Example tasks "
                  "in which this is done include speech recognition, computer vision, "
                  "translation between (natural) languages, as well as other mappings of inputs.")
    st.info(sample_text)
    
    if st.button("Use Sample Text"):
        st.session_state.input_text = sample_text
        st.session_state.quiz_data = []
        st.session_state.score_submitted = False
        st.rerun()

# Main Header
st.title("🧠 AI-Powered Quiz Generator")
st.markdown("Generate multiple-choice questions automatically from your own text!")

# Input Method Selection
input_method = st.radio("Choose Input Method:", ("Paste Text", "Upload .txt File"), horizontal=True)

input_content = ""
if input_method == "Paste Text":
    input_content = st.text_area("Enter your text below:", value=st.session_state.input_text, height=200)
else:
    uploaded_file = st.file_uploader("Upload a text file", type=["txt"])
    if uploaded_file is not None:
        try:
            input_content = uploaded_file.read().decode("utf-8")
            st.text_area("File Content:", value=input_content, height=150, disabled=True)
        except Exception:
            st.error("Error reading file! Please ensure it is a valid .txt file.")

# Evaluate Word Count
word_count = len(input_content.split())
st.caption(f"Current Word Count: **{word_count}** words")

# Control Center
col1, col2 = st.columns([1, 2])
with col1:
    num_q = st.slider("Number of Questions", min_value=1, max_value=5, value=3)

# Action: Generate Quiz
if st.button("🚀 Generate Quiz", type="primary"):
    if word_count < 20:
        st.error("Text is too short! Please provide at least 20 words to generate a meaningful AI quiz.")
    else:
        # Load models (shows spinner sequentially)
        with st.spinner("Waking up AI Models... (might take a moment on first load)"):
            load_models()
        
        # Reset submission state & generate
        st.session_state.score_submitted = False
        st.session_state.quiz_data = generate_quiz(input_content, num_q)
        
        if not st.session_state.quiz_data:
            st.error("Could not generate questions. The text might be too short or too complex. Try a different text.")
        else:
            st.success(f"Quiz Generated Successfully with {len(st.session_state.quiz_data)} questions!")

# ==========================================
# 5. Displaying the Quiz
# ==========================================
if st.session_state.quiz_data:
    st.divider()
    st.header("📝 Your Quiz")
    
    with st.form("quiz_form"):
        user_responses = {}
        for idx, q_data in enumerate(st.session_state.quiz_data):
            st.markdown(f"### Q{idx+1}: {q_data['question']}")
            
            # Present Radio Buttons for Selection
            response = st.radio(
                "Select your answer:", 
                q_data['options'], 
                key=f"q_{idx}",
                index=None # Starts with no selection
            )
            user_responses[idx] = response
            st.write("") # Add spacing between questions
            
        # Submission Button inside Form
        submitted = st.form_submit_button("✅ Check Answers")
        
        if submitted:
            # Valuation
            if None in user_responses.values():
                st.warning("Please answer all questions before submitting your quiz!")
            else:
                st.session_state.score_submitted = True
                st.session_state.user_responses = user_responses

# ==========================================
# 6. Results and Feedback
# ==========================================
if st.session_state.quiz_data and st.session_state.score_submitted:
    st.divider()
    st.header("📊 Result Analysis")
    
    score = 0
    total = len(st.session_state.quiz_data)
    
    for idx, q_data in enumerate(st.session_state.quiz_data):
        st.markdown(f"**Q{idx+1}: {q_data['question']}**")
        
        user_ans = st.session_state.user_responses[idx]
        correct_ans = q_data['answer']
        
        # Grading Check
        if user_ans == correct_ans:
            st.success(f"Your answer: **{user_ans}** is Correct! ✅")
            score += 1
        else:
            st.error(f"Your answer: **{user_ans}** is Incorrect. ❌")
            st.info(f"Correct answer: **{correct_ans}**")
            
        # Source Context Expander
        with st.expander("📖 View Source Context for this Question"):
            # Attempt to highlight the correct answer in the text
            ctx = q_data['context']
            try:
                # Case-insensitive replacement for highlighting
                pattern = re.compile(re.escape(correct_ans), re.IGNORECASE)
                highlighted_ctx = pattern.sub(f"**{correct_ans}**", ctx)
                st.markdown(f"> *{highlighted_ctx}*")
            except Exception:
                st.markdown(f"> *{ctx}*")
            
        st.write("---")
        
    # Final Score Calculation
    percentage = (score / total) * 100
    
    st.subheader(f"Final Score: {score} / {total} ({percentage:.0f}%)")
    
    # Encouraging Feedback & Animations
    if percentage == 100:
        st.success("🎉 Incredible! A perfect score! Excellent reading comprehension!")
        st.balloons()  # Fun animation triggered
    elif percentage >= 70:
        st.info("👍 Great job! You have a solid grasp of the text.")
    elif percentage >= 40:
        st.warning("🤔 Good effort. Review the text and try again to improve!")
    else:
        st.error("📚 Keep practicing! You'll get more accurate next time.")
