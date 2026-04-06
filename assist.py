# assistant.py (Version with Interruption Handling)
import json
import speech_recognition as sr
from groq import Groq
from gtts import gTTS
import pygame
import os
import time
import threading
import config
import keyboard
import faiss
import numpy as np
import pickle
from sentence_transformers import SentenceTransformer


try:
    rag_index = faiss.read_index("pdf_index.faiss")
    with open("pdf_chunks.pkl", 'rb') as f:
        rag_chunks = pickle.load(f)
    rag_model = SentenceTransformer('all-MiniLM-L6-v2')
    RAG_SYSTEM_READY = True
    print("RAG system for PDF Q&A is ready.")
except FileNotFoundError:
    RAG_SYSTEM_READY = False
    print("WARNING: RAG index files not found. PDF Q&A will be disabled.")
    print("Please run create_index.py to enable this feature.")


# --- Configuration ---
ACTIVATION_PHRASE = "maxi"
MODEL_NAME = "llama-3.1-8b-instant" # Using the new model you requested

# --- Initialize APIs and Libraries ---
try:
    groq_client = Groq(api_key=config.GROQ_API_KEY)
except Exception as e:
    print(f"Error initializing Groq client: {e}")
    exit()

pygame.mixer.init()
recognizer = sr.Recognizer()


# --- Core Functions ---

def handle_rule_query(question):
    """
    Answers questions based on the indexed PDF document using RAG.
    """
    if not RAG_SYSTEM_READY:
        speak_with_interruption("My document analysis system is not configured. I cannot answer questions about the rules.")
        return True

    print("-> Handling rule query...")
    # 1. Create embedding for the user's question
    question_embedding = rag_model.encode([question]).astype('float32')

    # 2. Search the index for the most relevant chunks (k=3 means get top 3)
    k = 3
    distances, indices = rag_index.search(question_embedding, k)

    # 3. Retrieve the actual text chunks
    relevant_chunks = [rag_chunks[i] for i in indices[0]]
    context = "\n---\n".join(relevant_chunks)

    # 4. Create a specific prompt for the LLM
    prompt = f"""
    Based ONLY on the following context from the 'Bharatiya Vayuyan Adhiniyam 2024', answer the user's question.
    Do not use any outside knowledge. If the answer is not in the context, say 'The answer is not found in the provided document.'.

    CONTEXT:
    {context}

    QUESTION:
    {question}
    """
    
    # Use the existing function to get the AI response
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {"role": "user", "content": prompt}
            ],
            model=MODEL_NAME,
        )
        response = chat_completion.choices[0].message.content
        print(f"Assistant (Rule): {response}")
        speak_with_interruption(response)

    except Exception as e:
        print(f"Error getting rule-based AI response: {e}")
        speak_with_interruption("I had a problem while consulting the document.")

    return True # Query handled

def analyze_atc_file(filepath):
    """
    Transcribes an audio file and sends it to the LLM for analysis.
    """
    print(f"-> Analyzing ATC file: {filepath}")
    
    # 1. Transcribe the audio file
    r = sr.Recognizer()
    try:
        with sr.AudioFile(filepath) as source:
            audio_data = r.record(source)
            transcript = r.recognize_google(audio_data)
            print("--- Transcription ---")
            print(transcript)
            print("---------------------")

    except FileNotFoundError:
        speak_with_interruption(f"Sorry, I could not find the file at {filepath}.")
        return True
    except Exception as e:
        print(f"Error during transcription: {e}")
        speak_with_interruption("I had trouble reading the ATC file.")
        return True

    # 2. Send transcript to LLM for analysis
    prompt = f"""
    You are an aviation assistant. Analyze the following Air Traffic Control (ATC) transcript.
    Provide a concise report with the following sections:
    1.  **Summary**: A brief overview of the communication.
    2.  **Callsigns Involved**: List all aircraft and ATC callsigns mentioned.
    3.  **Key Instructions**: List all heading, altitude, speed, and frequency instructions.
    4.  **Readback Confirmation**: Note any potential missed or incorrect readbacks.

    TRANSCRIPT:
    "{transcript}"
    """
    
    report = get_ai_response(prompt) # Re-use your existing function
    print("\n--- ATC Analysis Report ---")
    print(report)
    print("--------------------------")
    speak_with_interruption("Here is the analysis of the ATC communication.")
    speak_with_interruption(report)
    
    return True # Query handled


def get_ai_response(question):
    """Sends a question to the Groq API and gets a response."""
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {"role": "system", "content": "You are a helpful AI assistant. Keep your answers concise."},
                {"role": "user", "content": question,}
            ],
            model=MODEL_NAME,
        )
        return chat_completion.choices[0].message.content
    except Exception as e:
        print(f"Error getting AI response: {e}")
        return "Sorry, I'm having trouble connecting to my brain right now."

def listen_for_command():
    """Listens for the activation phrase."""
    with sr.Microphone() as source:
        print(f"\nListening for '{ACTIVATION_PHRASE}'...")
        recognizer.adjust_for_ambient_noise(source, duration=1)
        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=15)
            command = recognizer.recognize_google(audio).lower()
            print(f"You said: {command}")
            return command
        except (sr.WaitTimeoutError, sr.UnknownValueError):
            return ""
        except Exception as e:
            print(f"Error during listening: {e}")
            return ""

def speak_with_interruption(text_to_speak):
    """
    Speaks the text while simultaneously listening for a keyboard interruption.
    Returns True if interrupted, False otherwise.
    """
    interruption_event = threading.Event()

    # --- This function for playing audio has NOT changed ---
    def play_audio():
        try:
            tts = gTTS(text=text_to_speak, lang='en')
            filename = "response_interrupt.mp3"
            tts.save(filename)

            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy() and not interruption_event.is_set():
                time.sleep(0.1)

            if interruption_event.is_set():
                pygame.mixer.music.stop()
                print("--- Playback Interrupted by Keyboard ---")

            pygame.mixer.music.unload()
            os.remove(filename)

        except Exception as e:
            print(f"Error in play_audio thread: {e}")
    """
    Speaks the text while simultaneously listening for an interruption.
    Returns True if interrupted, False otherwise.
    """
    # Use a threading.Event to signal an interruption
    interruption_event = threading.Event()

    # 1. Function to play audio in a separate thread
    def play_audio():
        try:
            tts = gTTS(text=text_to_speak, lang='en')
            filename = "response_interrupt.mp3"
            tts.save(filename)
            
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()

            # Check for interruption while music is playing
            while pygame.mixer.music.get_busy() and not interruption_event.is_set():
                time.sleep(0.1)
            
            # If interrupted, stop the music
            if interruption_event.is_set():
                pygame.mixer.music.stop()
                print("--- Playback Interrupted ---")

            # Clean up the file
            pygame.mixer.music.unload()
            os.remove(filename)

        except Exception as e:
            print(f"Error in play_audio thread: {e}")

    # 2. Function to listen for interruption in a separate thread
    def listen_for_interruption():
        """Waits for the 'esc' key to be pressed."""
        try:
            # This is a blocking call that will wait here until 'esc' is pressed
            keyboard.wait('esc') 
            # Once the key is pressed, it continues and sets the event
            print("\n--- Interruption Key Pressed ---")
            interruption_event.set()
        except Exception as e:
            print(f"Error in keyboard listener thread: {e}")

    # Create and start the threads (this part is the same)
    play_thread = threading.Thread(target=play_audio)
    listen_thread = threading.Thread(target=listen_for_interruption)

    play_thread.start()
    listen_thread.start()

    play_thread.join()

    return interruption_event.is_set()


def handle_checklist_query(query):
    """
    Handles queries related to flight checklists.
    """
    try:
        with open('checklists.json', 'r') as f:
            checklists = json.load(f)

        # Find which checklist is being requested
        requested_checklist = None
        for key in checklists.keys():
            if key in query:
                requested_checklist = key
                break
        
        if requested_checklist:
            checklist_data = checklists[requested_checklist]
            response_text = f"Starting the {checklist_data['title']}. "
            items_text = ". ".join(checklist_data['items'])
            full_response = response_text + items_text
            print(f"Assistant (Checklist): {full_response}")
            speak_with_interruption(full_response)
            return True # Indicate that the query was handled
        else:
            return False # No checklist found in query

    except FileNotFoundError:
        print("Error: checklists.json not found.")
        speak_with_interruption("I'm sorry, I can't find my checklist file.")
        return True # Handled the error case
    except Exception as e:
        print(f"Error handling checklist: {e}")
        return False


# --- Main Loop ---

# --- Main Loop (Modified) ---

def main():
    """The main loop that runs the assistant."""
    print("Assistant is online. Press the 'Esc' key at any time to interrupt.")
    
    # A default path for ATC analysis, you can change this
    LATEST_ATC_FILE = "atc_audio.wav" 

    while True:
        command = listen_for_command()
        if command.startswith(ACTIVATION_PHRASE):
            question = command.replace(ACTIVATION_PHRASE, "").strip()
            if not question:
                continue

            # --- INTENT ROUTING ---
            was_handled = False

            # 1. Check for checklist queries
            if "checklist" in question.lower():
                was_handled = handle_checklist_query(question.lower())

            # 2. Check for ATC analysis queries
            elif "analyze atc" in question.lower() or "analyse atc" in question.lower():
                was_handled = analyze_atc_file(LATEST_ATC_FILE)
            
            # 3. Check for rule/document queries (add more keywords as needed)
            elif "rule" in question.lower() or "act" in question.lower() or "adhiniyam" in question.lower():
                 was_handled = handle_rule_query(question)

            # 4. If not handled by a special function, use the general AI
            if not was_handled:
                print(f"-> Handling general query...")
                response = get_ai_response(question)
                print(f"Assistant: {response}")
                speak_with_interruption(response)


if __name__ == "__main__":
    main()