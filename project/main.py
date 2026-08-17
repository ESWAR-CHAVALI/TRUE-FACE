import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
import torch

# =================== Audio Processing Section ===================

# Initialize Whisper model for transcription
whisper_model = whisper.load_model("base")

# Initialize Pyannote pipeline for diarization
diari_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization@2.1",
    use_auth_token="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"
)

# Initialize Google's Gemma model for text correction
text_correction_pipe = pipeline("text-generation", model="google/gemma-2-2b-it")

def convert_to_wav(mp3_path):
    """Converts an MP3 file to WAV format."""
    print("Converting MP3 to WAV...")
    audio = AudioSegment.from_mp3(mp3_path)
    wav_path = mp3_path.replace(".mp3", ".wav")
    audio.export(wav_path, format="wav")
    return wav_path

def transcribe_audio(audio_path):
    """Transcribes audio using Whisper."""
    print("Transcribing audio...")
    result = whisper_model.transcribe(audio_path)
    return result['segments']

def diarize_audio(audio_path):
    """Performs speaker diarization using pyannote.audio."""
    print("Performing diarization...")
    diarization_result = diari_pipeline(audio_path)
    
    segments = []
    for turn, _, speaker in diarization_result.itertracks(yield_label=True):
        segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })
    return segments

def match_transcription_with_diarization(transcription, diarization_segments):
    """Matches transcribed text with speaker diarization timestamps."""
    final_text = []
    for segment in transcription:
        start_time = segment['start']
        end_time = segment['end']
        text = segment['text']
        
        speaker = "Unknown"
        for diarized in diarization_segments:
            if diarized['start'] <= start_time <= diarized['end']:
                speaker = diarized['speaker']
                break
        
        final_text.append(f"Speaker {speaker}: {text}")
    
    return final_text

def correct_text(text_lines):
    """Uses Google's Gemma model to correct text errors."""
    corrected_text = text_correction_pipe(text_lines, max_length=100, do_sample=False)
    return corrected_text

def save_to_txt(output_text, filename="output.txt"):
    """Saves the final formatted and corrected text to a .txt file."""
    corrected_text = correct_text(output_text)
    with open(filename, "w", encoding="utf-8") as f:
        for line in corrected_text:
            f.write(str(line) + "\n")  # Convert to string explicitly
    print(f"Transcription saved to {filename}")

# =================== AI Text Processing Section ===================

# Model details
model_name = "KingNish/Qwen2.5-0.5b-Test-ft"

# Load model and tokenizer
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

def process_text_with_ai(input_file="output.txt", output_file="finalout.txt"):
    """Processes text using AI model and saves the output."""
    
    # Read input from output.txt
    with open(input_file, "r", encoding="utf-8") as file:
        text = file.read()

    # Append instruction
    prompt = text + "\nPlease re-arrange the conversation."

    # Format input for the model
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]
    formatted_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([formatted_text], return_tensors="pt").to(model.device)

    # Generate output
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
    )

    # Extract only the new generated text
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    # Save response to finalout.txt
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(response)

    print(f"Processed text saved to {output_file}")

    return response

def find_scam(conversation):
    from transformers import pipeline

    # Load the scam classification model
    pipe = pipeline("text-classification", model="openai-community/roberta-large-openai-detector")

    # Get classification result
    result = pipe(conversation)

    # Extract label and score
    label = result[0]['label']  # Predicted class
    score = result[0]['score']  # Confidence score

    # Print the result
    print(f"Prediction: {label} (Confidence: {score:.2f})")

    # If label suggests a scam, return "Yes", otherwise return "No"
    is_scam = "Yes" if "scam" in label.lower() else "No"
    print(f"Is this a scam? {is_scam}")

    return is_scam


# =================== Main Execution ===================

def audio_check_scam():
# Path to the input MP3 file
    mp3_path = "file.mp3"  # Replace with your MP3 file path
    
    # Convert MP3 to WAV
    wav_path = convert_to_wav(mp3_path)

    # Perform transcription
    transcription = transcribe_audio(wav_path)
    print(str(transcription))
    
    # Perform diarization
    diarization_segments = diarize_audio(wav_path)
    print(str(diarization_segments))
    
    # Match transcription with diarization
    formatted_text = match_transcription_with_diarization(transcription, diarization_segments)
    
    # Save to text file
    save_to_txt(formatted_text)

    # Process the output text with AI model
    final_con = process_text_with_ai()

    is_scam = find_scam(final_con)

def deepfake_scam():
    a=1

