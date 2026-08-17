#%%
import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment
import os
from pydub import AudioSegment
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer

# Initialize Google's Gemma model for text correction
text_correction_pipe = pipeline("text-generation", model="google/gemma-2-2b-it")


# Initialize Whisper model for transcription
whisper_model = whisper.load_model("base")

# Initialize Pyannote pipeline for diarization
# Note: Replace 'your_huggingface_token' with your actual Hugging Face token.
diari_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization@2.1",
    use_auth_token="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"
)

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
    return result['text']

def diarize_audio(audio_path):
    """Performs speaker diarization using pyannote.audio."""
    print("Performing diarization...")
    diarization_result = diari_pipeline("file.wav")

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
        print(str(segment))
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

def transcribe_segments_audio(audio_file, segments, model):
    """
    Transcribes speaker segments from an audio file using Whisper.

    Parameters:
    - audio_file (str): Path to the audio file (.wav).
    - segments (list): List of dictionaries with 'start', 'end', and 'speaker' keys.
    - model_size (str): Whisper model size ('tiny', 'base', 'small', 'medium', 'large').

    Returns:
    - dict: Speaker-wise transcriptions.
    """
    # Load the full audio file
    audio = AudioSegment.from_wav(audio_file)

    # Store transcriptions
    speaker_transcriptions = []

    # Process each speaker segment
    for seg in segments:
        start_ms = int(seg["start"] * 1000)  # Convert to milliseconds
        end_ms = int(seg["end"] * 1000)

        # Extract segment
        segment_audio = audio[start_ms:end_ms]

        # Save temporary segment
        segment_file = "temp_segment.wav"
        segment_audio.export(segment_file, format="wav")

        # Transcribe using Whisper
        result = model.transcribe(segment_file)
        transcription = result["text"].strip()

        # Store transcription
        speaker_transcriptions.append(seg["speaker"]+" : "+transcription)
        # speaker_id = seg["speaker"]
        # if speaker_id not in speaker_transcriptions:
        #     speaker_transcriptions[speaker_id] = []
        
        # speaker_transcriptions[speaker_id].append(transcription)

        # Remove temporary file
        os.remove(segment_file)

    return speaker_transcriptions

def correct_text(text_lines):
    """Uses Google's Gemma model to correct text errors."""
    corrected_text = text_correction_pipe(text_lines, do_sample=False)
    return 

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

def main():
    # Path to the input MP3 file
    mp3_path = r"D:\Final Year Project\project\911_first6sec\call_17_0.wav"  # Replace with your MP3 file path
    # Convert MP3 to WAV
    wav_path = convert_to_wav(mp3_path)

    # Perform transcription
    transcription = transcribe_audio(wav_path)
    print("\nTranscription:")
    print(transcription)

    print(f"Type of diari_pipeline: {type(diari_pipeline)}")


    # Perform diarization
    diarization_segments = diarize_audio(wav_path)
    print("\nDiarization:")
    print(str(diarization_segments))
    for segment in diarization_segments:
        print(f"Speaker {segment['speaker']} spoke from {segment['start']:.2f}s to {segment['end']:.2f}s.")

    segments_transcription = transcribe_segments_audio("file.wav", diarization_segments, whisper_model)

    # formatted_text = match_transcription_with_diarization(transcription, diarization_segments)
    final_text = "\n".join(segments_transcription)

    print(final_text)
    prompt = "Please check any overlapping in this conversation and give me final conversation \n "
    correct_text = correct_text(prompt+final_text)

    scam_prompt = "Please check if this conversation could be a scam "
    is_scam = find_scam(scam_prompt+correct_text[0]["generated_text"])



if __name__ == "__main__":
    main()
