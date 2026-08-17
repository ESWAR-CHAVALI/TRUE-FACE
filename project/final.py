import whisper
from pyannote.audio import Pipeline
from pydub import AudioSegment
import torch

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

def save_to_txt(output_text, filename="output.txt"):
    """Saves the final formatted text to a .txt file."""
    with open(filename, "w", encoding="utf-8") as f:
        for line in output_text:
            f.write(line + "\n")
    print(f"Transcription saved to {filename}")

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

def regenerate(text):
    model_name = "KingNish/Qwen2.5-0.5b-Test-ft"

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype="auto",
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)


    # Append the instruction
    prompt = "Rearrange the following conversation into a logical and meaningful order while maintaining natural dialogue flow. Ensure that responses follow the appropriate questions or remarks, making the conversation coherent and easy to understand. and make sure do not add anything else only use the text in the conversation Here is the conversation:\n"+text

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
    with open("finalout.txt", "w", encoding="utf-8") as file:
        file.write(response)

    print("Processed text saved to finalout.txt")


def main():
    # Path to the input MP3 file
    mp3_path = "Catching Up With Friends Audio 2.mp3"  # Replace with your MP3 file path
    
    # Convert MP3 to WAV
    wav_path = convert_to_wav(mp3_path)

    # Perform transcription
    transcription = transcribe_audio(wav_path)
    print(str(transcription))
    
    # Perform diarization
    diarization_segments = diarize_audio(wav_path)
    print(str(diarization_segments))

    print(diarization_segments)
    
    # Match transcription with diarization
    formatted_text = match_transcription_with_diarization(transcription, diarization_segments)
    final_text = ""
    for i in formatted_text:
        final_text = final_text +"\n"+i

    print(final_text)

    regenerate(final_text)
    
    # Save to text file
    save_to_txt(formatted_text)

if __name__ == "__main__":
    main()
