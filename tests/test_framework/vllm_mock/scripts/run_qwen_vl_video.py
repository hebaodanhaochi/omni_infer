import base64
import io
from PIL import Image # Still needed for dummy image fallback, though not for direct video
import requests # For downloading the sample video if not local
import os # For checking file existence

# 1. Configuration for the vLLM API Server
VLLM_API_URL = "http://127.0.0.1:8089/v1"
MODEL_NAME = "deepseek" # Must match the model name used to start the vLLM server

# 2. Function to encode content (video) from a URL or local path to Base64
def encode_content_to_base64(content_source: str, is_url: bool = True) -> str:
    """
    Encodes content (video) from a URL or a local file path to Base64.
    """
    if is_url:
        print(f"Loading video from URL: {content_source}")
        try:
            with requests.get(content_source, stream=True) as response:
                response.raise_for_status()
                # Read content in chunks to handle large files
                video_data = b''
                for chunk in response.iter_content(chunk_size=8192):
                    video_data += chunk
            print(f"Video successfully loaded from URL. Size: {len(video_data)} Bytes.")
            return base64.b64encode(video_data).decode("utf-8")
        except requests.exceptions.RequestException as e:
            print(f"Error loading video from URL '{content_source}': {e}")
            raise
    else:
        print(f"Loading video from local path: {content_source}")
        try:
            with open(content_source, "rb") as video_file:
                video_data = video_file.read()
            print(f"Video successfully loaded from local path. Size: {len(video_data)} Bytes.")
            return base64.b64encode(video_data).decode("utf-8")
        except FileNotFoundError:
            print(f"Error: Video file not found at '{content_source}'.")
            raise
        except Exception as e:
            print(f"Error loading video from '{content_source}': {e}")
            raise

local_video_filename = "free-videos.mp4" # Filename where the video will be saved

# Load or download the video / prep a short one: ffmpeg -i free-videos.mp4 -t 00:00:02 output.mp4
video_base64_string = encode_content_to_base64(local_video_filename, is_url=False)

# Create content for the API request with Base64 encoded video
content_parts = [
    {
        "type": "text",
        "text": "Describe this video in detail. What is happening in it?"
    },
    {
        "type": "video_url", # Note that it's still 'video_url'
        "video_url": {
            "url": f"data:video/mp4;base64,{video_base64_string}" # Here is the Base64 encoding
        },
    },
]

# 3. Initialize the OpenAI client
from openai import OpenAI
client = OpenAI(
    api_key="EMPTY", # vLLM's OpenAI-compatible API usually doesn't require a key
    base_url=VLLM_API_URL,
)

# 4. Define the multi-modal prompt in OpenAI Chat Completion format
messages = [
    {
        "role": "user",
        "content": content_parts,
    }
]

print(f"Sending request to {VLLM_API_URL} with model '{MODEL_NAME}'...")
print(f"Using Base64 encoded video (size: {len(video_base64_string)} characters)...")
print("Waiting for response...")

# 5. Make the API request
try:
    chat_completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=500, # Limits response length for quicker testing
        temperature=0.0, # Controls randomness: 0.0 for deterministic
    )

    # 6. Print the model's response
    print("\n--- Model Response ---")
    print(chat_completion.choices[0].message.content)

except Exception as e:
    print(f"\nAn error occurred: {e}")
    print("Please ensure the vLLM server is running and accessible at the specified URL and port.")
    print("Also, check if the model name is correct and if the model supports video inputs.")
    print("Ensure the Base64 encoded video data is correct and does not exceed the model's maximum input size.")