import base64
import io
from PIL import Image
from openai import OpenAI

# 1. Configuration for the vLLM API server
VLLM_API_URL = "http://127.0.0.1:8089/v1"
MODEL_NAME = "deepseek" # Must match the model name used to start the vLLM server

# 2. Function to prepare an image (create a dummy one or load a real one)
def create_dummy_image(width=50, height=30, color=(100, 150, 200)):
    """Creates a simple colored rectangle image and returns its base64 encoding."""
    img = Image.new('RGB', (width, height), color=color)
    buffered = io.BytesIO()
    img.save(buffered, format="PNG") # PNG is a good choice for lossless base64 encoding
    return base64.b64encode(buffered.getvalue()).decode("utf-8")

def load_image_and_encode(image_path):
    """Loads an image from a file path, encodes it to base64, and returns the string."""
    try:
        with Image.open(image_path) as img:
            buffered = io.BytesIO()
            img.save(buffered, format="PNG")
            return base64.b64encode(buffered.getvalue()).decode("utf-8")
    except FileNotFoundError:
        print(f"Error: Image file not found at '{image_path}'. Creating a dummy image instead.")
        return create_dummy_image()
    except Exception as e:
        print(f"Error loading image from '{image_path}': {e}. Creating a dummy image instead.")
        return create_dummy_image()

# --- Choose your image input method ---
# Option A: Create a dummy image (for quick testing without a file)
# image_base64 = create_dummy_image()
# image_mime_type = "image/png" # Match the format used in create_dummy_image

# Option B: Load a real image from a file (uncomment and provide your image path)
image_path = "demo2.jpeg" # e.g., "my_picture.jpeg"
image_base64 = load_image_and_encode(image_path)
image_mime_type = "image/jpeg" # Adjust based on your image file type (png, jpeg, etc.)
# --------------------------------------

# Construct the data URI for the image
image_url = f"data:{image_mime_type};base64,{image_base64}"

# print(image_url)

# 3. Initialize the OpenAI client
client = OpenAI(
    api_key="EMPTY", # vLLM's OpenAI-compatible API usually doesn't require a key
    base_url=VLLM_API_URL,
)

# 4. Define the multi-modal prompt using the OpenAI chat completion format
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_url}}, # Image part of the prompt [13]
            {"type": "text", "text": "Describe this image in detail and tell me what color it is."}, # Text part of the prompt
        ],
    }
]

print(f"Sending request to {VLLM_API_URL} with model '{MODEL_NAME}'...")
print("Waiting for response...")

# 5. Make the API request
try:
    chat_completion = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        max_tokens=500, # Limit the response length for quicker testing
        temperature=0.0, # Controls randomness: 0.0 for deterministic, 1.0 for creative
    )

    # 6. Print the model's response
    print("\n--- Model Response ---")
    print(chat_completion.choices[0].message.content)

except Exception as e:
    print(f"\nAn error occurred: {e}")
    print("Please ensure the vLLM server is running and accessible at the specified URL and port.")
    print("Also, check if the model name and image format are correct.")