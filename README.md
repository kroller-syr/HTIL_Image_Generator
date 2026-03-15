# README

## Overview

This project is a simple **CLI-based human-in-the-loop image generation app** built for **Python 3.10+**
using the **OpenAI API** and **LangChain-compatible orchestration**.

The app:

1. Prompts the user for an initial image description
2. Generates an image from that prompt
3. Displays/opens the image for review
4. Asks the user for feedback
5. Regenerates the image using the prior prompt plus the latest feedback
6. Repeats until the user enters exactly:

```text
Image is perfect
```

Once finalized, the app saves the accepted image to the project root with a **unique filename**.

---

## How to Run

### Prerequisites

- Python **3.10+**
- An OpenAI API key in the environment:

```bash
export OPENAI_API_KEY=your_api_key_here
```

On Windows PowerShell:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

### Install dependencies

```bash
pip install openai langchain pillow
```

### Run the app

```bash
python main.py
```

---

## Example Usage

```text
Enter an image prompt:
> A cozy cabin in snowy mountains at sunset

Generating image...

Image generated and opened for review.

Enter feedback (or exactly "Image is perfect" to finish):
> Make the sky more pink and add smoke from the chimney

Regenerating image with feedback...

Image generated and opened for review.

Enter feedback (or exactly "Image is perfect" to finish):
> Image is perfect

Final image saved to:
./final_image_20260314_153210_a1b2c3.png
```

---

## Design Notes

- **App style:** local interactive CLI
- **Loop condition:** terminates only when user input matches exactly `"Image is perfect"`
- **Prompt refinement:** each iteration should incorporate:
  - the original prompt
  - the latest user feedback
- **API auth:** read only from `OPENAI_API_KEY`
- **Image saving:** save only the final accepted image to the project root using a unique filename such as timestamp + UUID
- **Modeling requirement:** use an OpenAI image generation model supported by the current SDK
- **LangChain usage:** use LangChain-compatible orchestration for prompt handling / app flow
- **Error handling:** fail clearly and safely for:
  - missing/invalid `OPENAI_API_KEY`
  - empty initial prompt
  - empty feedback
  - API/network failures
  - image save failures

---

## Testing

Verify the following behaviors:

### Functional
- App prompts for an initial image description
- Image is generated from the initial prompt
- Image is displayed/opened after each generation
- App requests feedback after each image
- Non-final feedback triggers another generation
- Exact input `"Image is perfect"` ends the loop
- Only the final accepted image is saved
- Saved file is written to the project root with a unique valid image filename

### Error handling
- Empty initial prompt is rejected with a clear message
- Empty feedback is rejected with a clear message
- Missing `OPENAI_API_KEY` exits gracefully
- Invalid API key returns a user-friendly auth error
- API/network failures are surfaced without crashing
- Image save failures are reported clearly

### Security
- API keys are never hardcoded
- API keys are never printed in logs or output
