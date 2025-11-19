Hugging Face Text Summarizer Bot

A simple Python CLI-based summarization tool built using Hugging Face Transformers.
This project summarizes long articles (up to ~10,000 words) using pre-trained models like BART and T5, with support for text chunking, adjustable summary length, progress indicators, and file output.

This project is part of an internship application assignment.

🚀 Features
Core Features

Loads pre-trained Hugging Face models (BART by default)

Summarizes documents up to 10,000 words

Automatically chunks long text using token-based splitting

Generates concise summaries (150–300 words)

Accepts:

--text "raw text"

--file input.txt

standard input (stdin)

Provides progress indicators (e.g., summarizing chunk 1/4)

Saves the final summary as a .txt file

Uses argparse to create a clean CLI interface

Basic error handling (missing files, empty text, invalid arguments)

Bonus Features

Adjustable summary length: short, medium, long

Optional language guess (--show-lang)

Easily switch models (e.g., T5) using --model argument

📦 Project Structure
huggingface-text-summarizer-bot/
│
├── summarizer_bot.py
├── requirements.txt
├── README.md
└── samples/
    ├── input1.txt
    ├── input2.txt
    ├── input3.txt
    ├── input4.txt
    ├── input5.txt
    ├── summary1.txt
    ├── summary2.txt
    ├── summary3.txt
    ├── summary4.txt
    └── summary5.txt

⚙️ Setup Instructions
1. Clone the repository
git clone <your-github-repo-url>
cd huggingface-text-summarizer-bot

2. Create virtual environment
python -m venv venv


Activate it:

Windows

venv\Scripts\activate


Linux/Mac

source venv/bin/activate

3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

🧠 Usage
Summarize a text file
python summarizer_bot.py --file samples/input1.txt --length medium --output samples/summary1.txt

Summarize raw text
python summarizer_bot.py --text "Your long text goes here..." --length short

Read input from stdin
python summarizer_bot.py --length long < input.txt

Use a different model (optional)
python summarizer_bot.py --file samples/input2.txt --model t5-small

Show basic language guess
python summarizer_bot.py --file samples/input3.txt --show-lang

📚 Example Summaries

5 different document types were summarized as part of the assignment:

Input File	Summary File
input1.txt	summary1.txt
input2.txt	summary2.txt
input3.txt	summary3.txt
input4.txt	summary4.txt
input5.txt	summary5.txt

All summaries are available inside the samples folder.

🧩 Technical Details
Model Integration

Uses Hugging Face pipeline("summarization")

Default model: facebook/bart-large-cnn

Tokenizer: Hugging Face AutoTokenizer

Text Chunking

Converts text into tokens

Splits into ~900-token chunks with 100-token overlap

Summarizes each chunk independently

Performs a final summary over chunk summaries for coherence

Performance

Efficient for large documents

Only one chunk is in memory at a time

The model is downloaded once and cached

Error Handling

Missing file

No input text

Model load errors

Chunk summarization failures

