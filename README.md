# Piggy AI Chatbot 

My first AI Engineering project: a conversational chatbot built using Python and the Groq API.

## Features

- Conversational AI powered by Groq.
- Streaming LLM responses.
- Conversation history management.
- Token counting using tiktoken.
- Input token limits.
- API token usage tracking.
- Estimated API cost monitoring.
- Conversation summarisation to manage context.

## Tech Stack

- Python
- Groq API
- OpenAI Python SDK
- tiktoken
- python-dotenv

## Setup

1. Clone this repository.
2. Create and activate a virtual environment.
3. Install dependencies:

   `pip install -r requirements.txt`

4. Create a `.env` file and add your API key:

   `GROQ_API_KEY=your_api_key_here`

5. Run the chatbot:

   `python chat_bot.py`

## Learning Outcomes

Through this project, I explored LLM integration, prompt engineering, tokenisation, streaming responses, conversation context management and API usage monitoring.

## Future Improvements

- Persistent conversation memory using SQLite.
- Command system for resetting and reporting conversations.
- Retrieval-Augmented Generation (RAG).
- LLM tool calling.
- Web interface and deployment.

**Project:** Piggy AI Chatbot – Version 1