import os
import time

import dotenv
import tiktoken
from openai import OpenAI

dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1"
        )

        self.messages = [
            {
                "role": "system",
                "content": """You are a helpful assistant.
                Your name is Piggy. Introduce yourself as Piggy and answer 
                the questions in a friendly manner.
                    """,
            }
        ]

        self.total_tokens = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.iteration = 0

    def summarize_messages(self):
        if self.iteration % 5 != 0:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        early_messages, last_messages = (other_messages[0:5], other_messages[5:])

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "Summarize these messages concisely, keeping key facts and decisions.",
                },
                *early_messages,
            ],
        )

        summarized_message = {
            "role": "system",
            "content": f"""This is a summary of the five early messages : 
            {response.choices[0].message.content}""",
        }

        self.messages = [*system_messages, summarized_message, *last_messages]

        print(
            "Summarization is successful. The early messages have been summarized and replaced with a concise summary."
        )

    def trim_messages(self, max_number=4):
        if len(self.messages) < max_number:
            return

        system_messages = [m for m in self.messages if m["role"] == "system"]
        other_messages = [m for m in self.messages if m["role"] != "system"]

        trimmed_messages = other_messages[-max_number:]

        self.messages = [
            *system_messages,
            *trimmed_messages,
        ]  # Keep the last max_number messages

    def bot(self, message):
        self.messages.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.messages,
            stream=True,
            stream_options={"include_usage": True},
        )

        response_text = ""
        for chunk in response:
            if chunk.choices:
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="", flush=True)
                    response_text += delta.content
                    time.sleep(0.05)

            if chunk.usage:
                self.total_tokens += chunk.usage.total_tokens
                self.input_tokens += chunk.usage.prompt_tokens
                self.output_tokens += chunk.usage.completion_tokens

        print()

        self.messages.append({"role": "assistant", "content": response_text})
        # self.trim_messages(max_number=4)  # Keep only the last 4 messages in the conversation

        self.summarize_messages()  # Summarize messages if needed
        return response_text

    def chat(self):
        encoding = tiktoken.get_encoding("cl100k_base")
        while True:
            self.iteration += 1
            user_input = input("Ask something (type 'exit' to quit): ").strip().lower()
            if user_input == "exit":
                print("Exiting the chatbot. Goodbye!")
                break

            token_count = len(encoding.encode(user_input))

            if token_count > 10:
                print(
                    f"""Your input has {token_count} tokens, which exceeds the limit of 10 tokens. 
                    Please try again with a shorter input."""
                )
                continue

            if self.total_tokens > 100000:
                print(
                    "You have exceeded the total token limit of 100000 for this session. Please start a new session."
                )
                break
            self.bot(user_input)

    def report(self):
        for message in self.messages:
            print(message)

        print(f"Total tokens used in this session: {self.total_tokens}")

        print(
            f"Estimated cost for this session: ${(self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000}"
        )


def main():
    chatbot = ChatBot()
    chatbot.chat()
    chatbot.report()


if __name__ == "__main__":
    main()
