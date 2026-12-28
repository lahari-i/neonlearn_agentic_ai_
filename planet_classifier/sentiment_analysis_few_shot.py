import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.llm = OpenAI(
            api_key=os.getenv('GROQ_API_KEY'),
            base_url='https://api.groq.com/openai/v1'
        )

        self.messages = [{
            'role': 'system',
            'content': 'Classify the sentiment of the following text as positive, negative or neutral'
        },
            {
            'role': 'user',
            'content': 'I absolutely loved the movie. It was amazing'
        },
            {
            'role': 'assistant',
            'content': 'sentiment: Positive'
        },
            {
            'role': 'user',
                    'content': 'The wait time was way too long'
        },
            {
            'role': 'assistant',
                    'content': 'sentiment: Negative'
        },
            {
            'role': 'user',
                    'content': 'It was an average experience, nothing special'
        },
            {
            'role': 'assistant',
                    'content': 'sentiment: Neutral'
        }]

    def sentiment_analysis(self, text):
        response = self.llm.chat.completions.create(model='openai/gpt-oss-20b',
                                                    temperature=0.1,
                                                    messages=[
                                                        *self.messages,
                                                        {'role': 'user',
                                                            'content': text}
                                                    ],)
        return response.choices[0].message.content


def main():
    analyser = Analyzer()
    sentiment = analyser.sentiment_analysis('The movie is perfect')
    print(sentiment)


if __name__ == '__main__':
    main()
