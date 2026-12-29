import dotenv
import os
from openai import OpenAI
from transformers import pipeline

dotenv.load_dotenv()


class Analyzer:
    def __init__(self):
        self.classifier = pipeline(
            'zero-shot-classification', model='typeform/distilbert-base-uncased-mnli')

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
        labels = ['government','technology','sports','entertainment']
        result = self.classifier(text, candidate_labels=labels)
        return result


def main():
    analyser = Analyzer()
    sentiment = analyser.sentiment_analysis('The government has announced new policies in the AI sector')
    print(sentiment)


if __name__ == '__main__':
    main()
