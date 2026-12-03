import re
import sys

from gensim.models import Word2Vec


CORPUS = [
    "The lion is a strong animal that lives in Africa.",
    "Elephants use their long trunks to drink water.",
    "A dolphin is an intelligent mammal that lives in the ocean.",
    "Cats like to sleep and play with small toys.",
    "Dogs are loyal animals and good friends to people.",
    "The giraffe has a long neck and eats green leaves.",
    "Penguins are birds, but they cannot fly.",
    "A tiger has orange fur with black stripes.",
    "Monkeys can climb trees and use their hands well.",
    "The rabbit has soft fur and long ears.",
    "Horses can run fast across open fields.",
    "A bear is a large animal that likes fish and honey.",
    "Owls hunt at night and have excellent vision.",
    "The kangaroo carries its baby in a pouch.",
    "Turtles move slowly and have a hard shell.",
]


def tokenize(sentence: str) -> list[str]:
    return re.findall(r"[a-z]+", sentence.lower())


def train_model(sentences: list[str]) -> Word2Vec:
    tokenized_corpus = [tokenize(sentence) for sentence in sentences]

    return Word2Vec(
        sentences=tokenized_corpus,
        vector_size=20,
        window=3,
        min_count=1,
        workers=1,
        sg=1,
        epochs=500,
        seed=42,
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    model = train_model(CORPUS)
    vocabulary = sorted(model.wv.index_to_key)
    selected_words = ["lion", "elephants", "dolphin", "tiger", "rabbit"]

    print("Тема корпусу: Animals (Тварини)")
    print(f"Кількість речень у корпусі: {len(CORPUS)}")
    print(f"Кількість слів у словнику моделі: {len(vocabulary)}")

    print("\nУсі слова, які опрацювала модель:")
    print(", ".join(vocabulary))

    print("\nВекторні представлення п'яти різних слів:")
    for word in selected_words:
        print(f"{word}: {model.wv[word]}")

    model.save("animals_word2vec.model")
    print("\nМодель збережено у файлі animals_word2vec.model")


if __name__ == "__main__":
    main()
