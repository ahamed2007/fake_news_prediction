import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

while True:
    print("\nEnter news (or type exit):")
    news = input()

    if news.lower() == "exit":
        break

    vec = vectorizer.transform([news])

    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    confidence = max(prob) * 100

    if prediction == 1:
        print(f"✅ Real News ({confidence:.2f}%)")
    else:
        print(f"❌ Fake News ({confidence:.2f}%)")