import tkinter as tk
from tkinter import messagebox
import pickle

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Function
def predict_news():
    title = entry_title.get()
    text = text_box.get("1.0", tk.END)

    if title.strip() == "" and text.strip() == "":
        messagebox.showwarning("Warning", "Please enter news")
        return

    combined = title + " " + text
    vec = vectorizer.transform([combined])

    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0]

    confidence = max(prob) * 100

    if prediction == 1:
        result = f"✅ Real News ({confidence:.2f}%)"
    else:
        result = f"❌ Fake News ({confidence:.2f}%)"

    messagebox.showinfo("Result", result)

# GUI
root = tk.Tk()
root.title("Fake News Detection")
root.geometry("500x400")

tk.Label(root, text="Enter Title").pack()
entry_title = tk.Entry(root, width=50)
entry_title.pack()

tk.Label(root, text="Enter News Content").pack()
text_box = tk.Text(root, height=10, width=50)
text_box.pack()

tk.Button(root, text="Check News", command=predict_news).pack(pady=10)

root.mainloop()