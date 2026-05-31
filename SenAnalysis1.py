import re
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from keras.models import Sequential
from keras.layers import LSTM, Dense

from transformers import BertTokenizer
from transformers import BertModel

import torch

# =========================================================
# Step 1: Real-World Noisy Social Media Dataset
# =========================================================

comments = [

    # Negative Comments (Maximum)

    "Worst app update ever 😡",

    "I hate this service",

    "Totally useless platform",

    "This app crashes daily",

    "Very disappointing experience",

    "Support team never replies",

    "Pathetic customer service",

    "Another horrible update 😂",

    "Waste of money",

    "Nothing works properly",

    "Terrible experience overall",

    "The bugs are annoying",

    "Worst purchase ever",

    "I regret downloading this",

    "Awful performance after update",

    # Positive Comments (Medium)

    "Amazing application ❤️",

    "I really loved this update",

    "Fantastic support team 😊",

    "Best purchase ever",

    "Super happy with the product",

    "Very useful and smooth",

    "Excellent experience overall",

    "Highly recommended app",

    # Neutral Comments (Minimum)

    "Okay product",

    "Average experience",

    "Not bad not great"

]

# =========================================================
# Labels
# =========================================================

labels = [

    # Negative Labels (15)

    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",
    "Negative",

    # Positive Labels (8)

    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",
    "Positive",

    # Neutral Labels (3)

    "Neutral",
    "Neutral",
    "Neutral"

]

# =========================================================
# Step 2: Text Cleaning Function
# =========================================================

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\\S+', '', text)

    # Remove special characters and emojis
    text = re.sub(r'[^a-zA-Z ]', '', text)

    return text

# =========================================================
# Step 3: Clean Comments
# =========================================================

cleaned_comments = [

    clean_text(comment)

    for comment in comments

]

# =========================================================
# Step 4: Encode Labels
# =========================================================

encoder = LabelEncoder()

encoded_labels = encoder.fit_transform(labels)

# =========================================================
# Step 5: BERT Tokenization
# =========================================================

tokenizer = BertTokenizer.from_pretrained(
    'bert-base-uncased'
)

tokens = tokenizer(

    cleaned_comments,

    padding=True,

    truncation=True,

    return_tensors='pt'

)

# =========================================================
# Step 6: Generate BERT Embeddings
# =========================================================

bert_model = BertModel.from_pretrained(
    'bert-base-uncased'
)

with torch.no_grad():

    outputs = bert_model(**tokens)

embeddings = outputs.last_hidden_state

embeddings = embeddings.numpy()

# =========================================================
# Step 7: Train-Test Split
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    embeddings,

    encoded_labels,

    test_size=0.2,

    random_state=42

)

# =========================================================
# Step 8: Build LSTM Model
# =========================================================

model = Sequential()

model.add(

    LSTM(

        units=64,

        input_shape=(

            X_train.shape[1],

            X_train.shape[2]

        )

    )

)

# Output Layer for 3 Classes
model.add(

    Dense(

        units=3,

        activation='softmax'

    )

)

# =========================================================
# Step 9: Compile Model
# =========================================================

model.compile(

    optimizer='adam',

    loss='sparse_categorical_crossentropy',

    metrics=['accuracy']

)

# =========================================================
# Step 10: Train Model
# =========================================================

history = model.fit(

    X_train,

    y_train,

    epochs=10,

    batch_size=2,

    validation_data=(X_test, y_test)

)

# =========================================================
# Step 11: Evaluate Model
# =========================================================

loss, accuracy = model.evaluate(

    X_test,

    y_test

)

print("\nTest Accuracy:", accuracy)

# =========================================================
# Step 12: Predict New Social Media Comment
# =========================================================

sample_text = [

    "This update is terrible and useless"

]

# Clean Sample Text
sample_clean = [

    clean_text(text)

    for text in sample_text

]

# Tokenize Sample
sample_tokens = tokenizer(

    sample_clean,

    padding=True,

    truncation=True,

    return_tensors='pt'

)

# Generate Embeddings
with torch.no_grad():

    sample_output = bert_model(**sample_tokens)

sample_embedding = sample_output.last_hidden_state

sample_embedding = sample_embedding.numpy()

# Prediction
prediction = model.predict(sample_embedding)

predicted_class = np.argmax(prediction)

sentiment = encoder.inverse_transform(
    [predicted_class]
)

print("\nPredicted Sentiment:")

print(sentiment[0])

# =========================================================
# Step 13: Accuracy Graph
# =========================================================

plt.plot(history.history['accuracy'])

plt.plot(history.history['val_accuracy'])

plt.title(
    'BERT + LSTM Accuracy'
)

plt.xlabel('Epoch')

plt.ylabel('Accuracy')

plt.legend([

    'Training Accuracy',

    'Validation Accuracy'

])

plt.show()

# =========================================================
# Step 14: Loss Graph
# =========================================================

plt.plot(history.history['loss'])

plt.plot(history.history['val_loss'])

plt.title(
    'BERT + LSTM Loss'
)

plt.xlabel('Epoch')

plt.ylabel('Loss')

plt.legend([

    'Training Loss',

    'Validation Loss'

])

plt.show()

# =========================================================
# Step 15: Sentiment Distribution Graph
# =========================================================

positive_count = labels.count("Positive")

negative_count = labels.count("Negative")

neutral_count = labels.count("Neutral")

sentiments = [

    "Negative",

    "Positive",

    "Neutral"

]

counts = [

    negative_count,

    positive_count,

    neutral_count

]

# Bar Graph
plt.bar(

    sentiments,

    counts

)

plt.title(
    'Social Media Sentiment Distribution'
)

plt.xlabel('Sentiment')

plt.ylabel('Count')

plt.show()

# =========================================================
# Step 16: Pie Chart
# =========================================================

plt.pie(

    counts,

    labels=sentiments,

    autopct='%1.1f%%'

)

plt.title(
    'Negative vs Positive vs Neutral'
)

plt.show()