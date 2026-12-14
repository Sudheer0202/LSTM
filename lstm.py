
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Create sample sequential data
data = np.sin(np.arange(0, 1000) * 0.05)

# Prepare input sequences and target values
X = []
y = []

sequence_length = 20

for i in range(len(data) - sequence_length):
    X.append(data[i:i + sequence_length])
    y.append(data[i + sequence_length])

X = np.array(X)
y = np.array(y)

# Reshape data for LSTM
X = X.reshape((X.shape[0], X.shape[1], 1))

# Build LSTM model
model = Sequential([
    LSTM(50, activation="tanh", input_shape=(sequence_length, 1)),
    Dense(1)
])

# Compile model
model.compile(optimizer="adam", loss="mse")

# Train model
model.fit(X, y, epochs=10, batch_size=32, verbose=1)

# Make predictions
predictions = model.predict(X)

# Evaluate model
loss = model.evaluate(X, y, verbose=0)
print("Model Loss:", loss)

# Visualize predictions
plt.figure(figsize=(12, 5))
plt.plot(y[:200], label="Actual Values")
plt.plot(predictions[:200], label="Predicted Values")
plt.title("LSTM Sequence Prediction")
plt.xlabel("Time Steps")
plt.ylabel("Value")
plt.legend()
plt.show()
