import threading

# Serialize TensorFlow/Keras C++ graph & oneDNN execution across FastAPI worker threads.
TF_LOCK = threading.RLock()
