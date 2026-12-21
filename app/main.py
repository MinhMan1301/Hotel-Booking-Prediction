import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"      # hide TF info/warning logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"     # hide oneDNN message

from src.data import split_and_save
from src.train import train_and_save

if __name__ == "__main__":
    split_and_save("data/raw/hotel_booking.csv", target="is_canceled")

    # Train Keras MLP (K-fold -> full train -> test once), save model + preprocessor + metadata
    model, preprocessor = train_and_save()