from src.data import split_and_save

if __name__ == "__main__":
    split_and_save("data/raw/hotel_booking.csv", target="is_canceled")